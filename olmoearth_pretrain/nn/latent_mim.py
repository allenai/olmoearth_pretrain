"""Simple set up of latent predictor."""

import logging
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from torch.distributed import DeviceMesh
from torch.distributed.fsdp import (
    MixedPrecisionPolicy,
    fully_shard,
    register_fsdp_forward_method,
)
from upath import UPath

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHead,
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.lora import LoRAConfig, apply_lora
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionHeadConfig,
)
from olmoearth_pretrain.nn.text_alignment import (
    TextAlignmentHead,
    TextAlignmentHeadConfig,
)
from olmoearth_pretrain.nn.utils import DistributedMixins, unpack_encoder_output

logger = logging.getLogger(__name__)


class FrozenTargetProjection(nn.Module):
    """Frozen projection-only target encoder.

    When every modality exits at depth 0 and the target is never EMA-updated
    (``ema_decay=(1.0, 1.0)``), the full target-encoder copy is dead weight: the
    encoder's ``forward`` skips ``apply_attn`` entirely and the target is just the
    frozen initial projection. This module deepcopies only the pieces that
    exit-0 actually runs (``patch_embeddings`` + optional ``embedding_projector``),
    so the transformer blocks are never copied, sharded, all-gathered, or saved.

    ``project_aggregated`` is intentionally not computed: both latent-MIM train
    modules only consume ``tokens_and_masks`` from the target output.
    """

    def __init__(self, encoder: nn.Module):
        """Copy and freeze the projection submodules of ``encoder``."""
        super().__init__()
        self.patch_embeddings = deepcopy(encoder.patch_embeddings)
        self.embedding_projector = deepcopy(encoder.embedding_projector)
        for p in self.parameters():
            p.requires_grad = False

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        token_exit_cfg: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute exit-0 targets: patch embeddings + optional projector."""
        if token_exit_cfg is not None and any(
            exit_depth > 0 for exit_depth in token_exit_cfg.values()
        ):
            raise ValueError(
                "FrozenTargetProjection only supports token_exit_cfg with all "
                f"exit depths 0, got {token_exit_cfg}. Use the full target "
                "encoder (projection_only_target=False) for deeper exits."
            )
        patchified_tokens_and_masks = self.patch_embeddings.forward(x, patch_size)
        output = TokensAndMasks(**patchified_tokens_and_masks)
        if self.embedding_projector is not None:
            output = self.embedding_projector(output)
        return {"tokens_and_masks": output}


class LatentMIM(nn.Module, DistributedMixins):
    """Latent MIM Style."""

    supports_multiple_modalities_at_once = True

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        reconstructor: torch.nn.Module | None = None,
        supervision_head: SupervisionHead | None = None,
        location_token_distillation_head: LocationTokenDistillationHead | None = None,
        projection_only_target: bool = False,
        text_head: TextAlignmentHead | None = None,
    ):
        """Initialize the Latent MIM Style.

        Args:
            encoder: The encoder to use.
            decoder: The decoder to use.
            reconstructor: Optional reconstructor for auto-encoding.
            supervision_head: Optional supervision head for direct supervision of
                decode-only modalities from the encoder's location-token grid.
            location_token_distillation_head: Optional head that distils the location-token grid
                into the encoder's detached student (owns the per-prefix
                back-projections and computes the loss). Training-only, like the
                supervision head.
            projection_only_target: If True, the target encoder is only the frozen
                initial projection (patch embeddings + optional embedding projector)
                instead of a full copy of the encoder. Only valid when all token
                exit depths are 0 and the target is never EMA-updated
                (ema_decay=(1.0, 1.0)).
            text_head: Optional head aligning the location-token grid with grid-caption
                embeddings. Training-only; the train module calls it.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.reconstructor = reconstructor
        self.supervision_head = supervision_head
        self.location_token_distillation_head = location_token_distillation_head
        self.text_head = text_head
        if projection_only_target:
            self.target_encoder: nn.Module = FrozenTargetProjection(self.encoder)
        else:
            self.target_encoder = deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        query_pixel_shift: torch.Tensor | None = None,
        location_query_patch_size: int | None = None,
    ) -> tuple[
        TokensAndMasks,
        TokensAndMasks,
        torch.Tensor,
        TokensAndMasks | None,
        dict[str, Any],
        dict[str, torch.Tensor] | None,
        dict[str, Any] | None,
    ]:
        """Forward pass for the Latent MIM Style.

        Args:
            x: The masked input sample.
            patch_size: Patch size of this forward pass.
            query_pixel_shift: Optional ``[B, h_p, w_p, 2]`` per-cell decoder query
                shift for pixel-resolution targets (see
                ``olmoearth_pretrain.nn.pixel_targets``). None keeps the queries on
                the patch grid.
            location_query_patch_size: Pixels per location query along each side (see
                ``Encoder.forward``). None = one location query per token.

        Returns:
            latent: embeddings from encoder
            decoded: predictions from decoder for masked tokens
            latent_projected_and_pooled: pooled tokens for contrastive loss
            reconstructed: MAE predictions if enabled
            extra_metrics: additional metrics to log
            supervision_preds: per-modality supervision predictions (or None)
            student_outputs: location-token outputs when the encoder has a
                AttentionPooler (else None): the teacher ``location_tokens`` and, with a
                student, the ``student_location_tokens``. Consumed by the train module's
                distillation losses. The two grids are FLATTENED to ``[B, N, D]``
                here: every consumer (Gram, cosine) is relational over cells and
                takes a token sequence.
        """
        # TODO: Input And outputs here are not consistent between encoder and decoder need a tokensandmaks++
        output_dict = self.encoder(
            x,
            patch_size=patch_size,
            location_query_patch_size=location_query_patch_size,
        )
        token_norm_stats = output_dict.pop("token_norm_stats", None)
        latent, latent_projected_and_pooled, decoder_kwargs = unpack_encoder_output(
            output_dict
        )
        # The decoder reads only the location tokens; the student projection is for the
        # train module's losses (and evals), never a decoder input.
        student_location_tokens = decoder_kwargs.pop("student_location_tokens", None)
        extra_metrics = {}
        if token_norm_stats is not None:
            extra_metrics["token_norm_stats"] = token_norm_stats
        reconstructed = None
        if self.reconstructor:
            reconstructed = self.reconstructor(latent, x.timestamps, patch_size)
        if query_pixel_shift is not None:
            decoder_kwargs["query_pixel_shift"] = query_pixel_shift
        decoded = self.decoder(
            latent, timestamps=x.timestamps, patch_size=patch_size, **decoder_kwargs
        )

        # The encoder hands back the location-token grid as [B, n_h, n_w, D]; it is
        # otherwise visible only inside decoder_kwargs.
        location_tokens = decoder_kwargs.get("location_tokens")
        supervision_preds = None
        if self.supervision_head is not None:
            if location_tokens is None:
                raise ValueError("the supervision head requires an AttentionPooler")
            supervision_preds = self.supervision_head(location_tokens, x)

        student_outputs: dict | None = None
        if location_tokens is not None:
            student_outputs = {
                "location_tokens": rearrange(location_tokens, "b h w d -> b (h w) d"),
                "student_location_tokens": None,
            }
        if student_location_tokens is not None:
            assert student_outputs is not None, (
                "a projection student cannot exist without an AttentionPooler"
            )
            student_outputs["student_location_tokens"] = rearrange(
                student_location_tokens, "b h w d -> b (h w) d"
            )

        return (
            latent,
            decoded,
            latent_projected_and_pooled,
            reconstructed,
            extra_metrics,
            supervision_preds,
            student_outputs,
        )

    def apply_fsdp(
        self,
        dp_mesh: DeviceMesh | None = None,
        param_dtype: torch.dtype | None = None,
        reduce_dtype: torch.dtype = torch.float32,
        prefetch_factor: int = 0,
    ) -> None:
        """Apply FSDP to the model."""
        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        )
        fsdp_config = dict(mesh=dp_mesh, mp_policy=mp_policy)

        self.encoder.apply_fsdp(**fsdp_config)
        self.decoder.apply_fsdp(**fsdp_config)
        if isinstance(self.target_encoder, FrozenTargetProjection):
            # Tiny frozen module: shard as a single unit (one all-gather per step)
            # instead of the per-block wrapping a full encoder copy would get.
            fully_shard(self.target_encoder, **fsdp_config)
        else:
            self.target_encoder.apply_fsdp(**fsdp_config)
        if self.reconstructor:
            self.reconstructor.apply_fsdp(**fsdp_config)
        if self.supervision_head is not None:
            fully_shard(self.supervision_head, **fsdp_config)
        if self.location_token_distillation_head is not None:
            fully_shard(self.location_token_distillation_head, **fsdp_config)
        if self.text_head is not None:
            fully_shard(self.text_head, **fsdp_config)
        # TODO: More finegrained wrapping of the encoder transformer layers next time
        fully_shard(self, **fsdp_config)
        register_fsdp_forward_method(self.target_encoder, "forward")

    def apply_compile(self) -> None:
        """Apply torch.compile to the model."""
        logger.info("Applying torch.compile to the model")
        self.encoder.apply_compile()
        logger.info("Applied torch.compile to the encoder")
        self.decoder.apply_compile()
        logger.info("Applied torch.compile to the decoder")
        if hasattr(self.target_encoder, "apply_compile"):
            self.target_encoder.apply_compile()
            logger.info("Applied torch.compile to the target encoder")
        if self.supervision_head is not None:
            self.supervision_head = torch.compile(self.supervision_head)
            logger.info("Applied torch.compile to the supervision head")


@dataclass
class LatentMIMConfig(Config):
    """Configuration for the Latent Predictor."""

    encoder_config: Config
    decoder_config: Config
    reconstructor_config: Config | None = None
    # Location-token supervision heads (read the encoder's AttentionPooler).
    supervision_head_config: SupervisionHeadConfig | None = None
    # Distillation of the location-token grid into the AttentionPooler's detached student.
    location_token_distillation_head_config: (
        LocationTokenDistillationHeadConfig | None
    ) = None
    projection_only_target: bool = False
    # Contrastive alignment of the location-token grid with grid-caption embeddings.
    text_head_config: TextAlignmentHeadConfig | None = None
    # Released weights (a weights.pth, or a directory holding one) to start from with
    # everything but the text head frozen: a text head trained on a finished model.
    frozen_backbone_weights: str | None = None
    # Released weights to start from with everything training: fine-tuning a finished
    # model with the text head (new) alongside its own objectives.
    init_weights: str | None = None
    # LoRA on the encoder blocks, added before init_weights load (its factors are new).
    lora_config: LoRAConfig | None = None
    # With init_weights: train only LoRA factors and parameters whose name matches one
    # of these regexes (e.g. the new text_emb patch embedding, the decoder).
    trainable_patterns: list[str] | None = None

    def validate(self) -> None:
        """Validate the configuration."""
        if (
            self.encoder_config.supported_modalities
            != self.decoder_config.supported_modalities
        ):
            raise ValueError("Encoder and decoder must support the same modalities")
        if (
            self.encoder_config.max_sequence_length
            != self.decoder_config.max_sequence_length
        ):
            raise ValueError(
                "Encoder and decoder must have the same max sequence length"
            )
        encoder_output_size = (
            self.encoder_config.output_embedding_size
            or self.encoder_config.embedding_size
        )
        if encoder_output_size != self.decoder_config.encoder_embedding_size:
            raise ValueError("Encoder embedding size must be consistent!")
        encoder_uses_location_tokens = (
            self.encoder_config.attention_pooler_config is not None
        )
        decoder_uses_location_tokens = getattr(
            self.decoder_config, "use_attention_pooler", False
        )
        if encoder_uses_location_tokens != decoder_uses_location_tokens:
            raise ValueError(
                "the decoder's use_attention_pooler must match whether the encoder "
                "has a attention_pooler_config"
            )
        if self.encoder_config.attention_pooler_config is not None:
            # The decoder cross-attends the grid the encoder ships, so its width must
            # match the bottleneck's pooler_dim.
            encoder_pooler_dim = self.encoder_config.attention_pooler_config.pooler_dim
            if self.decoder_config.pooler_dim != encoder_pooler_dim:
                raise ValueError(
                    "decoder_config.pooler_dim "
                    f"({self.decoder_config.pooler_dim}) must match the encoder's "
                    f"shipped location-token dim ({encoder_pooler_dim})"
                )
        if (
            self.supervision_head_config is not None
            and not encoder_uses_location_tokens
        ):
            raise ValueError(
                "the supervision heads read the location-token grid, so "
                "supervision_head_config requires the encoder AttentionPooler"
            )
        if self.frozen_backbone_weights is not None and self.text_head_config is None:
            raise ValueError(
                "frozen_backbone_weights leaves only the text head to train"
            )
        if self.frozen_backbone_weights is not None and self.init_weights is not None:
            raise ValueError("set one of frozen_backbone_weights and init_weights")
        if self.text_head_config is not None and not encoder_uses_location_tokens:
            raise ValueError(
                "the text head reads the location-token grid, so text_head_config "
                "requires the encoder AttentionPooler"
            )
        if self.location_token_distillation_head_config is not None:
            attention_pooler_config = self.encoder_config.attention_pooler_config
            if (
                attention_pooler_config is None
                or attention_pooler_config.sorted_student_dims is None
            ):
                raise ValueError(
                    "location_token_distillation_head_config requires an AttentionPooler with a "
                    "student (attention_pooler_config.student_dims)"
                )

    def build(self) -> "LatentMIM":
        """Build the Latent Predictor."""
        self.validate()
        encoder = self.encoder_config.build()
        decoder = self.decoder_config.build()
        reconstructor = (
            self.reconstructor_config.build()
            if self.reconstructor_config is not None
            else None
        )
        supervision_head = None
        if self.supervision_head_config is not None:
            # Heads read the location-token grid, so embedding_dim is the width that grid is
            # shipped at: the bottleneck's pooler_dim.
            assert self.encoder_config.attention_pooler_config is not None
            supervision_head = self.supervision_head_config.build(
                embedding_dim=self.encoder_config.attention_pooler_config.pooler_dim,
                max_patch_size=self.encoder_config.max_patch_size,
            )
        location_token_distillation_head = None
        if self.location_token_distillation_head_config is not None:
            attention_pooler_config = self.encoder_config.attention_pooler_config
            assert attention_pooler_config is not None
            assert attention_pooler_config.sorted_student_dims is not None
            location_token_distillation_head = (
                self.location_token_distillation_head_config.build(
                    pooler_dim=attention_pooler_config.pooler_dim,
                    student_dims=attention_pooler_config.sorted_student_dims,
                )
            )
        text_head = None
        if self.text_head_config is not None:
            assert self.encoder_config.attention_pooler_config is not None
            text_head = self.text_head_config.build(
                embedding_dim=self.encoder_config.attention_pooler_config.pooler_dim
            )
        model = LatentMIM(
            encoder=encoder,
            decoder=decoder,
            reconstructor=reconstructor,
            supervision_head=supervision_head,
            location_token_distillation_head=location_token_distillation_head,
            projection_only_target=self.projection_only_target,
            text_head=text_head,
        )
        if self.frozen_backbone_weights is not None:
            freeze_all_but_text_head(model, self.frozen_backbone_weights)
        if self.lora_config is not None:
            n = apply_lora(
                model.encoder.blocks,
                self.lora_config.rank,
                self.lora_config.alpha,
                self.lora_config.targets,
            )
            logger.info("LoRA rank %d on %d encoder linears", self.lora_config.rank, n)
        if self.init_weights is not None:
            load_released_weights(model, self.init_weights)
        if self.trainable_patterns is not None:
            train_only(model, self.trainable_patterns)
        return model


def load_released_weights(model: LatentMIM, weights: str) -> None:
    """Load released weights into everything but the text head."""
    path = UPath(weights)
    if path.is_dir():
        path = path / "weights.pth"
    with path.open("rb") as f:
        state_dict = torch.load(f, map_location="cpu")
    result = model.load_state_dict(state_dict, strict=False)
    # New modules: the text head, LoRA factors and the text_emb modality's embeddings.
    missing = [
        k
        for k in result.missing_keys
        if not (k.startswith("text_head.") or ".lora_" in k or "text_emb" in k)
    ]
    if missing or result.unexpected_keys:
        raise ValueError(
            f"{weights} does not match the model: missing {missing[:5]}, "
            f"unexpected {result.unexpected_keys[:5]}"
        )
    logger.info("loaded %s", weights)


def train_only(model: LatentMIM, patterns: list[str]) -> None:
    """Freeze every parameter but LoRA factors and names matching one of ``patterns``."""
    compiled = [re.compile(p) for p in patterns]
    trainable = 0
    for name, param in model.named_parameters():
        keep = ".lora_" in name or any(c.search(name) for c in compiled)
        param.requires_grad_(keep)
        trainable += param.numel() if keep else 0
    logger.info("training %d parameters (LoRA and %s)", trainable, patterns)


def freeze_all_but_text_head(model: LatentMIM, weights: str) -> None:
    """Load released weights into everything but the text head, and freeze it all."""
    load_released_weights(model, weights)
    for name, param in model.named_parameters():
        param.requires_grad_(param.requires_grad and name.startswith("text_head."))
    logger.info("froze all but the text head, from %s", weights)
