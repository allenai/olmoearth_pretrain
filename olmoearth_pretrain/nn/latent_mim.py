"""Simple set up of latent predictor."""

import logging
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

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.conv_skip import PixelReconHead, gather_conv_features
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.hc_recon import HC_RECON_KEY, HcReconConfig
from olmoearth_pretrain.nn.pixel_distill_head import PixelDistillHeadConfig
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHead,
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionHeadConfig,
)
from olmoearth_pretrain.nn.utils import DistributedMixins, unpack_encoder_output

logger = logging.getLogger(__name__)

# ``extra_metrics`` key carrying the decoder's aux-head predictions (the EMA-target
# latent predictions) from ``LatentMIM.forward`` to the train module, which pops it.
AUX_DECODED_KEY = "_aux_decoded"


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
        pixel_recon_head: PixelReconHead | None = None,
        ema_target_encoder: bool = False,
        hc_recon: nn.Module | None = None,
        pixel_distill_heads: nn.Module | None = None,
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
            pixel_recon_head: Optional head reconstructing raw bands from the decoded
                tokens (see ``nn/conv_skip.py``); its output is ``reconstructed``.
            ema_target_encoder: If True, also keep ``ema_target_encoder``, a frozen
                full copy of the encoder that the train module EMA-updates and runs
                to full depth for a second latent target, predicted by the
                decoder's aux output head (in addition to ``target_encoder``).
            hc_recon: Optional per-patch capture reconstructor (arms HCR / HCRL, see
                ``nn/hc_recon.py``) reading the HC encoder's stage-A CLS tokens. Its
                L1 loss and metrics are returned in ``extra_metrics[HC_RECON_KEY]``.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.reconstructor = reconstructor
        self.supervision_head = supervision_head
        self.location_token_distillation_head = location_token_distillation_head
        # Pixel reconstruction from the decoded tokens (one pixel per cell with pixel
        # targets); its output is returned as ``reconstructed``.
        self.pixel_recon_head = pixel_recon_head
        self.hc_recon = hc_recon
        # Training-only per-pixel distillation heads on the per-cell location tokens
        # (arms HC-D2 / HC-D2T, see nn/pixel_distill_head.py).
        self.pixel_distill_heads = pixel_distill_heads
        if projection_only_target:
            self.target_encoder: nn.Module = FrozenTargetProjection(self.encoder)
        else:
            self.target_encoder = deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.ema_target_encoder: nn.Module | None = None
        if ema_target_encoder:
            self.ema_target_encoder = deepcopy(self.encoder)
            for p in self.ema_target_encoder.parameters():
                p.requires_grad = False

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        query_pixel_shift: torch.Tensor | None = None,
        location_query_patch_size: int | None = None,
        pixel_offsets: torch.Tensor | None = None,
        pixel_window: tuple[torch.Tensor, torch.Tensor, int] | None = None,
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
            pixel_offsets: Optional ``[B, h_p, w_p, 2]`` pixel drawn per token cell
                (pixel targets). With an encoder conv skip path the decoder queries
                read the conv features at these pixels (cell centers if None).
            pixel_window: Optional ``(rows0, cols0, W)``: also compute per-pixel
                location tokens on a ``W x W`` pixel window of each of the first
                ``len(rows0)`` samples (``Encoder.forward``), returned as
                ``student_outputs["window_location_tokens"]`` ``[n, W, W, D]`` (for
                the fine-patch teacher distillation of the train module).

        Returns:
            latent: embeddings from encoder
            decoded: predictions from decoder for masked tokens
            latent_projected_and_pooled: pooled tokens for contrastive loss
            reconstructed: MAE predictions if enabled
            extra_metrics: additional metrics to log (with a decoder aux head, also
                its predictions under ``AUX_DECODED_KEY``, not a metric)
            supervision_preds: per-modality supervision predictions (or None)
            student_outputs: location-token outputs when the encoder has a
                AttentionPooler (else None): the teacher ``location_tokens`` and, with a
                student, the ``student_location_tokens``. Consumed by the train module's
                distillation losses. The two grids are FLATTENED to ``[B, N, D]``
                here: every consumer (Gram, cosine) is relational over cells and
                takes a token sequence.
        """
        # TODO: Input And outputs here are not consistent between encoder and decoder need a tokensandmaks++
        encoder_kwargs: dict[str, Any] = {}
        if self.hc_recon is not None:
            encoder_kwargs["return_hc_cls"] = True
        output_dict = self.encoder(
            x,
            patch_size=patch_size,
            location_query_patch_size=location_query_patch_size,
            # With pixel distill heads the window is predicted from the per-cell
            # location tokens below, not by the encoder's pooler.
            pixel_window=None if self.pixel_distill_heads is not None else pixel_window,
            **encoder_kwargs,
        )
        hc_cls_tokens = output_dict.pop("hc_cls_tokens", None)
        token_norm_stats = output_dict.pop("token_norm_stats", None)
        latent, latent_projected_and_pooled, decoder_kwargs = unpack_encoder_output(
            output_dict
        )
        # The decoder reads only the location tokens; the student projection is for the
        # train module's losses (and evals), never a decoder input.
        student_location_tokens = decoder_kwargs.pop("student_location_tokens", None)
        window_location_tokens = decoder_kwargs.pop("window_location_tokens", None)
        extra_metrics = {}
        if token_norm_stats is not None:
            extra_metrics["token_norm_stats"] = token_norm_stats
        reconstructed = None
        if self.reconstructor:
            reconstructed = self.reconstructor(latent, x.timestamps, patch_size)
        if self.hc_recon is not None:
            assert hc_cls_tokens is not None
            hc_preds, _ = self.hc_recon(hc_cls_tokens, x, patch_size)
            extra_metrics[HC_RECON_KEY] = self.hc_recon.loss(hc_preds, x)
        if query_pixel_shift is not None:
            decoder_kwargs["query_pixel_shift"] = query_pixel_shift
        conv_skip = getattr(self.encoder, "conv_skip", None)
        if conv_skip is not None:
            # Only encoder-visible pixels enter the stem (masked/missing are zeroed),
            # so the decoder queries carry no information about their targets.
            conv_feats = conv_skip(x, visible_only=True)
            decoder_kwargs["conv_query"] = gather_conv_features(
                conv_feats, patch_size, pixel_offsets
            )
        if getattr(self.decoder, "to_aux_output_embed", None) is not None:
            decoded, aux_decoded = self.decoder(
                latent,
                timestamps=x.timestamps,
                patch_size=patch_size,
                return_aux_output=True,
                **decoder_kwargs,
            )
            extra_metrics[AUX_DECODED_KEY] = aux_decoded
        else:
            decoded = self.decoder(
                latent, timestamps=x.timestamps, patch_size=patch_size, **decoder_kwargs
            )
        if self.pixel_recon_head is not None:
            reconstructed = TokensAndMasks(**self.pixel_recon_head(decoded))

        # The encoder hands back the location-token grid as [B, n_h, n_w, D]; it is
        # otherwise visible only inside decoder_kwargs.
        location_tokens = decoder_kwargs.get("location_tokens")
        # MeanPooler only: [B, n_h, n_w] bool, False at cells with no visible token.
        location_valid = decoder_kwargs.get("location_valid")
        supervision_preds = None
        if self.supervision_head is not None:
            if location_tokens is None:
                raise ValueError("the supervision head requires an AttentionPooler")
            supervision_preds = self.supervision_head(
                location_tokens, x, location_valid=location_valid
            )

        student_outputs: dict | None = None
        if location_tokens is not None:
            student_outputs = {
                "location_tokens": rearrange(location_tokens, "b h w d -> b (h w) d"),
                "student_location_tokens": None,
                "location_valid_grid": location_valid,
                "location_valid": (
                    rearrange(location_valid, "b h w -> b (h w)")
                    if location_valid is not None
                    else None
                ),
            }
        if student_location_tokens is not None:
            assert student_outputs is not None, (
                "a projection student cannot exist without an AttentionPooler"
            )
            student_outputs["student_location_tokens"] = rearrange(
                student_location_tokens, "b h w d -> b (h w) d"
            )
        if window_location_tokens is not None:
            assert student_outputs is not None
            student_outputs["window_location_tokens"] = window_location_tokens
        if self.pixel_distill_heads is not None:
            if location_tokens is None:
                raise ValueError("pixel distill heads need per-cell location tokens")
            assert student_outputs is not None
            if pixel_window is not None:
                rows0, cols0, window = pixel_window
                for name, head in self.pixel_distill_heads.items():
                    student_outputs[f"window_{name}_tokens"] = head(
                        location_tokens, rows0, cols0, window, patch_size
                    )
            else:
                # No window this step (e.g. a 1-pixel sample): keep every head
                # parameter in the graph with a zero term the train module adds.
                zero = location_tokens.new_zeros((1,), dtype=torch.long)
                student_outputs["pixel_distill_zero"] = sum(
                    head(location_tokens, zero, zero, 1, patch_size).sum() * 0.0
                    for head in self.pixel_distill_heads.values()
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
        if self.ema_target_encoder is not None:
            self.ema_target_encoder.apply_fsdp(**fsdp_config)
        if self.reconstructor:
            self.reconstructor.apply_fsdp(**fsdp_config)
        if self.pixel_recon_head is not None:
            fully_shard(self.pixel_recon_head, **fsdp_config)
        if self.hc_recon is not None:
            self.hc_recon.apply_fsdp(**fsdp_config)
        if self.pixel_distill_heads is not None:
            fully_shard(self.pixel_distill_heads, **fsdp_config)
        if self.supervision_head is not None:
            fully_shard(self.supervision_head, **fsdp_config)
        if self.location_token_distillation_head is not None:
            fully_shard(self.location_token_distillation_head, **fsdp_config)
        # TODO: More finegrained wrapping of the encoder transformer layers next time
        fully_shard(self, **fsdp_config)
        register_fsdp_forward_method(self.target_encoder, "forward")
        if self.ema_target_encoder is not None:
            register_fsdp_forward_method(self.ema_target_encoder, "forward")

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
    # Modalities whose raw (normalized) bands are reconstructed from the decoded
    # tokens by a linear head (MAE-style auxiliary target; see nn/conv_skip.py).
    pixel_recon_modalities: list[str] | None = None
    # Second latent target from an EMA copy of the encoder at full depth (predicted by
    # the decoder's aux output head, which this requires); see LatentMIM.
    ema_target_encoder: bool = False
    # Per-patch capture reconstructor from the HC encoder's stage-A CLS tokens (arms
    # HCR / HCRL; see nn/hc_recon.py). Training only.
    hc_recon_config: HcReconConfig | None = None
    # Optional training-only per-pixel distillation heads on the per-cell location
    # tokens (arms HC-D2 / HC-D2T; see nn/pixel_distill_head.py).
    pixel_distill_head_config: PixelDistillHeadConfig | None = None

    def __post_init__(self) -> None:
        """Coerce raw dict hc_recon / pixel distill head configs (checkpoint configs)."""
        if isinstance(self.hc_recon_config, dict):
            self.hc_recon_config = HcReconConfig(
                **{
                    k: v
                    for k, v in self.hc_recon_config.items()
                    if k != Config.CLASS_NAME_FIELD
                }
            )
        if isinstance(self.pixel_distill_head_config, dict):
            self.pixel_distill_head_config = PixelDistillHeadConfig(
                **{
                    k: v
                    for k, v in self.pixel_distill_head_config.items()
                    if k != Config.CLASS_NAME_FIELD
                }
            )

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
        if self.ema_target_encoder != getattr(
            self.decoder_config, "aux_output_head", False
        ):
            raise ValueError(
                "ema_target_encoder and decoder_config.aux_output_head must be set "
                "together (the aux head predicts the EMA target)"
            )
        if (
            self.supervision_head_config is not None
            and not encoder_uses_location_tokens
        ):
            raise ValueError(
                "the supervision heads read the location-token grid, so "
                "supervision_head_config requires the encoder AttentionPooler"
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
        pixel_recon_head = None
        if self.pixel_recon_modalities:
            decoder_out = (
                self.decoder_config.output_embedding_size
                or self.decoder_config.encoder_embedding_size
            )
            pixel_recon_head = PixelReconHead(
                modalities=self.pixel_recon_modalities,
                in_dim=decoder_out,
                tokenization_config=self.encoder_config.tokenization_config,
            )
        return LatentMIM(
            encoder=encoder,
            decoder=decoder,
            reconstructor=reconstructor,
            supervision_head=supervision_head,
            location_token_distillation_head=location_token_distillation_head,
            projection_only_target=self.projection_only_target,
            pixel_recon_head=pixel_recon_head,
            ema_target_encoder=self.ema_target_encoder,
            hc_recon=(
                self.hc_recon_config.build()
                if self.hc_recon_config is not None
                else None
            ),
            pixel_distill_heads=(
                self.pixel_distill_head_config.build()
                if self.pixel_distill_head_config is not None
                else None
            ),
        )
