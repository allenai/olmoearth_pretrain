"""Simple set up of latent predictor."""

import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
from einops import rearrange
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.fsdp import (
    MixedPrecisionPolicy,
    fully_shard,
    register_fsdp_forward_method,
)

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.register_distillation_head import (
    RegisterDistillationHead,
    RegisterDistillationHeadConfig,
)
from olmoearth_pretrain.nn.seasonal import RangeHeads, SeasonalConfig
from olmoearth_pretrain.nn.strata_aux import (
    EmaInvarianceConfig,
    RecDiscHeadConfig,
    build_ema_teacher,
)
from olmoearth_pretrain.nn.strata_losses import (
    MixupConfig,
    ResidRecConfig,
    ResidRecHead,
    SplitInvarianceConfig,
    resid_rec_head_widths,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHead,
    SupervisionHeadConfig,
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
        register_distillation_head: RegisterDistillationHead | None = None,
        projection_only_target: bool = False,
        recdisc_head: nn.Module | None = None,
        recdisc_config: RecDiscHeadConfig | None = None,
        ema_invariance_predictor: nn.Module | None = None,
        ema_invariance_config: EmaInvarianceConfig | None = None,
        split_predictor: nn.Module | None = None,
        split_invariance_config: SplitInvarianceConfig | None = None,
        mixup_predictor: nn.Module | None = None,
        mixup_config: MixupConfig | None = None,
        resid_rec_head: nn.Module | None = None,
        resid_rec_config: ResidRecConfig | None = None,
        slow_ema_decay: float | None = None,
        seasonal_config: SeasonalConfig | None = None,
        seasonal_teacher: nn.Module | None = None,
        range_heads: nn.Module | None = None,
    ):
        """Initialize the Latent MIM Style.

        Args:
            encoder: The encoder to use.
            decoder: The decoder to use.
            reconstructor: Optional reconstructor for auto-encoding.
            supervision_head: Optional supervision head for direct supervision of
                decode-only modalities from the encoder's register grid.
            register_distillation_head: Optional head that distils the register grid
                into the encoder's detached student (owns the per-prefix
                back-projections and computes the loss). Training-only, like the
                supervision head.
            projection_only_target: If True, the target encoder is only the frozen
                initial projection (patch embeddings + optional embedding projector)
                instead of a full copy of the encoder. Only valid when all token
                exit depths are 0 and the target is never EMA-updated
                (ema_decay=(1.0, 1.0)).
            recdisc_head: Optional Strata recdisc head (``nn.strata_aux``); training-only.
            recdisc_config: Its config (loss hyperparameters).
            ema_invariance_predictor: Optional predictor for the Strata EMA-teacher
                invariance loss; training-only.
            ema_invariance_config: Its config. When set, a frozen EMA copy of the
                encoder (``ema_encoder``) is built as the teacher.
            split_predictor: Predictor for the split (time-block view) loss
                (``nn.strata_losses``); training-only.
            split_invariance_config: Its config. When set, a frozen EMA copy of the
                encoder (``split_ema_encoder``) is the full-view teacher.
            mixup_predictor: Predictor for the mixup loss; training-only.
            mixup_config: Its config.
            resid_rec_head: Residual pixel-regression head on decoded tokens.
            resid_rec_config: Its config.
            slow_ema_decay: When set, keep a frozen copy of the encoder
                (``slow_ema_encoder``) updated as an EMA of the weights at this
                momentum. Never used in training; saved for evaluation.
            seasonal_config: Seasonal distillation options (``nn.seasonal``).
            seasonal_teacher: The frozen v1.3 encoder the seasonal loss distils from;
                always kept in eval mode.
            range_heads: The per-range heads applied to the student's embedding.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.reconstructor = reconstructor
        self.supervision_head = supervision_head
        self.register_distillation_head = register_distillation_head
        if projection_only_target:
            self.target_encoder: nn.Module = FrozenTargetProjection(self.encoder)
        else:
            self.target_encoder = deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        # Strata auxiliary losses (olmoearth_pretrain.nn.strata_aux); training-only.
        self.recdisc_head = recdisc_head
        self.recdisc_config = recdisc_config
        self.ema_invariance_predictor = ema_invariance_predictor
        self.ema_invariance_config = ema_invariance_config
        self.ema_encoder: nn.Module | None = None
        if ema_invariance_config is not None:
            self.ema_encoder = build_ema_teacher(self.encoder)
        # Strata losses, second batch (olmoearth_pretrain.nn.strata_losses).
        self.split_predictor = split_predictor
        self.split_invariance_config = split_invariance_config
        self.split_ema_encoder: nn.Module | None = None
        if split_invariance_config is not None:
            self.split_ema_encoder = build_ema_teacher(self.encoder)
        self.mixup_predictor = mixup_predictor
        self.mixup_config = mixup_config
        self.resid_rec_head = resid_rec_head
        self.resid_rec_config = resid_rec_config
        self.slow_ema_decay = slow_ema_decay
        self.slow_ema_encoder: nn.Module | None = None
        if slow_ema_decay is not None:
            self.slow_ema_encoder = build_ema_teacher(self.encoder)
        # Seasonal distillation (olmoearth_pretrain.nn.seasonal).
        self.seasonal_config = seasonal_config
        self.seasonal_teacher = seasonal_teacher
        if seasonal_teacher is not None:
            for p in seasonal_teacher.parameters():
                p.requires_grad = False
            seasonal_teacher.eval()
        self.range_heads = range_heads

    def train(self, mode: bool = True) -> "LatentMIM":
        """Set train/eval mode; the seasonal teacher always stays in eval mode."""
        super().train(mode)
        if self.seasonal_teacher is not None:
            self.seasonal_teacher.eval()
        return self

    def forward(
        self,
        x: MaskedOlmoEarthSample,
        patch_size: int,
        query_pixel_shift: torch.Tensor | dict[str, torch.Tensor] | None = None,
        pooled_queries: dict[str, Any] | None = None,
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
            query_pixel_shift: Optional decoder query shift for pixel-resolution
                targets, one ``[B, h_p, w_p, 2]`` tensor or a ``{modality: shift}``
                dict (see ``olmoearth_pretrain.nn.pixel_targets``). None keeps the
                queries on the patch grid.
            pooled_queries: Optional ``{modality: PooledPixelQueries}`` for the
                pooled pixel-target draw: the decoder then decodes these slots
                (``Predictor.forward_pooled``) instead of one query per masked token.

        Returns:
            latent: embeddings from encoder
            decoded: predictions from decoder for masked tokens
            latent_projected_and_pooled: pooled tokens for contrastive loss
            reconstructed: MAE predictions if enabled
            extra_metrics: additional metrics to log
            supervision_preds: per-modality supervision predictions (or None)
            student_outputs: register-grid outputs when the encoder has a
                Perceiver (else None): the teacher ``registers`` and, with a
                student, the ``student_registers``. Consumed by the train module's
                distillation losses. The two grids are FLATTENED to ``[B, N, D]``
                here: every consumer (Gram, cosine) is relational over cells and
                takes a token sequence.
        """
        # TODO: Input And outputs here are not consistent between encoder and decoder need a tokensandmaks++
        output_dict = self.encoder(x, patch_size=patch_size)
        token_norm_stats = output_dict.pop("token_norm_stats", None)
        latent, latent_projected_and_pooled, decoder_kwargs = unpack_encoder_output(
            output_dict
        )
        # The decoder reads only the registers; the student projection is for the
        # train module's losses (and evals), never a decoder input.
        student_registers = decoder_kwargs.pop("student_registers", None)
        extra_metrics = {}
        if token_norm_stats is not None:
            extra_metrics["token_norm_stats"] = token_norm_stats
        reconstructed = None
        if self.reconstructor:
            reconstructed = self.reconstructor(latent, x.timestamps, patch_size)
        if pooled_queries is not None:
            decoded = self.decoder.forward_pooled(
                latent,
                timestamps=x.timestamps,
                patch_size=patch_size,
                pooled=pooled_queries,
                **decoder_kwargs,
            )
        else:
            if query_pixel_shift is not None:
                decoder_kwargs["query_pixel_shift"] = query_pixel_shift
            decoded = self.decoder(
                latent, timestamps=x.timestamps, patch_size=patch_size, **decoder_kwargs
            )

        # The encoder hands back the register grid as [B, n_h, n_w, D]; it is
        # otherwise visible only inside decoder_kwargs.
        registers = decoder_kwargs.get("registers")
        supervision_preds = None
        if self.supervision_head is not None:
            if registers is None:
                raise ValueError("the supervision head requires a Perceiver")
            supervision_preds = self.supervision_head(registers, x)

        student_outputs: dict | None = None
        if registers is not None:
            student_outputs = {
                "registers": rearrange(registers, "b h w d -> b (h w) d"),
                "student_registers": None,
                # Unflattened, for the Strata auxiliary losses.
                "register_grid": registers,
            }
        if student_registers is not None:
            assert student_outputs is not None, (
                "a projection student cannot exist without a Perceiver"
            )
            student_outputs["student_registers"] = rearrange(
                student_registers, "b h w d -> b (h w) d"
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
        if self.register_distillation_head is not None:
            fully_shard(self.register_distillation_head, **fsdp_config)
        if (
            self.recdisc_head is not None
            or self.ema_invariance_config is not None
            or self.split_invariance_config is not None
            or self.mixup_config is not None
            or self.resid_rec_head is not None
            or self.slow_ema_decay is not None
            or self.seasonal_config is not None
        ):
            raise NotImplementedError(
                "the Strata auxiliary losses are only wired for replicated (ddp) training"
            )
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
    # Register-grid supervision heads (read the encoder's Perceiver).
    supervision_head_config: SupervisionHeadConfig | None = None
    # Distillation of the register grid into the Perceiver's detached student.
    register_distillation_head_config: RegisterDistillationHeadConfig | None = None
    projection_only_target: bool = False
    # Strata auxiliary losses (olmoearth_pretrain.nn.strata_aux).
    recdisc_head_config: RecDiscHeadConfig | None = None
    ema_invariance_config: EmaInvarianceConfig | None = None
    # Strata losses, second batch (olmoearth_pretrain.nn.strata_losses).
    split_invariance_config: SplitInvarianceConfig | None = None
    mixup_config: MixupConfig | None = None
    resid_rec_config: ResidRecConfig | None = None
    # EMA-of-weights copy of the encoder, for evaluation only.
    slow_ema_decay: float | None = None
    # Seasonal distillation from a frozen v1.3 teacher (olmoearth_pretrain.nn.seasonal).
    seasonal_config: SeasonalConfig | None = None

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
        encoder_uses_registers = self.encoder_config.perceiver_config is not None
        decoder_uses_registers = getattr(self.decoder_config, "use_perceiver", False)
        if encoder_uses_registers != decoder_uses_registers:
            raise ValueError(
                "the decoder's use_perceiver must match whether the encoder "
                "has a perceiver_config"
            )
        if self.encoder_config.perceiver_config is not None:
            # The decoder cross-attends the grid the encoder ships, so its width must
            # match the bottleneck's register_dim.
            encoder_register_dim = self.encoder_config.perceiver_config.register_dim
            if self.decoder_config.register_dim != encoder_register_dim:
                raise ValueError(
                    "decoder_config.register_dim "
                    f"({self.decoder_config.register_dim}) must match the encoder's "
                    f"shipped register dim ({encoder_register_dim})"
                )
        if self.supervision_head_config is not None and not encoder_uses_registers:
            raise ValueError(
                "the supervision heads read the register grid, so "
                "supervision_head_config requires the encoder Perceiver"
            )
        if (
            self.recdisc_head_config is not None
            or self.ema_invariance_config is not None
            or self.split_invariance_config is not None
            or self.mixup_config is not None
        ) and not encoder_uses_registers:
            raise ValueError("the Strata auxiliary losses need the encoder Perceiver")
        if self.register_distillation_head_config is not None:
            perceiver_config = self.encoder_config.perceiver_config
            if perceiver_config is None or perceiver_config.sorted_student_dims is None:
                raise ValueError(
                    "register_distillation_head_config requires a Perceiver with a "
                    "student (perceiver_config.student_dims)"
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
            # Heads read the register grid, so embedding_dim is the width that grid is
            # shipped at: the bottleneck's register_dim.
            assert self.encoder_config.perceiver_config is not None
            supervision_head = self.supervision_head_config.build(
                embedding_dim=self.encoder_config.perceiver_config.register_dim,
                max_patch_size=self.encoder_config.max_patch_size,
            )
        register_distillation_head = None
        if self.register_distillation_head_config is not None:
            perceiver_config = self.encoder_config.perceiver_config
            assert perceiver_config is not None
            assert perceiver_config.sorted_student_dims is not None
            register_distillation_head = self.register_distillation_head_config.build(
                register_dim=perceiver_config.register_dim,
                student_dims=perceiver_config.sorted_student_dims,
            )
        recdisc_head = None
        ema_invariance_predictor = None
        if (
            self.recdisc_head_config is not None
            or self.ema_invariance_config is not None
        ):
            assert self.encoder_config.perceiver_config is not None
            register_dim = self.encoder_config.perceiver_config.register_dim
            if self.recdisc_head_config is not None:
                # Targets are the frozen exit-0 projection: encoder (output) width.
                target_dim = (
                    self.encoder_config.output_embedding_size
                    or self.encoder_config.embedding_size
                )
                recdisc_head = self.recdisc_head_config.build(
                    register_dim=register_dim, target_dim=target_dim
                )
            if self.ema_invariance_config is not None:
                ema_invariance_predictor = self.ema_invariance_config.build_predictor(
                    register_dim
                )
        split_predictor = None
        mixup_predictor = None
        if self.split_invariance_config is not None or self.mixup_config is not None:
            assert self.encoder_config.perceiver_config is not None
            register_dim = self.encoder_config.perceiver_config.register_dim
            if self.split_invariance_config is not None:
                split_predictor = self.split_invariance_config.build_predictor(
                    register_dim
                )
            if self.mixup_config is not None:
                mixup_predictor = self.mixup_config.build_predictor(register_dim)
        resid_rec_head = None
        if self.resid_rec_config is not None:
            token_dim = (
                self.encoder_config.output_embedding_size
                or self.encoder_config.embedding_size
            )
            resid_rec_head = ResidRecHead(
                token_dim,
                resid_rec_head_widths(
                    self.resid_rec_config,
                    getattr(self.encoder_config, "tokenization_config", None),
                ),
            )
        seasonal_teacher = None
        range_heads = None
        if self.seasonal_config is not None:
            self.seasonal_config.validate()
            seasonal_teacher = build_seasonal_teacher(
                self.encoder_config, self.seasonal_config.teacher_checkpoint
            )
            range_heads = RangeHeads(
                dim=self.seasonal_config.embedding_dim, kind=self.seasonal_config.head
            )
        model = LatentMIM(
            encoder=encoder,
            decoder=decoder,
            reconstructor=reconstructor,
            supervision_head=supervision_head,
            register_distillation_head=register_distillation_head,
            projection_only_target=self.projection_only_target,
            recdisc_head=recdisc_head,
            recdisc_config=self.recdisc_head_config,
            ema_invariance_predictor=ema_invariance_predictor,
            ema_invariance_config=self.ema_invariance_config,
            split_predictor=split_predictor,
            split_invariance_config=self.split_invariance_config,
            mixup_predictor=mixup_predictor,
            mixup_config=self.mixup_config,
            resid_rec_head=resid_rec_head,
            resid_rec_config=self.resid_rec_config,
            slow_ema_decay=self.slow_ema_decay,
            seasonal_config=self.seasonal_config,
            seasonal_teacher=seasonal_teacher,
            range_heads=range_heads,
        )
        if (
            self.seasonal_config is not None
            and self.seasonal_config.init_student_from_teacher
        ):
            state = load_v13_state_dict(self.seasonal_config.teacher_checkpoint)
            own = model.state_dict()
            # Only tensors whose name and shape match (the decoder/heads of a modified
            # config may differ); report what was skipped.
            load = {
                k: v for k, v in state.items() if k in own and own[k].shape == v.shape
            }
            result = model.load_state_dict(load, strict=False)
            skipped = sorted(set(state) - set(load))
            student_missing = [
                k
                for k in result.missing_keys
                if k.startswith("encoder.") and not k.startswith("encoder.prefix")
            ]
            logger.info(
                f"seasonal: initialised {len(load)} tensors from "
                f"{self.seasonal_config.teacher_checkpoint}; skipped {len(skipped)} "
                f"({skipped[:8]}); encoder tensors left at init: {student_missing[:8]}"
            )
            if student_missing:
                raise ValueError(
                    f"seasonal init left encoder tensors uninitialised: {student_missing}"
                )
        return model


def load_v13_state_dict(checkpoint_dir: str) -> dict[str, torch.Tensor]:
    """The legacy-named v1.3 ``weights.pth`` with keys renamed to this codebase.

    The conversion names the student readout ``encoder.perceiver.student.*``; here it
    is ``encoder.register_student.*``. Everything else matches.
    """
    state = torch.load(
        f"{checkpoint_dir}/weights.pth", map_location="cpu", weights_only=True
    )
    return {
        k.replace("encoder.perceiver.student.", "encoder.register_student."): v
        for k, v in state.items()
    }


def build_seasonal_teacher(encoder_config: Config, checkpoint_dir: str) -> nn.Module:
    """Frozen v1.3 encoder for the seasonal loss: the release encoder config, v1.3 weights.

    Built from a copy of ``encoder_config`` with the student-only switches reset
    (non-causal attention, detached student readout), so a causal or non-detached
    student still distils from the released model.
    """
    config = deepcopy(encoder_config)
    if hasattr(config, "temporal_causal"):
        config.temporal_causal = None
    perceiver = getattr(config, "perceiver_config", None)
    if perceiver is not None and hasattr(perceiver, "student_detach"):
        perceiver.student_detach = None
    teacher = config.build()
    state = load_v13_state_dict(checkpoint_dir)
    prefix = "encoder."
    enc_state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    result = teacher.load_state_dict(enc_state, strict=False)
    if result.missing_keys:
        raise ValueError(f"seasonal teacher is missing tensors: {result.missing_keys}")
    if result.unexpected_keys:
        logger.info(f"seasonal teacher ignored tensors: {result.unexpected_keys[:8]}")
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    return teacher
