"""Training and optimizer abstraction for OlmoEarth Pretrain."""

from dataclasses import dataclass, field
from logging import getLogger
from typing import Any

import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from olmo_core.distributed.parallel import DataParallelConfig
from olmo_core.distributed.utils import get_local_rank, get_local_tensor
from olmo_core.optim import OptimConfig
from olmo_core.optim.scheduler import Scheduler
from olmo_core.train.common import ReduceType

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.transform import TransformConfig
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.latent_mim import (
    AUX_DECODED_KEY,
    FrozenTargetProjection,
    LatentMIM,
)
from olmoearth_pretrain.nn.open_set_pixel_head import finalize_open_set_metrics
from olmoearth_pretrain.nn.pixel_targets import (
    gather_pixels,
    offsets_to_query_shift,
    sample_pixel_offsets,
    spatial_token_grid,
)
from olmoearth_pretrain.nn.supervision_head import compute_supervision_loss
from olmoearth_pretrain.nn.utils import unpack_encoder_output
from olmoearth_pretrain.train.cast_once import LinearWeightCaster
from olmoearth_pretrain.train.chunked_forward import chunked_forward
from olmoearth_pretrain.train.fine_patch_distill import (
    crop_pixel_window,
    fine_patch_distill_loss,
    load_frozen_teacher_encoder,
    num_distill_samples,
    sample_side,
    teacher_tokens_per_sample,
)
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.subpatch_offset_loss import subpatch_offset_loss
from olmoearth_pretrain.train.train_module.train_module import (
    OlmoEarthTrainModule,
    OlmoEarthTrainModuleConfig,
)
from olmoearth_pretrain.train.utils import split_masked_batch

logger = getLogger(__name__)


@dataclass
class LatentMIMTrainModuleConfig(OlmoEarthTrainModuleConfig):
    """A configuration class for building :class:`LatentMIMTrainModule` instances.

    Args:
        loss_config: The loss configuration for the model.
        masking_config: The masking configuration for the model.
        ema_decay: EMA decay rate for target encoder (default: 0.99).
        pixel_targets: Score each masked token on one uniformly drawn pixel of its
            cell instead of on the whole patch (see
            ``olmoearth_pretrain.nn.pixel_targets``). Same number of decode
            queries; requires the projection-only target.
        subpatch_offset_loss_weight: Weight on the sub-patch offset loss (see
            ``olmoearth_pretrain.train.subpatch_offset_loss``), applied when location
            queries are finer than the patch size.
        cast_linear_weights_once: Under bf16 autocast, cast every ``nn.Linear``
            weight to bf16 once per train step instead of once per use, and its
            gradient back to fp32 in one kernel (see
            ``olmoearth_pretrain.train.cast_once``). Same results, fewer kernel
            launches. Requires replicated (ddp) or no data parallelism.
        ema_target_decay: ``(start, end)`` EMA decay of the model's
            ``ema_target_encoder`` (linear in the step, like ``ema_decay``). Only
            used when the model has one.
        ema_target_loss_weight: Weight on the EMA-target latent loss (the
            ``loss_config`` loss between the decoder's aux-head predictions and the
            EMA encoder's full-depth tokens), added to the main latent loss.
        ema_target_modalities: Modalities the EMA target covers. The EMA encoder
            runs on the unmasked sample restricted to these, so decode-only map
            modalities (never encoder inputs) must be left out. Required with an
            ``ema_target_encoder``.
        distill_teacher_checkpoint: If set, distill a frozen teacher encoder (loaded
            from this pretraining checkpoint; kept out of the model and its
            checkpoints) into the student's per-pixel location tokens (see
            ``olmoearth_pretrain.train.fine_patch_distill``).
        distill_teacher_patch_size: The teacher's patch size (its location queries
            are per pixel).
        distill_window_px: Side of the random pixel window per sample (capped at the
            sample side, rounded down to a multiple of the teacher patch size).
        distill_teacher_cost_budget: Teacher cost per microbatch in linear-equivalent
            tokens (``fine_patch_distill.num_distill_samples``); sets how many
            samples of each microbatch get a teacher window.
        distill_loss_weight: Weight on the smooth-L1 distillation loss.
        distill_max_teacher_timesteps: If set, the teacher sees only the first this
            many timesteps (a cheaper fallback).
        distill_modalities: Modalities the teacher sees (encoder inputs only).
        max_forward_location_queries: If set, a microbatch with more location queries
            than this (samples x queries per sample) runs the model forward in
            ``ceil(total / max_forward_location_queries)`` batch chunks
            (``olmoearth_pretrain.train.chunked_forward``): the losses still see the
            whole microbatch, so the loss and gradients are unchanged; only the peak
            activation memory drops, for one extra forward pass on those steps.
        max_forward_spatial_tokens: Same, for the token grid: a microbatch with more
            spatial tokens than this (samples x token rows x token columns, which sets
            the token count of every space-only and static modality) also runs in
            chunks; the chunk count is the larger of the two rules.
        open_set_masked_weight: Weight on the open-set head loss(es) on the masked
            (online, SSL) view's location tokens; 0 = no head on that view.
        open_set_unmasked_weight: Weight on the open-set head loss(es) on a second
            online encoder forward of the UNMASKED imagery (eval-like input; same
            patch size and location-query patch size); 0 = off. Its loss is
            backpropagated right away, before the masked forward, so the two graphs
            never coexist.
        open_set_unmasked_start_step: First global step with the unmasked view on.
        open_set_unmasked_modalities: Modalities the unmasked view encodes (encoder
            inputs only; the decode-only maps and label layers must be left out).
        max_forward_unmasked_location_queries / max_forward_unmasked_spatial_tokens:
            The chunking rules of the unmasked view's encoder forward (as
            ``max_forward_*``; None = never chunk).
        max_forward_unmasked_tokens: Also chunk so that each chunk encodes at most
            this many non-missing tokens (patch x timestep x band set); None = off.
        open_set_student_weight: Relative weight of the model's
            ``open_set_student_head`` (on the AttentionPooler student's first
            ``open_set_student_dim`` channels), applied on every view with the
            view's weight.
        open_set_student_coupled: If True, the student head reads the student applied
            to the NON-detached location tokens, so its gradient reaches the pooler
            and the encoder (the distillation loss still reads the detached student).
        feature_distill_checkpoint: If set, location-token feature distillation to a
            FROZEN teacher encoder loaded from this checkpoint directory (config.json +
            weights.pth or model_and_optim/; e.g. the release model the run starts
            from). Every step, the online encoder encodes the UNMASKED imagery of
            ``open_set_unmasked_modalities`` (the unmasked view's forward path, shared
            with the unmasked open-set head when that is on too) and its location
            tokens are pulled towards the teacher's tokens of the same input (teacher
            in eval mode, no grad, same patch size / location-query patch size):
            loss = mean over tokens of ``1 - cos(student, teacher)``, in fp32. The
            teacher is kept out of the model (never trained, wrapped or checkpointed;
            reloaded on resume).
        feature_distill_weight: Weight on that loss.
    """

    loss_config: LossConfig = field(
        default_factory=lambda: LossConfig(loss_config={"type": "patch_discrimination"})
    )
    mae_loss_config: LossConfig | None = None
    masking_config: MaskingConfig = field(
        default_factory=lambda: MaskingConfig(strategy_config={"type": "random"})
    )
    token_exit_cfg: dict[str, int] = field(
        default_factory=lambda: {modality: 0 for modality in Modality.names()}
    )
    ema_decay: tuple[float, float] = (0.996, 1.0)
    max_grad_norm: float = 1.0
    pixel_targets: bool = False
    subpatch_offset_loss_weight: float = 0.0
    cast_linear_weights_once: bool = False
    ema_target_decay: tuple[float, float] = (0.999, 1.0)
    ema_target_loss_weight: float = 1.0
    ema_target_modalities: list[str] | None = None
    distill_teacher_checkpoint: str | None = None
    distill_teacher_patch_size: int = 2
    distill_window_px: int = 32
    distill_teacher_cost_budget: float = 150_000.0
    distill_loss_weight: float = 1.0
    distill_max_teacher_timesteps: int | None = None
    distill_modalities: list[str] | None = None
    max_forward_location_queries: int | None = None
    max_forward_spatial_tokens: int | None = None
    open_set_masked_weight: float = 1.0
    open_set_unmasked_weight: float = 0.0
    open_set_unmasked_start_step: int = 0
    open_set_unmasked_modalities: list[str] | None = None
    max_forward_unmasked_location_queries: int | None = None
    max_forward_unmasked_spatial_tokens: int | None = None
    max_forward_unmasked_tokens: int | None = None
    open_set_student_weight: float = 1.0
    open_set_student_coupled: bool = False
    feature_distill_checkpoint: str | None = None
    feature_distill_weight: float = 1.0

    def build(
        self,
        model: LatentMIM,
        device: torch.device | None = None,
    ) -> "LatentMIMTrainModule":
        """Build the corresponding :class:`LatentMIMTrainModule`.

        Args:
            model: The model to train.
            device: The device to train on.
        """
        kwargs = self.prepare_kwargs()
        return LatentMIMTrainModule(
            model=model,
            device=device,
            **kwargs,
        )


def location_token_grid(
    student_outputs: dict[str, Any] | None,
    batch: MaskedOlmoEarthSample,
    patch_size: int,
    location_query_patch_size: int | None,
) -> torch.Tensor:
    """``[B, n_h, n_w, D]`` location tokens from the model's flattened ``[B, N, D]`` ones."""
    if student_outputs is None:
        raise ValueError("the open-set head requires an AttentionPooler")
    tokens = student_outputs["location_tokens"]
    h_p, w_p = spatial_token_grid(batch, patch_size)
    per_token = patch_size // (location_query_patch_size or patch_size)
    return tokens.reshape(
        tokens.shape[0], h_p * per_token, w_p * per_token, tokens.shape[-1]
    )


def token_grid(
    tokens: torch.Tensor,
    batch: MaskedOlmoEarthSample,
    patch_size: int,
    location_query_patch_size: int | None,
) -> torch.Tensor:
    """``[B, N, D]`` flattened location-query outputs -> ``[B, n_h, n_w, D]``."""
    h_p, w_p = spatial_token_grid(batch, patch_size)
    per_token = patch_size // (location_query_patch_size or patch_size)
    return tokens.reshape(
        tokens.shape[0], h_p * per_token, w_p * per_token, tokens.shape[-1]
    )


def unmasked_encoder_tokens(batch: MaskedOlmoEarthSample, patch_size: int) -> int:
    """Non-missing encoder tokens of ``batch``'s spatial modalities at ``patch_size``.

    Counts one token per (patch, timestep, band set) whose mask is not MISSING; masks
    are constant within a patch, so the top-left pixel of each patch stands for it.
    """
    total = 0
    for name in batch.modalities:
        if not Modality.get(name).is_spatial:
            continue
        mask = getattr(batch, batch.get_masked_modality_name(name), None)
        if mask is None:
            continue
        grid = mask[:, ::patch_size, ::patch_size]
        total += int((grid != MaskValue.MISSING.value).sum())
    return total


def restrict_modalities(
    batch: MaskedOlmoEarthSample, keep: list[str]
) -> MaskedOlmoEarthSample:
    """``batch`` with every modality not in ``keep`` (and its mask) set to None."""
    drop: dict[str, None] = {}
    for m in batch.modalities:
        if m not in keep:
            drop[m] = None
            drop[batch.get_masked_modality_name(m)] = None
    return batch._replace(**drop)


class LatentMIMTrainModule(OlmoEarthTrainModule):
    """A :class:`TrainModule`.

    Initialize the training module.

    Args:
        model: The transformer model to train.
        optim: The corresponding optimizer config.
        transform_config: The transform configuration for the model.
        masking_config: The masking configuration for the model.
        loss_config: The loss configuration for the model.
        mae_loss_config: Optional loss config for masked auto-encoding.
        rank_microbatch_size: The rank microbatch size in instances.
        compile_model: Whether to compile to the model.
        dp_config: Data parallel configuration for the model.
        loss_fn: Loss function to use.
        compile_loss: Whether to compile the loss function.
        autocast_precision: Enable AMP with this data type.
        max_grad_norm: Clip gradient norms to this value.
        scheduler: Optional learning rate scheduler.
        device: The device to train on.
        state_dict_save_opts: Override state dict options for saving.
        state_dict_load_opts: Override state dict options for loading.
        token_exit_cfg: The token exit configuration for the model.
    """

    def __init__(
        self,
        model: LatentMIM,
        optim_config: OptimConfig,
        transform_config: TransformConfig,
        masking_config: MaskingConfig,
        loss_config: LossConfig,
        rank_microbatch_size: int,
        token_exit_cfg: dict[str, int],
        mae_loss_config: LossConfig | None = None,
        compile_model: bool = False,
        dp_config: DataParallelConfig | None = None,
        compile_loss: bool = False,
        autocast_precision: torch.dtype | None = None,
        max_grad_norm: float | None = None,
        scheduler: Scheduler | None = None,
        device: torch.device | None = None,
        state_dict_save_opts: dist_cp_sd.StateDictOptions | None = None,
        state_dict_load_opts: dist_cp_sd.StateDictOptions | None = None,
        ema_decay: tuple[float, float] = (0.996, 1.0),
        regularizer_config: LossConfig | None = None,
        find_unused_parameters: bool = True,
        pixel_targets: bool = False,
        subpatch_offset_loss_weight: float = 0.0,
        cast_linear_weights_once: bool = False,
        ema_target_decay: tuple[float, float] = (0.999, 1.0),
        ema_target_loss_weight: float = 1.0,
        ema_target_modalities: list[str] | None = None,
        distill_teacher_checkpoint: str | None = None,
        distill_teacher_patch_size: int = 2,
        distill_window_px: int = 32,
        distill_teacher_cost_budget: float = 150_000.0,
        distill_loss_weight: float = 1.0,
        distill_max_teacher_timesteps: int | None = None,
        distill_modalities: list[str] | None = None,
        max_forward_location_queries: int | None = None,
        max_forward_spatial_tokens: int | None = None,
        open_set_masked_weight: float = 1.0,
        open_set_unmasked_weight: float = 0.0,
        open_set_unmasked_start_step: int = 0,
        open_set_unmasked_modalities: list[str] | None = None,
        max_forward_unmasked_location_queries: int | None = None,
        max_forward_unmasked_spatial_tokens: int | None = None,
        max_forward_unmasked_tokens: int | None = None,
        open_set_student_weight: float = 1.0,
        open_set_student_coupled: bool = False,
        feature_distill_checkpoint: str | None = None,
        feature_distill_weight: float = 1.0,
        init_weights_path: str | None = None,
        init_weights_allow_missing: list[str] | None = None,
        init_weights_ignore: list[str] | None = None,
    ):
        """Initialize the training module.

        Args:
            model: The transformer model to train.
            optim_config: The corresponding optimizer config.
            transform_config: The transform configuration for the model.
            masking_config: The masking configuration for the model.
            loss_config: The loss configuration for the model.
            rank_microbatch_size: The rank microbatch size in instances.
            compile_model: Whether to compile to the model.
            dp_config: Data parallel configuration for the model.
            loss_fn: Loss function to use.
            compile_loss: Whether to compile the loss function.
            autocast_precision: Enable AMP with this data type.
            max_grad_norm: Clip gradient norms to this value.
            scheduler: Optional learning rate scheduler.
            device: The device to train on.
            state_dict_save_opts: Override state dict options for saving.
            state_dict_load_opts: Override state dict options for loading.
            ema_decay: EMA decay rate for target encoder, as a tuple of (start_ema_decay, end_ema_decay)
            token_exit_cfg: The token exit configuration for the model.
            mae_loss_config: Optional loss config for masked auto-encoding.
            regularizer_config: An optional regularizer configuration for the model.
            find_unused_parameters: Whether to find unused parameters in the model, only used for DDP.
            pixel_targets: Score each masked token on one uniformly drawn pixel of
                its cell (decoder query at that pixel's center, target = the frozen
                projection of that pixel). Requires the projection-only target: a
                full target encoder would need a per-pixel forward.
            subpatch_offset_loss_weight: Weight on the sub-patch offset loss.
            cast_linear_weights_once: Cast Linear weights to the autocast dtype once
                per train step (see ``olmoearth_pretrain.train.cast_once``).
            ema_target_decay: ``(start, end)`` EMA decay of the model's
                ``ema_target_encoder``.
            ema_target_loss_weight: Weight on the EMA-target latent loss.
            ema_target_modalities: Modalities the EMA target covers (encoder input
                modalities only).
            distill_teacher_checkpoint: Frozen fine-patch teacher to distill (see
                :class:`LatentMIMTrainModuleConfig`); None = off.
            distill_teacher_patch_size: The teacher's patch size.
            distill_window_px: Pixel window side per distilled sample.
            distill_teacher_cost_budget: Teacher cost per microbatch.
            distill_loss_weight: Weight on the distillation loss.
            distill_max_teacher_timesteps: Cap on the teacher's timesteps.
            distill_modalities: Modalities the teacher sees.
            max_forward_location_queries: Location queries above which a microbatch's
                model forward runs in batch chunks (same loss, less memory).
            max_forward_spatial_tokens: Spatial tokens above which it does too.
            open_set_masked_weight: Open-set loss weight on the masked view.
            open_set_unmasked_weight: Open-set loss weight on the unmasked view.
            open_set_unmasked_start_step: First step with the unmasked view.
            open_set_unmasked_modalities: Modalities the unmasked view encodes.
            max_forward_unmasked_location_queries: Unmasked-view chunking rule.
            max_forward_unmasked_spatial_tokens: Unmasked-view chunking rule.
            max_forward_unmasked_tokens: Unmasked-view chunking rule (encoder tokens).
            open_set_student_weight: Relative weight of the student open-set head.
            open_set_student_coupled: Student head gradient reaches the encoder.
            feature_distill_checkpoint: Frozen teacher for location-token feature
                distillation on the unmasked view (see the config).
            feature_distill_weight: Weight on the feature-distillation loss.
            init_weights_path: Optional ``weights.pth`` to initialize the model from.
            init_weights_allow_missing: Prefixes that may be absent from it.
            init_weights_ignore: Prefixes of it that are not loaded.
        """
        super().__init__(
            model=model,
            optim_config=optim_config,
            transform_config=transform_config,
            rank_microbatch_size=rank_microbatch_size,
            compile_model=compile_model,
            dp_config=dp_config,
            compile_loss=compile_loss,
            autocast_precision=autocast_precision,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler,
            device=device,
            state_dict_save_opts=state_dict_save_opts,
            state_dict_load_opts=state_dict_load_opts,
            find_unused_parameters=find_unused_parameters,
            init_weights_path=init_weights_path,
            init_weights_allow_missing=init_weights_allow_missing,
            init_weights_ignore=init_weights_ignore,
        )
        self.start_ema, self.end_ema = ema_decay
        self.token_exit_cfg = token_exit_cfg
        self.base_loss = loss_config.build()
        self.masking_strategy = masking_config.build()
        self.regularizer = (
            regularizer_config.build() if regularizer_config is not None else None
        )

        self.total_loss_name = self.base_loss.name
        if self.regularizer is not None:
            self.total_loss_name = f"{self.base_loss.name}+{self.regularizer.name}"

        self.mae_loss = mae_loss_config.build() if mae_loss_config is not None else None
        if self.mae_loss is not None:
            self.total_loss_name = f"{self.total_loss_name}+{self.mae_loss.name}"

        self._supervised_modality_names: list[str] = []
        if self.model.supervision_head is not None:
            self._supervised_modality_names = list(
                self.model.supervision_head.modality_configs.keys()
            )
            self.total_loss_name = f"{self.total_loss_name}+supervision"

        has_open_set = getattr(self.model, "open_set_head", None) is not None
        if has_open_set:
            self.total_loss_name = f"{self.total_loss_name}+open_set"
        self.open_set_masked_weight = open_set_masked_weight
        self.open_set_unmasked_weight = open_set_unmasked_weight
        self.open_set_unmasked_start_step = open_set_unmasked_start_step
        self.open_set_unmasked_modalities = open_set_unmasked_modalities
        self.max_forward_unmasked_location_queries = (
            max_forward_unmasked_location_queries
        )
        self.max_forward_unmasked_spatial_tokens = max_forward_unmasked_spatial_tokens
        self.max_forward_unmasked_tokens = max_forward_unmasked_tokens
        self.open_set_student_weight = open_set_student_weight
        self.open_set_student_coupled = open_set_student_coupled
        if open_set_unmasked_weight > 0:
            if not has_open_set:
                raise ValueError("open_set_unmasked_weight needs the open-set head")
            if not open_set_unmasked_modalities:
                raise ValueError(
                    "the unmasked open-set view needs open_set_unmasked_modalities"
                )
            self.total_loss_name = f"{self.total_loss_name}+open_set_unmasked"
        if open_set_student_coupled and (
            getattr(self.model, "open_set_student_head", None) is None
        ):
            raise ValueError("open_set_student_coupled needs open_set_student_head")
        # Feature distillation (plain attribute, like the fine-patch teacher below).
        self.feature_distill_teacher: torch.nn.Module | None = None
        self.feature_distill_weight = feature_distill_weight
        if feature_distill_checkpoint is not None:
            if not open_set_unmasked_modalities:
                raise ValueError(
                    "feature distillation needs open_set_unmasked_modalities"
                )
            self.feature_distill_teacher = load_frozen_teacher_encoder(
                feature_distill_checkpoint, self.device
            )
            logger.info(
                f"Loaded feature-distillation teacher from {feature_distill_checkpoint}"
            )
            self.total_loss_name = f"{self.total_loss_name}+feature_distill"
        if self.model.location_token_distillation_head is not None:
            self.total_loss_name = f"{self.total_loss_name}+student"
        self.pixel_targets = pixel_targets
        if pixel_targets and not isinstance(
            self.model.target_encoder, FrozenTargetProjection
        ):
            raise ValueError("pixel_targets requires projection_only_target=True")
        self.subpatch_offset_loss_weight = subpatch_offset_loss_weight
        if subpatch_offset_loss_weight > 0:
            self.total_loss_name = f"{self.total_loss_name}+subpatch_offset"

        self.ema_target_start, self.ema_target_end = ema_target_decay
        self.ema_target_loss_weight = ema_target_loss_weight
        self.ema_target_modalities = ema_target_modalities
        if self.model.ema_target_encoder is not None:
            if not ema_target_modalities:
                raise ValueError(
                    "a model with an ema_target_encoder needs ema_target_modalities"
                )
            if pixel_targets:
                raise ValueError(
                    "the EMA target is on the patch grid; pixel_targets is unsupported"
                )
            self.total_loss_name = f"{self.total_loss_name}+ema_target"

        # The teacher is a plain attribute, not a submodule of the model: it is never
        # trained, wrapped, cast-once or checkpointed (it is reloaded on resume).
        self.distill_teacher: torch.nn.Module | None = None
        self.distill_teacher_patch_size = distill_teacher_patch_size
        self.distill_window_px = distill_window_px
        self.distill_teacher_cost_budget = distill_teacher_cost_budget
        self.distill_loss_weight = distill_loss_weight
        self.distill_max_teacher_timesteps = distill_max_teacher_timesteps
        self.distill_modalities = distill_modalities
        if distill_teacher_checkpoint is not None:
            if not distill_modalities:
                raise ValueError("distillation needs distill_modalities")
            if distill_window_px % distill_teacher_patch_size:
                raise ValueError(
                    "distill_window_px must be a multiple of distill_teacher_patch_size"
                )
            if getattr(self.model.encoder, "attention_pooler", None) is None:
                raise ValueError("distillation needs a student AttentionPooler")
            self.distill_teacher = load_frozen_teacher_encoder(
                distill_teacher_checkpoint, self.device
            )
            logger.info(
                f"Loaded distillation teacher from {distill_teacher_checkpoint}"
            )
            self.total_loss_name = f"{self.total_loss_name}+fine_patch_distill"

        if (
            max_forward_location_queries is not None
            and max_forward_location_queries < 1
        ):
            raise ValueError("max_forward_location_queries must be positive")
        if max_forward_spatial_tokens is not None and max_forward_spatial_tokens < 1:
            raise ValueError("max_forward_spatial_tokens must be positive")
        self.max_forward_location_queries = max_forward_location_queries
        self.max_forward_spatial_tokens = max_forward_spatial_tokens

        self.weight_caster: LinearWeightCaster | None = None
        if cast_linear_weights_once:
            if self.autocast_precision is None:
                raise ValueError("cast_linear_weights_once requires autocast_precision")
            if self.is_fsdp:
                raise ValueError(
                    "cast_linear_weights_once is for replicated params; FSDP casts "
                    "params itself (param_dtype)"
                )
            self.weight_caster = LinearWeightCaster(
                self.model, dtype=self.autocast_precision
            )

    def loss_fn(self, pred: Any, targets: Any) -> torch.Tensor:
        """Compute the loss between the predicted and target tensors."""
        return self.base_loss.compute(pred, targets)

    def train_batch(
        self,
        batch: tuple[Any, ...],
        dry_run: bool = False,
    ) -> None:
        """Train a batch.

        NOTE: Gradient accumulation/microbatching is not invariant for all losses across the same global batch size.

        - All Disc loss with same global batch size but different micro-batch sizes result in different gradients,
        though this matches the implementation in gallileo.
        - If the min hw is too low when subsampling, we may get micro-batches with uneven
        numbers of tokens making the loss for token averaged losses
        like l1 and l2 weight microbatches with less tokens relatively more.

        NOTE: For non contrastive losses, the loss is invariant to the global batch size across GPUS as well

        Args:
            batch: A ``(patch_size, MaskedOlmoEarthSample, location_query_patch_size)`` tuple
                from the dataloader (``location_query_patch_size`` None = one location query
                per token; a 2-tuple is read the same way).
            dry_run: If True, skip metric recording and just run forward/backward.
        """
        if not dry_run:
            self.update_target_encoder()
            self.update_ema_target_encoder()
        if self.weight_caster is not None:
            self.weight_caster.begin_step()
        # Set the model to train mode
        self.model.train()
        total_batch_loss = torch.zeros([], device=self.device)
        total_batch_reg = torch.zeros([], device=self.device)
        accumulated_extra_metrics: dict[str, Any] = {}
        extra_metric_counts: dict[str, int] = {}
        patch_size = batch[0]
        batch_data = batch[1]
        location_query_patch_size = batch[2] if len(batch) > 2 else None

        # Split batch into microbatches
        masked_microbatches = split_masked_batch(batch_data, self.rank_microbatch_size)
        num_microbatches = len(masked_microbatches)

        for microbatch_idx in range(num_microbatches):
            with self._train_microbatch_context(microbatch_idx, num_microbatches):
                microbatch_masked = masked_microbatches[microbatch_idx]
                logger.info(
                    f"Training microbatch {microbatch_idx} of {num_microbatches} "
                    f"with batch size {microbatch_masked.batch_size} on rank {get_local_rank()}"
                )
                masked_batch = microbatch_masked.to_device(self.device)

                if self.unmasked_view_active():
                    # Its own forward + backward first: the unmasked graph is freed
                    # before the masked forward builds its own (peak = max, not sum).
                    unmasked_loss, unmasked_metrics = self.unmasked_open_set_forward(
                        masked_batch, patch_size, location_query_patch_size
                    )
                    unmasked_loss = unmasked_loss / num_microbatches
                    total_batch_loss += get_local_tensor(unmasked_loss.detach())
                    unmasked_loss.backward()
                    if self.weight_caster is not None:
                        self.weight_caster.collect_grads()
                    self.accumulate_extra_metrics(
                        accumulated_extra_metrics, extra_metric_counts, unmasked_metrics
                    )
                    del unmasked_loss

                # Run Encoder and decoder on the augmented input
                loss, latent, decoded, target_output, extra_metrics = (
                    self.model_forward(
                        masked_batch,
                        patch_size,
                        self.token_exit_cfg,
                        location_query_patch_size=location_query_patch_size,
                    )
                )
                if extra_metrics is not None:
                    self.accumulate_extra_metrics(
                        accumulated_extra_metrics, extra_metric_counts, extra_metrics
                    )
                reg_term = self.compute_regularization(latent)
                if reg_term is not None:
                    loss = loss + reg_term
                    total_batch_reg += (
                        get_local_tensor(reg_term.detach()) / num_microbatches
                    )
                # Scale loss by number of microbatches
                loss = loss / num_microbatches

                loss_val = get_local_tensor(loss.detach())
                total_batch_loss += loss_val

                # Skip bad batches
                if torch.isnan(loss).any() or torch.isinf(loss).any():
                    logger.warning(
                        f"NaN or Inf detected in loss at microbatch {microbatch_idx}, stopping training for this batch."
                    )
                    print(f"rank {get_local_rank()} has nan or inf")

                loss.backward()
                if self.weight_caster is not None:
                    self.weight_caster.collect_grads()

        if self.weight_caster is not None:
            self.weight_caster.end_step()

        if dry_run:
            return

        self.trainer.record_metric(
            f"train/{self.total_loss_name}",
            total_batch_loss,
            ReduceType.mean,
        )
        finalize_open_set_metrics(accumulated_extra_metrics, extra_metric_counts)
        self.log_accumulated_extra_metrics(
            accumulated_extra_metrics, extra_metric_counts
        )
        self.log_regularization(total_batch_reg)

        del batch, batch_data  # In case this helps with memory utilization.
        del masked_batch
        del latent, decoded, target_output

    def update_ema_target_encoder(self) -> None:
        """EMA-update the model's ``ema_target_encoder`` (if any) from the encoder."""
        ema_encoder = self.model.ema_target_encoder
        if ema_encoder is None:
            return
        decay = (
            self.ema_target_start
            + self.trainer.global_step
            * (self.ema_target_end - self.ema_target_start)
            / self.trainer.max_steps
        )
        with torch.no_grad():
            self.trainer.record_metric("train/ema_target_decay", decay, ReduceType.mean)
            for p, tp in zip(
                self.model.encoder.parameters(), ema_encoder.parameters(), strict=True
            ):
                p_local, tp_local = get_local_tensor(p.data), get_local_tensor(tp.data)
                tp_local.mul_(decay).add_(p_local, alpha=1 - decay)

    def ema_target_forward(
        self, batch: MaskedOlmoEarthSample, patch_size: int
    ) -> TokensAndMasks:
        """Full-depth EMA-encoder tokens of the unmasked sample (no grad).

        Only ``ema_target_modalities`` enter the EMA encoder (the rest, e.g. the
        decode-only maps, are dropped from the sample), and only they are returned.
        """
        ema_encoder = self.model.ema_target_encoder
        assert ema_encoder is not None and self.ema_target_modalities is not None
        keep = [m for m in batch.modalities if m in self.ema_target_modalities]
        drop: dict[str, None] = {}
        for m in batch.modalities:
            if m not in keep:
                drop[m] = None
                drop[batch.get_masked_modality_name(m)] = None
        ema_input = batch.unmask()._replace(**drop)
        depth = len(ema_encoder.blocks)
        with torch.no_grad():
            # Only the patch tokens are the target: the AttentionPooler (and its
            # student) would be wasted work here.
            output_dict = ema_encoder.forward(
                ema_input,
                patch_size=patch_size,
                token_exit_cfg={m: depth for m in keep},
                skip_attention_pooler=True,
            )
        target, _, _ = unpack_encoder_output(output_dict)
        return target

    @staticmethod
    def _select_modalities_fp32(
        x: TokensAndMasks, modalities: list[str]
    ) -> TokensAndMasks:
        """``x`` restricted to ``modalities``, tokens in float32 (masks as they are)."""
        fields: dict[str, torch.Tensor] = {}
        for m in modalities:
            fields[m] = getattr(x, m).float()
            mask_name = MaskedOlmoEarthSample.get_masked_modality_name(m)
            fields[mask_name] = getattr(x, mask_name)
        return TokensAndMasks(**fields)

    def _draw_distill_window(
        self, batch: MaskedOlmoEarthSample
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """``(rows0, cols0, W)`` for the first ``n`` samples of ``batch`` (or None)."""
        assert self.distill_modalities is not None
        modalities = [m for m in batch.modalities if m in self.distill_modalities]
        if not modalities:
            return None
        side = sample_side(batch, modalities)
        tps = self.distill_teacher_patch_size
        window = min(self.distill_window_px, side) // tps * tps
        if window < tps:
            return None
        tokens = teacher_tokens_per_sample(batch, modalities, window, tps)
        if self.distill_max_teacher_timesteps is not None:
            timesteps = batch.timestamps.shape[1]
            tokens = tokens * min(timesteps, self.distill_max_teacher_timesteps)
            tokens //= max(timesteps, 1)
        n = num_distill_samples(
            batch.batch_size, tokens, self.distill_teacher_cost_budget
        )
        if n == 0:
            return None
        rows0 = torch.randint(0, side - window + 1, (n,), device=self.device)
        cols0 = torch.randint(0, side - window + 1, (n,), device=self.device)
        return rows0, cols0, window

    def distill_teacher_forward(
        self,
        batch: MaskedOlmoEarthSample,
        pixel_window: tuple[torch.Tensor, torch.Tensor, int],
    ) -> torch.Tensor:
        """The frozen teacher's per-pixel location tokens ``[n, W, W, D]`` (no grad).

        The teacher sees the unmasked window crop of the first ``n`` samples,
        restricted to ``distill_modalities`` (and, with
        ``distill_max_teacher_timesteps``, to the first timesteps).
        """
        teacher = self.distill_teacher
        assert teacher is not None and self.distill_modalities is not None
        rows0, cols0, window = pixel_window
        crop = crop_pixel_window(
            batch.unmask(), self.distill_modalities, rows0, cols0, window
        )
        max_t = self.distill_max_teacher_timesteps
        if max_t is not None and crop.timestamps.shape[1] > max_t:
            updates: dict[str, torch.Tensor] = {
                "timestamps": crop.timestamps[:, :max_t]
            }
            for m in crop.modalities:
                if not Modality.get(m).is_multitemporal:
                    continue
                for field in (m, crop.get_masked_modality_name(m)):
                    value = getattr(crop, field)
                    updates[field] = value[..., :max_t, :]
            crop = crop._replace(**updates)
        with torch.no_grad():
            output_dict = teacher(
                crop,
                patch_size=self.distill_teacher_patch_size,
                location_query_patch_size=1,
            )
        return output_dict["location_tokens"]

    def num_forward_chunks(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        location_query_patch_size: int | None,
    ) -> int:
        """Batch chunks for this microbatch's model forward (1 = one ordinary forward)."""
        if (
            self.max_forward_location_queries is None
            and self.max_forward_spatial_tokens is None
        ):
            return 1
        h_p, w_p = spatial_token_grid(batch, patch_size)
        chunks = 1
        if self.max_forward_location_queries is not None:
            per_token = patch_size // (location_query_patch_size or patch_size)
            total = batch.batch_size * h_p * per_token * w_p * per_token
            chunks = -(-total // self.max_forward_location_queries)
        if self.max_forward_spatial_tokens is not None:
            spatial = batch.batch_size * h_p * w_p
            chunks = max(chunks, -(-spatial // self.max_forward_spatial_tokens))
        return max(1, min(chunks, batch.batch_size))

    def _run_model(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        query_pixel_shift: torch.Tensor | None,
        location_query_patch_size: int | None,
        pixel_offsets: torch.Tensor | None,
        pixel_window: tuple[torch.Tensor, torch.Tensor, int] | None,
    ) -> tuple[Any, ...]:
        """``self.model(...)``, in batch chunks when the microbatch is too large.

        Chunked, the outputs are still the whole microbatch's (concatenated), so the
        losses computed from them are exactly the unchunked ones; see
        ``olmoearth_pretrain.train.chunked_forward``.
        """
        num_chunks = self.num_forward_chunks(
            batch, patch_size, location_query_patch_size
        )
        if num_chunks == 1:
            return self.model(
                batch,
                patch_size,
                query_pixel_shift=query_pixel_shift,
                location_query_patch_size=location_query_patch_size,
                pixel_offsets=pixel_offsets,
                pixel_window=pixel_window,
            )
        if pixel_window is not None:
            raise NotImplementedError(
                "chunked model forward with the fine-patch teacher window"
            )
        chunk_size = -(-batch.batch_size // num_chunks)
        chunks = split_masked_batch(batch, chunk_size)

        def _slice(t: torch.Tensor | None, i: int) -> torch.Tensor | None:
            return None if t is None else t[i * chunk_size : (i + 1) * chunk_size]

        def run_chunk(i: int) -> tuple[Any, ...]:
            return self.model(
                chunks[i],
                patch_size,
                query_pixel_shift=_slice(query_pixel_shift, i),
                location_query_patch_size=location_query_patch_size,
                pixel_offsets=_slice(pixel_offsets, i),
            )

        logger.info(
            f"Chunked model forward: {len(chunks)} chunks of <= {chunk_size} samples"
        )
        return chunked_forward(
            run_chunk,
            len(chunks),
            self.device,
            after_chunk_backward=(
                self.weight_caster.collect_grads if self.weight_caster else None
            ),
        )

    def open_set_unmasked_active(self) -> bool:
        """Whether this step runs the unmasked open-set view."""
        if self.open_set_unmasked_weight <= 0:
            return False
        trainer = getattr(self, "_trainer", None)
        step = trainer.global_step if trainer is not None else 0
        return step >= self.open_set_unmasked_start_step

    def unmasked_view_active(self) -> bool:
        """Whether this step runs the unmasked view (open-set head and/or distill)."""
        return (
            self.open_set_unmasked_active() or self.feature_distill_teacher is not None
        )

    def feature_distill_teacher_forward(
        self,
        chunks: list[MaskedOlmoEarthSample],
        patch_size: int,
        location_query_patch_size: int | None,
    ) -> torch.Tensor:
        """The frozen teacher's location tokens of the unmasked view (no grad).

        Run chunk by chunk (the student's chunks), concatenated along the batch.
        """
        teacher = self.feature_distill_teacher
        assert teacher is not None
        outs = []
        with torch.no_grad():
            for x in chunks:
                out = teacher(
                    x,
                    patch_size=patch_size,
                    location_query_patch_size=location_query_patch_size,
                )
                outs.append(out["location_tokens"])
        return torch.cat(outs, dim=0)

    @staticmethod
    def feature_distill_loss(
        student: torch.Tensor, teacher: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean over tokens of ``1 - cos`` (fp32) and the mean cosine (detached)."""
        if student.shape != teacher.shape:
            raise ValueError(
                f"student tokens {tuple(student.shape)} != teacher "
                f"{tuple(teacher.shape)}"
            )
        cos = torch.nn.functional.cosine_similarity(
            student.float(), teacher.float(), dim=-1
        )
        return (1.0 - cos).mean(), cos.mean().detach()

    def open_set_losses(
        self,
        tokens: torch.Tensor,
        student_tokens: torch.Tensor | None,
        batch: MaskedOlmoEarthSample,
        weight: float,
        prefix: str,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """``weight`` x (open-set head [+ student head]) on one view's location tokens.

        Args:
            tokens: ``[B, n_h, n_w, D]`` location tokens of the view.
            student_tokens: ``[B, n_h, n_w, S]`` (detached-input) student output, or
                None.
            batch: The view's sample (label layers; masks for the change rule).
            weight: The view's loss weight.
            prefix: Metric prefix of the view (``open_set``, ``open_set_unmasked``).
        """
        loss, metrics = self.model.open_set_head(tokens, batch, prefix=prefix)
        metrics[f"{prefix}/loss"] = loss.detach()
        loss = weight * loss
        student_head = getattr(self.model, "open_set_student_head", None)
        if student_head is not None:
            if self.open_set_student_coupled:
                pooler = self.model.encoder.attention_pooler
                student_tokens = pooler.student(tokens)
            if student_tokens is None:
                raise ValueError("the student open-set head needs a pooler student")
            dim = self.model.open_set_student_dim
            student_loss, student_metrics = student_head(
                student_tokens[..., :dim], batch, prefix=f"{prefix}_student"
            )
            metrics.update(student_metrics)
            metrics[f"{prefix}_student/loss"] = student_loss.detach()
            loss = loss + weight * self.open_set_student_weight * student_loss
        return loss, metrics

    def num_unmasked_forward_chunks(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        location_query_patch_size: int | None,
    ) -> int:
        """Batch chunks of the unmasked view's encoder forward."""
        h_p, w_p = spatial_token_grid(batch, patch_size)
        chunks = 1
        if self.max_forward_unmasked_location_queries is not None:
            per_token = patch_size // (location_query_patch_size or patch_size)
            total = batch.batch_size * h_p * per_token * w_p * per_token
            chunks = -(-total // self.max_forward_unmasked_location_queries)
        if self.max_forward_unmasked_spatial_tokens is not None:
            spatial = batch.batch_size * h_p * w_p
            chunks = max(
                chunks, -(-spatial // self.max_forward_unmasked_spatial_tokens)
            )
        if self.max_forward_unmasked_tokens is not None:
            tokens = unmasked_encoder_tokens(batch, patch_size)
            chunks = max(chunks, -(-tokens // self.max_forward_unmasked_tokens))
        return max(1, min(chunks, batch.batch_size))

    def unmasked_open_set_forward(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        location_query_patch_size: int | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Weighted unmasked-view loss(es) on an online encoder forward of the unmasked imagery.

        The encoder sees every non-missing token of ``open_set_unmasked_modalities``
        (no masking, same crop / patch size / location-query patch size as the masked
        view); its location tokens (and student) feed the open-set head(s) when the
        unmasked open-set view is active, and the feature-distillation loss when a
        teacher is set. The SSL losses never see this view. Large microbatches run in
        chunks (activation recompute, as the masked view).
        """
        assert self.open_set_unmasked_modalities is not None
        open_set_on = self.open_set_unmasked_active()
        distill_on = self.feature_distill_teacher is not None
        unmasked = batch.unmask()
        encoder_input = restrict_modalities(unmasked, self.open_set_unmasked_modalities)
        encoder = self.model.encoder

        def run(x: MaskedOlmoEarthSample) -> tuple[torch.Tensor, torch.Tensor | None]:
            out = encoder(
                x,
                patch_size=patch_size,
                location_query_patch_size=location_query_patch_size,
            )
            return out["location_tokens"], out.get("student_location_tokens")

        with self._model_forward_context():
            num_chunks = self.num_unmasked_forward_chunks(
                encoder_input, patch_size, location_query_patch_size
            )
            chunks = [encoder_input]
            if num_chunks > 1:
                chunk_size = -(-batch.batch_size // num_chunks)
                chunks = split_masked_batch(encoder_input, chunk_size)
            # The teacher runs first, so its activations are freed before the
            # student's graph is built.
            teacher_tokens = None
            if distill_on:
                teacher_tokens = self.feature_distill_teacher_forward(
                    chunks, patch_size, location_query_patch_size
                )
            if num_chunks == 1:
                tokens, student_tokens = run(encoder_input)
            else:
                logger.info(
                    f"Chunked unmasked forward: {len(chunks)} chunks of <= {chunk_size}"
                )
                tokens, student_tokens = chunked_forward(
                    lambda i: run(chunks[i]),
                    len(chunks),
                    torch.device(self.device),
                    after_chunk_backward=(
                        self.weight_caster.collect_grads if self.weight_caster else None
                    ),
                )
            metrics: dict[str, Any] = {}
            loss = torch.zeros((), device=tokens.device)
            if open_set_on:
                # Labels (and the change-sample rule) come from the unmasked sample.
                loss, metrics = self.open_set_losses(
                    tokens,
                    student_tokens,
                    unmasked,
                    self.open_set_unmasked_weight,
                    "open_set_unmasked",
                )
            if teacher_tokens is not None:
                with torch.autocast(torch.device(self.device).type, enabled=False):
                    fd_loss, fd_cos = self.feature_distill_loss(tokens, teacher_tokens)
                    loss = loss + self.feature_distill_weight * fd_loss
                metrics["feature_distill/loss"] = fd_loss.detach()
                metrics["feature_distill/cos"] = fd_cos
        if open_set_on:
            metrics["open_set_unmasked/chunks"] = torch.tensor(
                float(num_chunks), device=self.device
            )
            metrics["open_set_unmasked/tokens"] = torch.tensor(
                float(unmasked_encoder_tokens(encoder_input, patch_size)),
                device=self.device,
            )
        if distill_on:
            metrics["feature_distill/chunks"] = torch.tensor(
                float(num_chunks), device=self.device
            )
        return loss, metrics

    def model_forward(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        token_exit_cfg: dict[str, int],
        location_query_patch_size: int | None = None,
    ) -> tuple[
        torch.Tensor,
        TokensAndMasks,
        TokensAndMasks,
        TokensAndMasks,
        dict[str, Any] | None,
    ]:
        """Run a forward pass.

        ``location_query_patch_size``: pixels per location query along each side, drawn by
        the dataloader (None = one location query per token).
        """
        # Pixel targets: one uniformly drawn pixel per token cell. At ps=1 the cell IS
        # the pixel, so the standard path is already pixel-resolution.
        pixel_offsets = None
        query_pixel_shift = None
        if self.pixel_targets and patch_size > 1:
            pixel_offsets = sample_pixel_offsets(
                batch.batch_size,
                spatial_token_grid(batch, patch_size),
                patch_size,
                device=self.device,
            )
            query_pixel_shift = offsets_to_query_shift(pixel_offsets, patch_size)
        pixel_window = None
        if self.distill_teacher is not None:
            pixel_window = self._draw_distill_window(batch)
        with self._model_forward_context():
            # The teacher runs first, so its activations are freed before the
            # student's graph is built (peak memory = max, not sum).
            teacher_window_tokens = None
            if pixel_window is not None:
                teacher_window_tokens = self.distill_teacher_forward(
                    batch, pixel_window
                )
            (
                latent,
                decoded,
                _,
                reconstructed,
                extra_metrics,
                supervision_preds,
                student_outputs,
            ) = self._run_model(
                batch,
                patch_size,
                query_pixel_shift=query_pixel_shift,
                location_query_patch_size=location_query_patch_size,
                pixel_offsets=pixel_offsets,
                pixel_window=pixel_window,
            )
            aux_decoded = (
                extra_metrics.pop(AUX_DECODED_KEY, None) if extra_metrics else None
            )
            open_set_out = None
            if self.model.open_set_head is not None and self.open_set_masked_weight > 0:
                # Under autocast like the model forward, on the whole microbatch's
                # location tokens (its loss averages over the microbatch's samples).
                student_grid = None
                if (
                    student_outputs is not None
                    and student_outputs.get("student_location_tokens") is not None
                ):
                    student_grid = token_grid(
                        student_outputs["student_location_tokens"],
                        batch,
                        patch_size,
                        location_query_patch_size,
                    )
                open_set_out = self.open_set_losses(
                    location_token_grid(
                        student_outputs, batch, patch_size, location_query_patch_size
                    ),
                    student_grid,
                    batch,
                    self.open_set_masked_weight,
                    "open_set",
                )
            ema_target = None
            if self.model.ema_target_encoder is not None:
                ema_target = self.ema_target_forward(batch, patch_size)

            with torch.no_grad():
                logger.info("Target Encoder forward pass...")
                target_input = batch.unmask()
                target_patch_size = patch_size
                if pixel_offsets is not None:
                    # Keep only the drawn pixel of each cell and project it alone: one
                    # target per cell, on the same grid as the patch-size targets.
                    target_input = gather_pixels(
                        target_input, pixel_offsets, patch_size
                    )
                    target_patch_size = 1
                output_dict = self.model.target_encoder.forward(
                    target_input,
                    patch_size=target_patch_size,
                    token_exit_cfg=token_exit_cfg,
                )
                target_output, _, _ = unpack_encoder_output(output_dict)
            # Compute losses outside autocast: the loss internals cast to fp32
            # explicitly, but under autocast ops like bmm get re-cast to bf16,
            # silently changing the loss values (e.g. the same_target_threshold
            # similarity masking). This keeps the loss identical across
            # FSDP-param-cast and autocast (ddp) precision modes.
            with torch.autocast(torch.device(self.device).type, enabled=False):
                loss = self.loss_fn(decoded, target_output)
                if extra_metrics is None:
                    extra_metrics = {}
                # The SSL term alone (the train/ total also holds the heads).
                extra_metrics["ssl_loss"] = loss.detach()
                if ema_target is not None:
                    if aux_decoded is None:
                        raise ValueError(
                            "the EMA target needs the decoder aux output head"
                        )
                    # In float32: the EMA target ends in the encoder's LayerNorm (fp32
                    # under autocast) while the aux predictions are bf16.
                    ema_modalities = list(ema_target.modalities)
                    ema_loss = self.loss_fn(
                        self._select_modalities_fp32(aux_decoded, ema_modalities),
                        self._select_modalities_fp32(ema_target, ema_modalities),
                    )
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["projection_target_loss"] = loss.detach()
                    extra_metrics["ema_target_loss"] = ema_loss.detach()
                    loss = loss + self.ema_target_loss_weight * ema_loss
                if self.mae_loss is not None:
                    mae_target = batch
                    if (
                        pixel_offsets is not None
                        and self.model.pixel_recon_head is not None
                    ):
                        # The pixel head reconstructs each cell's drawn pixel.
                        mae_target = gather_pixels(batch, pixel_offsets, patch_size)
                    mae_loss = self.mae_loss.compute(reconstructed, mae_target)
                    loss += mae_loss
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["mae_loss"] = mae_loss.detach()

                if (
                    supervision_preds is not None
                    and self.model.supervision_head is not None
                ):
                    sup_loss, per_modality_losses = compute_supervision_loss(
                        supervision_preds,
                        batch,
                        self.model.supervision_head,
                    )
                    loss = loss + sup_loss
                    for mod_name, mod_loss in per_modality_losses.items():
                        if extra_metrics is None:
                            extra_metrics = {}
                        extra_metrics[f"supervision/{mod_name}"] = mod_loss

                if open_set_out is not None:
                    # Already weighted, computed in fp32 inside the head.
                    open_set_loss, open_set_metrics = open_set_out
                    loss = loss + open_set_loss
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics.update(open_set_metrics)

                if (
                    self.model.location_token_distillation_head is not None
                    and student_outputs is not None
                    and student_outputs["student_location_tokens"] is not None
                ):
                    # Detached-student loss: the head detaches the teacher location tokens and
                    # the student's inputs were detached inside the encoder, so none of
                    # this reaches the encoder or the AttentionPooler.
                    distill_loss, distill_metrics = (
                        self.model.location_token_distillation_head(
                            student_outputs["location_tokens"],
                            student_outputs["student_location_tokens"],
                        )
                    )
                    loss = loss + distill_loss
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics.update(distill_metrics)

                if (
                    self.subpatch_offset_loss_weight > 0
                    and student_outputs is not None
                    and location_query_patch_size is not None
                    and location_query_patch_size < patch_size
                ):
                    offset_loss = subpatch_offset_loss(
                        student_outputs["location_tokens"],
                        spatial_token_grid(batch, patch_size),
                        patch_size // location_query_patch_size,
                    )
                    loss = loss + self.subpatch_offset_loss_weight * offset_loss
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["subpatch_offset_loss"] = offset_loss.detach()

                if teacher_window_tokens is not None:
                    assert student_outputs is not None
                    fp_loss, fp_cosine = fine_patch_distill_loss(
                        student_outputs["window_location_tokens"],
                        teacher_window_tokens,
                    )
                    loss = loss + self.distill_loss_weight * fp_loss
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["fine_patch_distill_loss"] = fp_loss.detach()
                    extra_metrics["fine_patch_distill_cosine"] = fp_cosine
                    extra_metrics["fine_patch_distill_samples"] = torch.tensor(
                        float(teacher_window_tokens.shape[0]), device=self.device
                    )

            return loss, latent, decoded, target_output, extra_metrics
