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
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.latent_mim import (
    AUX_DECODED_KEY,
    FrozenTargetProjection,
    LatentMIM,
)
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
from olmoearth_pretrain.train.cross_scale_target import (
    aux_to_fine_grid,
    num_cross_scale_samples,
)
from olmoearth_pretrain.train.cross_scale_target import (
    first_samples as cross_scale_first_samples,
)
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
from olmoearth_pretrain.train.token_feature_distill import (
    first_samples,
    pool_to_coarse_grid,
    token_feature_distill_loss,
)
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
        ema_target_patch_size: If set, the EMA encoder tokenises the sample at this
            patch size instead of the microbatch's (a cross-scale target, see
            ``olmoearth_pretrain.train.cross_scale_target``). The EMA-target loss
            then applies to microbatches whose patch size is ``r`` times it, with
            ``r * r`` = the decoder's ``aux_output_factor``; other microbatches (e.g.
            the ones drawn at this patch size itself) skip it.
        ema_target_cost_budget: Cross-scale EMA-teacher cost per microbatch in
            linear-equivalent tokens (as ``distill_teacher_cost_budget``): the
            teacher and the EMA-target loss cover the first ``n`` samples only.
            None = every sample.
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
        feature_distill_teacher_checkpoint: If set, distill the patch tokens of a
            frozen teacher encoder (loaded from this ``stepN`` checkpoint directory,
            run on the unmasked sample at the batch's patch size) into the student's
            encoder output tokens through the model's ``feature_distill_projector``
            (see ``olmoearth_pretrain.train.token_feature_distill``).
        feature_distill_cost_budget: Teacher cost per microbatch in linear-equivalent
            tokens (as ``distill_teacher_cost_budget``); None = every sample.
        feature_distill_loss_weight: Weight on the token-feature distillation loss.
        feature_distill_modalities: Modalities the teacher sees and whose tokens are
            distilled (encoder inputs only).
        feature_distill_teacher_patch_size: If set, the teacher runs at this patch
            size instead of the batch's; the batch's patch size must be a multiple of
            it, and the teacher's ``r x r`` tokens per student cell are average-pooled
            onto the student's grid (``token_feature_distill.pool_to_coarse_grid``).
        max_forward_location_queries: If set, a microbatch with more location queries
            than this (samples x queries per sample) runs the model forward in
            ``ceil(total / max_forward_location_queries)`` batch chunks
            (``olmoearth_pretrain.train.chunked_forward``): the losses still see the
            whole microbatch, so the loss and gradients are unchanged; only the peak
            activation memory drops, for one extra forward pass on those steps.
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
    ema_target_patch_size: int | None = None
    ema_target_cost_budget: float | None = None
    distill_teacher_checkpoint: str | None = None
    distill_teacher_patch_size: int = 2
    distill_window_px: int = 32
    distill_teacher_cost_budget: float = 150_000.0
    distill_loss_weight: float = 1.0
    distill_max_teacher_timesteps: int | None = None
    distill_modalities: list[str] | None = None
    feature_distill_teacher_checkpoint: str | None = None
    feature_distill_cost_budget: float | None = None
    feature_distill_loss_weight: float = 1.0
    feature_distill_modalities: list[str] | None = None
    feature_distill_teacher_patch_size: int | None = None
    max_forward_location_queries: int | None = None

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
        ema_target_patch_size: int | None = None,
        ema_target_cost_budget: float | None = None,
        distill_teacher_checkpoint: str | None = None,
        distill_teacher_patch_size: int = 2,
        distill_window_px: int = 32,
        distill_teacher_cost_budget: float = 150_000.0,
        distill_loss_weight: float = 1.0,
        distill_max_teacher_timesteps: int | None = None,
        distill_modalities: list[str] | None = None,
        feature_distill_teacher_checkpoint: str | None = None,
        feature_distill_cost_budget: float | None = None,
        feature_distill_loss_weight: float = 1.0,
        feature_distill_modalities: list[str] | None = None,
        feature_distill_teacher_patch_size: int | None = None,
        max_forward_location_queries: int | None = None,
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
            ema_target_patch_size: Patch size of the EMA encoder's pass (None = the
                microbatch's; see :class:`LatentMIMTrainModuleConfig`).
            ema_target_cost_budget: Cross-scale EMA-teacher cost per microbatch.
            distill_teacher_checkpoint: Frozen fine-patch teacher to distill (see
                :class:`LatentMIMTrainModuleConfig`); None = off.
            distill_teacher_patch_size: The teacher's patch size.
            distill_window_px: Pixel window side per distilled sample.
            distill_teacher_cost_budget: Teacher cost per microbatch.
            distill_loss_weight: Weight on the distillation loss.
            distill_max_teacher_timesteps: Cap on the teacher's timesteps.
            distill_modalities: Modalities the teacher sees.
            feature_distill_teacher_checkpoint: Frozen teacher whose patch tokens are
                distilled into the encoder output tokens (see
                ``LatentMIMTrainModuleConfig``).
            feature_distill_cost_budget: Teacher cost per microbatch (None = all).
            feature_distill_loss_weight: Weight on the token-feature distillation.
            feature_distill_modalities: Modalities the teacher sees.
            feature_distill_teacher_patch_size: The teacher's patch size (None = the
                microbatch's); finer teacher tokens are pooled to the student's grid.
            max_forward_location_queries: Location queries above which a microbatch's
                model forward runs in batch chunks (same loss, less memory).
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
        self.ema_target_patch_size = ema_target_patch_size
        self.ema_target_cost_budget = ema_target_cost_budget
        aux_factor = getattr(self.model.decoder, "aux_output_factor", 1)
        if aux_factor > 1 and ema_target_patch_size is None:
            raise ValueError(
                "a decoder aux_output_factor > 1 needs ema_target_patch_size"
            )
        if ema_target_patch_size is not None and aux_factor not in (4, 9, 16):
            raise ValueError(
                "ema_target_patch_size needs a decoder aux_output_factor of r * r "
                f"(r > 1), got {aux_factor}"
            )
        self.ema_target_ratio = round(aux_factor**0.5)
        if self.model.ema_target_encoder is not None:
            if not ema_target_modalities:
                raise ValueError(
                    "a model with an ema_target_encoder needs ema_target_modalities"
                )
            # With pixel_targets the frozen-projection target is one drawn pixel per
            # token cell, while the EMA target stays the cell's full-depth token: both
            # sit on the same token grid, so the aux head is scored per cell.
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

        # Token-feature teacher: like the fine-patch teacher, a plain attribute.
        self.feature_distill_teacher: torch.nn.Module | None = None
        self.feature_distill_cost_budget = feature_distill_cost_budget
        self.feature_distill_loss_weight = feature_distill_loss_weight
        self.feature_distill_modalities = feature_distill_modalities
        if feature_distill_teacher_patch_size is not None and (
            feature_distill_teacher_patch_size < 1
        ):
            raise ValueError("feature_distill_teacher_patch_size must be >= 1")
        self.feature_distill_teacher_patch_size = feature_distill_teacher_patch_size
        if feature_distill_teacher_checkpoint is not None:
            if not feature_distill_modalities:
                raise ValueError(
                    "feature distillation needs feature_distill_modalities"
                )
            projector = self.model.feature_distill_projector
            if projector is None:
                raise ValueError(
                    "feature distillation needs the model's feature_distill_projector "
                    "(LatentMIMConfig.feature_distill_dim)"
                )
            self.feature_distill_teacher = load_frozen_teacher_encoder(
                feature_distill_teacher_checkpoint, self.device
            )
            teacher_dim = (
                self.feature_distill_teacher.output_embedding_size
                or self.feature_distill_teacher.embedding_size
            )
            if projector.out_features != teacher_dim:
                raise ValueError(
                    f"feature_distill_projector maps to {projector.out_features}, "
                    f"the teacher's tokens are {teacher_dim} wide"
                )
            logger.info(
                "Loaded token-feature distillation teacher from "
                f"{feature_distill_teacher_checkpoint}"
            )
            self.total_loss_name = f"{self.total_loss_name}+feature_distill"

        if (
            max_forward_location_queries is not None
            and max_forward_location_queries < 1
        ):
            raise ValueError("max_forward_location_queries must be positive")
        self.max_forward_location_queries = max_forward_location_queries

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

    def ema_target_plan(
        self, batch: MaskedOlmoEarthSample, patch_size: int
    ) -> tuple[int, int, int] | None:
        """``(teacher patch size, ratio, samples)`` of this microbatch's EMA target.

        Without ``ema_target_patch_size``: the microbatch's patch size, ratio 1, every
        sample. With it: None (no EMA-target loss) unless the microbatch's patch size
        is ``ema_target_ratio`` times it, and then the first ``n`` samples within
        ``ema_target_cost_budget``.
        """
        if self.model.ema_target_encoder is None:
            return None
        if self.ema_target_patch_size is None:
            return patch_size, 1, batch.batch_size
        if patch_size != self.ema_target_ratio * self.ema_target_patch_size:
            return None
        assert self.ema_target_modalities is not None
        modalities = [m for m in batch.modalities if m in self.ema_target_modalities]
        if not modalities:
            return None
        n = num_cross_scale_samples(
            batch, modalities, self.ema_target_patch_size, self.ema_target_cost_budget
        )
        return self.ema_target_patch_size, self.ema_target_ratio, n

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
        # Exiting every token at full depth is the plain forward; sandwich encoders
        # support no token exits, so they take the plain path.
        token_exit_cfg = (
            None
            if getattr(ema_encoder, "sandwich", None) is not None
            else {m: depth for m in keep}
        )
        with torch.no_grad():
            # Only the patch tokens are the target: the AttentionPooler (and its
            # student) would be wasted work here.
            output_dict = ema_encoder.forward(
                ema_input,
                patch_size=patch_size,
                token_exit_cfg=token_exit_cfg,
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

    def feature_distill_teacher_forward(
        self, batch: MaskedOlmoEarthSample, patch_size: int
    ) -> TokensAndMasks | None:
        """The frozen teacher's patch tokens of the first ``n`` unmasked samples.

        The teacher sees only ``feature_distill_modalities``, at
        ``feature_distill_teacher_patch_size`` (default ``patch_size``, the student's
        token grid); finer teacher tokens are average-pooled onto the student's grid.
        ``n`` follows ``feature_distill_cost_budget`` (counted at the teacher's patch
        size). None if the batch has none of the modalities.
        """
        teacher = self.feature_distill_teacher
        assert teacher is not None and self.feature_distill_modalities is not None
        modalities = [
            m for m in batch.modalities if m in self.feature_distill_modalities
        ]
        if not modalities:
            return None
        teacher_patch_size = self.feature_distill_teacher_patch_size or patch_size
        if patch_size % teacher_patch_size:
            raise ValueError(
                f"student patch size {patch_size} is not a multiple of the "
                f"feature-distillation teacher's {teacher_patch_size}"
            )
        n = batch.batch_size
        if self.feature_distill_cost_budget is not None:
            side = sample_side(batch, modalities)
            tokens = teacher_tokens_per_sample(
                batch, modalities, side, teacher_patch_size
            )
            n = num_distill_samples(n, tokens, self.feature_distill_cost_budget)
        teacher_input = first_samples(batch.unmask(), modalities, n)
        with torch.no_grad():
            output_dict = teacher(
                teacher_input,
                patch_size=teacher_patch_size,
                skip_attention_pooler=True,
            )
            tokens_and_masks, _, _ = unpack_encoder_output(output_dict)
            ratio = patch_size // teacher_patch_size
            if ratio > 1:
                tokens_and_masks = pool_to_coarse_grid(tokens_and_masks, ratio)
        return tokens_and_masks

    def num_forward_chunks(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        location_query_patch_size: int | None,
    ) -> int:
        """Batch chunks for this microbatch's model forward (1 = one ordinary forward)."""
        if self.max_forward_location_queries is None:
            return 1
        h_p, w_p = spatial_token_grid(batch, patch_size)
        per_token = patch_size // (location_query_patch_size or patch_size)
        total = batch.batch_size * h_p * per_token * w_p * per_token
        chunks = -(-total // self.max_forward_location_queries)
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
        chunk_size = -(-batch.batch_size // num_chunks)
        chunks = split_masked_batch(batch, chunk_size)

        def _slice(t: torch.Tensor | None, i: int) -> torch.Tensor | None:
            return None if t is None else t[i * chunk_size : (i + 1) * chunk_size]

        def run_chunk(i: int) -> tuple[Any, ...]:
            # The fine-patch window covers the first n samples of the microbatch:
            # each chunk gets the window rows of its own samples (none for the chunks
            # past sample n).
            chunk_window = None
            if pixel_window is not None:
                rows0, cols0, window = pixel_window
                chunk_rows0 = _slice(rows0, i)
                assert chunk_rows0 is not None
                if chunk_rows0.shape[0] > 0:
                    chunk_cols0 = _slice(cols0, i)
                    assert chunk_cols0 is not None
                    chunk_window = (chunk_rows0, chunk_cols0, window)
            outputs = self.model(
                chunks[i],
                patch_size,
                query_pixel_shift=_slice(query_pixel_shift, i),
                location_query_patch_size=location_query_patch_size,
                pixel_offsets=_slice(pixel_offsets, i),
                pixel_window=chunk_window,
            )
            if pixel_window is not None and chunk_window is None:
                # Same output structure as the chunks with window samples.
                student_outputs = outputs[6]
                tokens = student_outputs["location_tokens"]
                student_outputs["window_location_tokens"] = tokens.new_zeros(
                    (0, pixel_window[2], pixel_window[2], tokens.shape[-1])
                )
            return outputs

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
        ema_plan = self.ema_target_plan(batch, patch_size)
        with self._model_forward_context():
            # The teacher runs first, so its activations are freed before the
            # student's graph is built (peak memory = max, not sum).
            ema_target = None
            if ema_plan is not None and ema_plan[1] > 1:
                # Cross-scale: the EMA encoder at the finer patch size, on the first
                # n samples (it has ratio^2 times the student's tokens).
                ema_target = self.ema_target_forward(
                    cross_scale_first_samples(batch, ema_plan[2]), ema_plan[0]
                )
            teacher_window_tokens = None
            if pixel_window is not None:
                teacher_window_tokens = self.distill_teacher_forward(
                    batch, pixel_window
                )
            teacher_features = None
            if self.feature_distill_teacher is not None:
                teacher_features = self.feature_distill_teacher_forward(
                    batch, patch_size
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
            if ema_plan is not None and ema_plan[1] == 1:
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
                if ema_target is not None:
                    if aux_decoded is None:
                        raise ValueError(
                            "the EMA target needs the decoder aux output head"
                        )
                    # In float32: the EMA target ends in the encoder's LayerNorm (fp32
                    # under autocast) while the aux predictions are bf16.
                    ema_modalities = list(ema_target.modalities)
                    assert ema_plan is not None
                    if ema_plan[1] > 1:
                        # The aux head's ratio^2 predictions per cell, on the
                        # teacher's grid (first n samples).
                        aux_selected = aux_to_fine_grid(
                            aux_decoded, ema_modalities, ema_plan[1], ema_plan[2]
                        )
                    else:
                        aux_selected = self._select_modalities_fp32(
                            aux_decoded, ema_modalities
                        )
                    ema_loss = self.loss_fn(
                        aux_selected,
                        self._select_modalities_fp32(ema_target, ema_modalities),
                    )
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["projection_target_loss"] = loss.detach()
                    extra_metrics["ema_target_loss"] = ema_loss.detach()
                    loss = loss + self.ema_target_loss_weight * ema_loss
                elif aux_decoded is not None:
                    # No EMA target on this microbatch (cross-scale target, patch
                    # size without a finer teacher): keep the aux head in the graph.
                    loss = loss + 0.0 * sum(
                        getattr(aux_decoded, m).sum() for m in aux_decoded.modalities
                    )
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

                if teacher_features is not None:
                    fd_loss, fd_cosine, fd_tokens = token_feature_distill_loss(
                        latent, teacher_features, self.model.feature_distill_projector
                    )
                    loss = loss + self.feature_distill_loss_weight * fd_loss
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["feature_distill_loss"] = fd_loss.detach()
                    if fd_tokens > 0:
                        extra_metrics["feature_distill_cosine"] = fd_cosine
                    extra_metrics["feature_distill_samples"] = torch.tensor(
                        float(
                            getattr(
                                teacher_features, teacher_features.modalities[0]
                            ).shape[0]
                        ),
                        device=self.device,
                    )

            return loss, latent, decoded, target_output, extra_metrics
