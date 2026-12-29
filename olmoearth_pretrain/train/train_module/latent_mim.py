"""Training and optimizer abstraction for OlmoEarth Pretrain."""

import os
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
from olmoearth_pretrain.evals.hang_watchdog import HangWatchdog
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.latent_mim import FrozenTargetProjection, LatentMIM
from olmoearth_pretrain.nn.pixel_targets import (
    gather_pixels,
    offsets_to_query_shift,
    sample_pixel_offsets,
    spatial_token_grid,
)
from olmoearth_pretrain.nn.supervision_head import compute_supervision_loss
from olmoearth_pretrain.nn.utils import unpack_encoder_output
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.train_module import (
    OlmoEarthTrainModule,
    OlmoEarthTrainModuleConfig,
)
from olmoearth_pretrain.train.utils import split_masked_batch

logger = getLogger(__name__)

# Per-rank stall diagnostics: when a rank makes no train_batch progress for this many
# seconds, dump its Python stacks and its dataloader workers' (SIGUSR1) to stderr.
# 0 disables. Ranks stuck before "start" vs after "end" tell a loader wait from a
# compute/collective wait.
_TRAIN_HANG_WATCHDOG_S = float(os.environ.get("OLMOEARTH_TRAIN_HANG_WATCHDOG_S", "300"))
_train_watchdog: HangWatchdog | None = None
_train_batches = 0


def _beat(label: str) -> None:
    global _train_watchdog
    if _TRAIN_HANG_WATCHDOG_S <= 0:
        return
    if _train_watchdog is None:
        _train_watchdog = HangWatchdog(
            f"train rank{get_local_rank()}", timeout_s=_TRAIN_HANG_WATCHDOG_S
        ).start()
    _train_watchdog.beat(f"{label} of local batch {_train_batches}")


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
        if self.model.pixel_reconstruction_head is not None:
            if not pixel_targets:
                # Without the draw a token's query sits at the patch center, not on
                # the pixel the head would be scored on.
                raise ValueError("the pixel reconstruction head requires pixel_targets")
            self.total_loss_name = f"{self.total_loss_name}+pixel_l1"
        # The frozen teacher lives here, not on the model: it is never sharded,
        # optimized or checkpointed.
        self.highres_teacher: torch.nn.Module | None = None
        if self.model.highres_distillation_head is not None:
            self.total_loss_name = f"{self.total_loss_name}+hr_distill"
            self.highres_teacher = self.model.highres_distillation_head.build_teacher()
            self.highres_teacher.to(self.device)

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
        global _train_batches
        _train_batches += 1
        _beat("start")
        if not dry_run:
            self.update_target_encoder()
        # Set the model to train mode
        self.model.train()
        total_batch_loss = torch.zeros([], device=self.device)
        total_batch_reg = torch.zeros([], device=self.device)
        # Count of microbatches with a non-finite loss, kept on device (a Python check
        # here synchronised every microbatch) and logged with the other metrics.
        total_nonfinite = torch.zeros([], device=self.device)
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

                total_nonfinite += (~torch.isfinite(loss.detach())).any().float()

                loss.backward()

        _beat("end")
        if dry_run:
            return

        self.trainer.record_metric(
            f"train/{self.total_loss_name}",
            total_batch_loss,
            ReduceType.mean,
        )
        self.trainer.record_metric(
            "train/nonfinite_loss_microbatches", total_nonfinite, ReduceType.sum
        )
        self.log_accumulated_extra_metrics(
            accumulated_extra_metrics, extra_metric_counts
        )
        self.log_regularization(total_batch_reg)

        del batch, batch_data  # In case this helps with memory utilization.
        del masked_batch
        del latent, decoded, target_output

    def _check_single_bandsets(self, batch: MaskedOlmoEarthSample) -> None:
        """The independent draw gives a token's band sets the same pixel: insist on one."""
        tokenization = self.model.target_encoder.patch_embeddings.tokenization_config
        for name in batch.modalities:
            if (
                Modality.get(name).is_spatial
                and tokenization.get_num_bandsets(name) > 1
            ):
                raise ValueError(
                    f"pixel_target_draw='independent' needs one band set per modality; "
                    f"{name} has {tokenization.get_num_bandsets(name)}"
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
        with self._model_forward_context():
            (
                latent,
                decoded,
                _,
                reconstructed,
                extra_metrics,
                supervision_preds,
                student_outputs,
            ) = self.model(
                batch,
                patch_size,
                query_pixel_shift=query_pixel_shift,
                location_query_patch_size=location_query_patch_size,
            )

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
                distill_head = self.model.highres_distillation_head
                teacher_targets = None
                if distill_head is not None:
                    assert self.highres_teacher is not None
                    teacher_targets = distill_head.teacher_targets(
                        batch, latent, decoded, self.highres_teacher
                    )
            # Compute losses outside autocast: the loss internals cast to fp32
            # explicitly, but under autocast ops like bmm get re-cast to bf16,
            # silently changing the loss values (e.g. the same_target_threshold
            # similarity masking). This keeps the loss identical across
            # FSDP-param-cast and autocast (ddp) precision modes.
            with torch.autocast(torch.device(self.device).type, enabled=False):
                loss = self.loss_fn(decoded, target_output)
                pixel_head = self.model.pixel_reconstruction_head
                if pixel_head is not None:
                    # Auxiliary L1 on the raw pixels of the cell each predicted token
                    # is scored on; both terms are also logged unweighted.
                    pixel_l1, per_modality_l1 = pixel_head(
                        decoded, batch, pixel_offsets, patch_size
                    )
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["loss_terms/base"] = loss.detach()
                    extra_metrics["loss_terms/pixel_l1"] = pixel_l1.detach()
                    for mod_name, mod_l1 in per_modality_l1.items():
                        extra_metrics[f"pixel_l1/{mod_name}"] = mod_l1
                    loss = loss + pixel_head.weight * pixel_l1
                if distill_head is not None:
                    # Cosine distillation of the teacher into the highres tokens;
                    # all terms are also logged unweighted.
                    distill_enc, distill_dec, distill_global = distill_head(
                        latent, decoded, teacher_targets, pixel_offsets, patch_size
                    )
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics["loss_terms/base"] = loss.detach()
                    extra_metrics["loss_terms/hr_distill_enc"] = distill_enc.detach()
                    extra_metrics["loss_terms/hr_distill_dec"] = distill_dec.detach()
                    loss = (
                        loss
                        + distill_head.encoder_weight * distill_enc
                        + distill_head.decoder_weight * distill_dec
                    )
                    if distill_head.global_head is not None:
                        extra_metrics["loss_terms/hr_distill_global"] = (
                            distill_global.detach()
                        )
                        loss = loss + distill_head.global_weight * distill_global
                if self.mae_loss is not None:
                    loss += self.mae_loss.compute(reconstructed, batch)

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

            return loss, latent, decoded, target_output, extra_metrics
