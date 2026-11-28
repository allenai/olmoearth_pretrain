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
from olmoearth_pretrain.nn.latent_mim import FrozenTargetProjection, LatentMIM
from olmoearth_pretrain.nn.pixel_targets import (
    PooledPixelQueries,
    gather_pixels,
    gather_pooled_pixels,
    offsets_to_query_shift,
    sample_independent_pixel_offsets,
    sample_pixel_offsets,
    sample_pooled_pixel_queries,
    spatial_token_grid,
)
from olmoearth_pretrain.nn.strata_aux import (
    ema_invariance_loss,
    ema_update,
    recdisc_loss,
    unmask_encoder_modalities,
)
from olmoearth_pretrain.nn.strata_losses import (
    head_of_batch,
    mix_batch,
    mixup_targets,
    register_match_loss,
    resid_rec_loss,
    time_block_view,
    zero_touch,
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
        pixel_target_draw: ``"shared"`` (one pixel per cell for all its tokens),
            ``"independent"`` (one pixel per token) or ``"pooled"`` (as many pixels
            as masked tokens, drawn from all masked pixels of the sample).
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
    pixel_target_draw: str = "shared"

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
        pixel_target_draw: str = "shared",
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
            pixel_target_draw: ``"shared"``: one pixel per (sample, cell), shared by
                every token on the cell (all timesteps, band sets, modalities).
                ``"independent"``: one pixel per token, i.e. per (sample, cell,
                timestep, modality); needs one band set per modality.
                ``"pooled"``: per (sample, modality), as many targets as masked
                tokens, drawn without replacement from every masked pixel, so a
                footprint can get zero or several; needs one band set per modality.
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

        if self.model.register_distillation_head is not None:
            self.total_loss_name = f"{self.total_loss_name}+student"
        self.pixel_targets = pixel_targets
        if pixel_targets and not isinstance(
            self.model.target_encoder, FrozenTargetProjection
        ):
            raise ValueError("pixel_targets requires projection_only_target=True")
        if pixel_target_draw not in ("shared", "independent", "pooled"):
            raise ValueError(
                f"pixel_target_draw must be 'shared', 'independent' or 'pooled', got "
                f"{pixel_target_draw!r}"
            )
        self.pixel_target_draw = pixel_target_draw

    def loss_fn(self, pred: Any, targets: Any) -> torch.Tensor:
        """Compute the loss between the predicted and target tensors."""
        return self.base_loss.compute(pred, targets)

    def train_batch(
        self,
        batch: tuple[int, MaskedOlmoEarthSample],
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
            batch: A (patch_size, MaskedOlmoEarthSample) tuple from the dataloader.
            dry_run: If True, skip metric recording and just run forward/backward.
        """
        if not dry_run:
            self.update_target_encoder()
            self.update_ema_teacher()
            self.update_split_teacher()
            self.update_slow_ema()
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
                    self.model_forward(masked_batch, patch_size, self.token_exit_cfg)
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

    def update_ema_teacher(self) -> None:
        """EMA update of the Strata invariance teacher (linear momentum schedule)."""
        config = getattr(self.model, "ema_invariance_config", None)
        if config is None:
            return
        momentum = config.ema_start + self.trainer.global_step * (
            config.ema_end - config.ema_start
        ) / max(self.trainer.max_steps, 1)
        ema_update(self.model.encoder, self.model.ema_encoder, momentum)
        self.trainer.record_metric("train/emainv_momentum", momentum, ReduceType.mean)

    def update_split_teacher(self) -> None:
        """EMA update of the split-view full-view teacher (linear momentum schedule)."""
        config = getattr(self.model, "split_invariance_config", None)
        if config is None:
            return
        momentum = config.ema_start + self.trainer.global_step * (
            config.ema_end - config.ema_start
        ) / max(self.trainer.max_steps, 1)
        ema_update(self.model.encoder, self.model.split_ema_encoder, momentum)
        self.trainer.record_metric("train/split_momentum", momentum, ReduceType.mean)

    def update_slow_ema(self) -> None:
        """EMA-of-weights copy of the encoder, kept for evaluation only."""
        decay = getattr(self.model, "slow_ema_decay", None)
        if decay is None:
            return
        ema_update(self.model.encoder, self.model.slow_ema_encoder, decay)

    def _strata_losses(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        decoded: TokensAndMasks,
        student_outputs: dict[str, Any] | None,
        pixel_offsets: torch.Tensor | dict[str, torch.Tensor] | None,
        main_stride: int | None,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """Split, mixup and residual-rec losses (``olmoearth_pretrain.nn.strata_losses``)."""
        model = self.model
        split_config = getattr(model, "split_invariance_config", None)
        mixup_config = getattr(model, "mixup_config", None)
        resid_config = getattr(model, "resid_rec_config", None)
        if split_config is None and mixup_config is None and resid_config is None:
            return None, {}
        only_decode = set(self.masking_strategy.only_decode_modalities)
        total: torch.Tensor | None = None
        metrics: dict[str, Any] = {}

        def _add(loss: torch.Tensor) -> None:
            nonlocal total
            total = loss if total is None else total + loss

        if resid_config is not None:
            if isinstance(pixel_offsets, dict):
                raise ValueError("resid_rec needs the shared pixel-target draw")
            loss, extra = resid_rec_loss(
                model.resid_rec_head,
                resid_config,
                decoded,
                batch,
                pixel_offsets,
                patch_size,
                model.encoder.patch_embeddings.tokenization_config,
            )
            assert loss is not None
            _add(loss)
            metrics["resid_rec/loss"] = loss.detach()
            metrics.update(extra)

        perceiver = model.encoder.perceiver
        if split_config is not None:
            n = max(1, round(batch.batch_size * split_config.view_fraction))
            sub = head_of_batch(batch, n)
            view, hidden = time_block_view(
                sub, only_decode, split_config.block_min, split_config.block_max
            )
            _, _, view_kwargs = unpack_encoder_output(
                model.encoder(view, patch_size=patch_size)
            )
            stride = perceiver.last_latent_stride
            teacher_input = unmask_encoder_modalities(sub, only_decode)
            teacher_perceiver = model.split_ema_encoder.perceiver
            teacher_perceiver.latent_stride_override = stride
            try:
                with torch.no_grad():
                    teacher_out = model.split_ema_encoder(
                        teacher_input, patch_size=patch_size
                    )
            finally:
                teacher_perceiver.latent_stride_override = None
            _, _, teacher_kwargs = unpack_encoder_output(teacher_out)
            student_grid = view_kwargs["registers"]
            teacher_grid = teacher_kwargs["registers"]
            loss, extra = register_match_loss(
                model.split_predictor,
                student_grid.flatten(1, 2),
                teacher_grid.flatten(1, 2),
                None,
                split_config.loss,
                split_config.num_cells,
                split_config.tau,
            )
            _add(split_config.weight * loss)
            metrics["split/loss"] = (split_config.weight * loss).detach()
            metrics["split/hidden_timesteps"] = hidden.float().sum(1).mean()
            for key, value in extra.items():
                metrics[f"split/{key}"] = value

        if mixup_config is not None:
            assert student_outputs is not None and main_stride is not None
            n = max(1, round(batch.batch_size * mixup_config.frac))
            sub = head_of_batch(batch, n)
            grid = spatial_token_grid(sub, patch_size)
            if grid[0] < 2 and grid[1] < 2:
                _add(zero_touch(model.mixup_predictor))
            else:
                mixed, share, has_visible, shift = mix_batch(
                    sub, patch_size, grid, only_decode
                )
                perceiver.latent_stride_override = main_stride
                try:
                    _, _, mixed_kwargs = unpack_encoder_output(
                        model.encoder(mixed, patch_size=patch_size)
                    )
                finally:
                    perceiver.latent_stride_override = None
                mixed_grid = mixed_kwargs["registers"]
                targets, share_r = mixup_targets(
                    student_outputs["register_grid"][:n],
                    share,
                    shift,
                    patch_size,
                    main_stride,
                )
                per_cell = patch_size // main_stride
                valid = has_visible.repeat_interleave(per_cell, 1).repeat_interleave(
                    per_cell, 2
                )
                loss, extra = register_match_loss(
                    model.mixup_predictor,
                    mixed_grid.flatten(1, 2),
                    targets.flatten(1, 2),
                    valid.flatten(1, 2),
                    mixup_config.loss,
                    mixup_config.num_cells,
                    mixup_config.tau,
                )
                _add(mixup_config.weight * loss)
                metrics["mixup/loss"] = (mixup_config.weight * loss).detach()
                metrics["mixup/share"] = share_r.mean().detach()
                for key, value in extra.items():
                    metrics[f"mixup/{key}"] = value
        return total, metrics

    def _strata_aux_losses(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        decoded: TokensAndMasks,
        target_output: TokensAndMasks,
        student_outputs: dict[str, Any] | None,
        pixel_offsets: torch.Tensor | dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """Recdisc and EMA-invariance losses (``olmoearth_pretrain.nn.strata_aux``)."""
        recdisc_config = getattr(self.model, "recdisc_config", None)
        ema_config = getattr(self.model, "ema_invariance_config", None)
        if recdisc_config is None and ema_config is None:
            return None, {}
        assert student_outputs is not None
        register_grid = student_outputs["register_grid"]
        perceiver = self.model.encoder.perceiver
        latent_stride = perceiver.last_latent_stride
        total: torch.Tensor | None = None
        metrics: dict[str, Any] = {}

        if recdisc_config is not None:
            if isinstance(pixel_offsets, dict) or self.pixel_target_draw != "shared":
                raise ValueError("recdisc needs the shared pixel-target draw")
            for name in recdisc_config.modalities:
                targets = getattr(target_output, name, None)
                if targets is None:
                    continue
                loss, extra = recdisc_loss(
                    self.model.recdisc_head,
                    recdisc_config,
                    register_grid,
                    latent_stride,
                    patch_size,
                    pixel_offsets,
                    targets,
                    getattr(decoded, f"{name}_mask"),
                    batch.timestamps,
                )
                total = loss if total is None else total + loss
                metrics[f"recdisc/{name}"] = loss.detach()
                metrics[f"recdisc/{name}_queries"] = extra["queries_per_sample"]

        if ema_config is not None:
            teacher_input = unmask_encoder_modalities(
                batch, set(self.masking_strategy.only_decode_modalities)
            )
            teacher_perceiver = self.model.ema_encoder.perceiver
            teacher_perceiver.latent_stride_override = latent_stride
            try:
                with torch.no_grad():
                    teacher_out = self.model.ema_encoder(
                        teacher_input, patch_size=patch_size
                    )
            finally:
                teacher_perceiver.latent_stride_override = None
            _, _, teacher_kwargs = unpack_encoder_output(teacher_out)
            loss, extra = ema_invariance_loss(
                self.model.ema_invariance_predictor,
                register_grid,
                teacher_kwargs["registers"],
                ema_config,
            )
            total = loss if total is None else total + loss
            metrics["emainv/loss"] = loss.detach()
            for key, value in extra.items():
                metrics[f"emainv/{key}"] = value
        return total, metrics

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
    ) -> tuple[
        torch.Tensor,
        TokensAndMasks,
        TokensAndMasks,
        TokensAndMasks,
        dict[str, Any] | None,
    ]:
        """Run a forward pass."""
        # Pixel targets: one uniformly drawn pixel per token cell. At ps=1 the cell IS
        # the pixel, so the standard path is already pixel-resolution.
        pixel_offsets: torch.Tensor | dict[str, torch.Tensor] | None = None
        query_pixel_shift: torch.Tensor | dict[str, torch.Tensor] | None = None
        pooled_queries: dict[str, PooledPixelQueries] | None = None
        if self.pixel_targets and patch_size > 1:
            if self.pixel_target_draw == "pooled":
                self._check_single_bandsets(batch)
                pooled_queries = sample_pooled_pixel_queries(
                    batch, patch_size, device=self.device
                )
            elif self.pixel_target_draw == "independent":
                self._check_single_bandsets(batch)
                pixel_offsets = sample_independent_pixel_offsets(
                    batch, patch_size, device=self.device
                )
                query_pixel_shift = {
                    name: offsets_to_query_shift(offsets, patch_size)
                    for name, offsets in pixel_offsets.items()
                }
            else:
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
                pooled_queries=pooled_queries,
            )

            with torch.no_grad():
                logger.info("Target Encoder forward pass...")
                target_input = batch.unmask()
                target_patch_size = patch_size
                if pooled_queries is not None:
                    # One target per pooled slot, in forward_pooled's layout.
                    target_input = gather_pooled_pixels(
                        target_input, pooled_queries, patch_size
                    )
                    target_patch_size = 1
                elif pixel_offsets is not None:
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
                    self.model.register_distillation_head is not None
                    and student_outputs is not None
                    and student_outputs["student_registers"] is not None
                ):
                    # Detached-student loss: the head detaches the teacher registers and
                    # the student's inputs were detached inside the encoder, so none of
                    # this reaches the encoder or the Perceiver.
                    distill_loss, distill_metrics = (
                        self.model.register_distillation_head(
                            student_outputs["registers"],
                            student_outputs["student_registers"],
                        )
                    )
                    loss = loss + distill_loss
                    if extra_metrics is None:
                        extra_metrics = {}
                    extra_metrics.update(distill_metrics)

            main_stride = (
                self.model.encoder.perceiver.last_latent_stride
                if getattr(self.model.encoder, "perceiver", None) is not None
                else None
            )
            aux_loss, aux_metrics = self._strata_aux_losses(
                batch,
                patch_size,
                decoded,
                target_output,
                student_outputs,
                pixel_offsets,
            )
            if aux_loss is not None:
                loss = loss + aux_loss
                if extra_metrics is None:
                    extra_metrics = {}
                extra_metrics.update(aux_metrics)
            strata_loss, strata_metrics = self._strata_losses(
                batch,
                patch_size,
                decoded,
                student_outputs,
                pixel_offsets,
                main_stride,
            )
            if strata_loss is not None:
                loss = loss + strata_loss
                if extra_metrics is None:
                    extra_metrics = {}
                extra_metrics.update(strata_metrics)

            return loss, latent, decoded, target_output, extra_metrics
