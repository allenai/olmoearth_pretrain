"""Training and optimizer abstraction for OlmoEarth Pretrain."""

import math
import random
import time
from dataclasses import dataclass, field
from logging import getLogger
from typing import Any

import numpy as np
import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from olmo_core.distributed.parallel import DataParallelConfig
from olmo_core.distributed.utils import get_local_rank, get_local_tensor
from olmo_core.optim import OptimConfig
from olmo_core.optim.scheduler import Scheduler
from olmo_core.train.common import ReduceType

from olmoearth_pretrain.data.collate import count_seq_lengths
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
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
from olmoearth_pretrain.train.cast_once import LinearWeightCaster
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
            gradient back to fp32 in one kernel on the first microbatch (see
            ``olmoearth_pretrain.train.cast_once``). Same results as autocast (to
            rounding for a Linear also called outside autocast), fewer kernel
            launches. Requires replicated (ddp) or no data parallelism.
        compile_model_forward: ``torch.compile(dynamic=True)`` of the whole
            training forward (model, targets and losses) as compiled graphs, with
            Dynamo's ``specialize_float`` set and its automatic dynamic shapes off,
            process-wide. Any per-block compile from ``compile_model`` is inlined
            into them. The distillation head and the sub-patch offset loss are
            separate graphs, called after them. Before step 1, ``pre_train``
            compiles every graph with one dry-run batch per shape variant, plus one
            with the head's location tokens under ``gram_max_tokens``. On the v1.3
            RC recipe that takes about 5 minutes with a warm compile cache and 30
            minutes with an empty one (1 H100). Compile caches are per GPU: a
            cache filled by a 1-GPU job serves only rank 0 of an 8-GPU job, and
            the other ranks' cold compiles then outlast the 15-minute collective
            timeout.
            With a full target encoder (``projection_only_target=False``, a
            ``token_exit_cfg`` depth above 0, no flash attention), the first batches
            with a missing token still compile graphs mid-run: the eval-mode target
            encoder skips its attention mask when no token is missing
            (``Encoder._maybe_get_attn_mask``), and the warm-up's mock batches have
            none.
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
    compile_model_forward: bool = False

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

    # Set on the instance once train_batch has warned that it cannot count the tokens.
    _warned_seq_lengths = False
    # A subclass with its own losses on the location tokens sets this: then
    # _forward_and_losses returns them even without a distillation head.
    _wants_location_tokens = False

    def __init__(
        self,
        model: LatentMIM,
        optim_config: OptimConfig,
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
        compile_model_forward: bool = False,
    ):
        """Initialize the training module.

        Args:
            model: The transformer model to train.
            optim_config: The corresponding optimizer config.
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
            compile_model_forward: Compile ``model_forward`` as one function with
                dynamic shapes.
        """
        super().__init__(
            model=model,
            optim_config=optim_config,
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

        self._subpatch_offset_loss = subpatch_offset_loss
        self.compile_model_forward = compile_model_forward
        if compile_model_forward:
            # Headroom over Dynamo's default of 8 graphs per code object: token
            # counts stay symbolic, but each shape variant ``pre_train`` warms up can
            # take its own graph.
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit, 64
            )
            # Python floats as constants: the graphs read ~150 module floats (norm
            # eps, dropout p, rope_base, loss weights), all fixed at build. Left
            # symbolic, as dynamic=True makes them, some cannot become tensors, and
            # Dynamo traces each graph a second time with those specialized, after
            # AOTAutograd has run on the first: over a third of a warm-cache warm-up.
            torch._dynamo.config.specialize_float = True
            # Recompiles keep duck-sized shapes (one symbol per distinct size), as the
            # first compile has. With automatic dynamic shapes, a size that differs from
            # the previous compile's gets its own symbol: every modality's height,
            # width and timesteps, ~45 symbols instead of ~11. The patch grid's max over
            # the modalities' heights then becomes a sympy Max over all of them, in
            # every index expression downstream, and the graphs after the first
            # patch-size change took 2-5x longer to compile (and ~6x longer to load
            # from a warm cache). dynamic=True already makes every size symbolic.
            torch._dynamo.config.automatic_dynamic_shapes = False
            # Inductor's tiling analysis asks sympy whether index expressions are
            # constant; sympy substitutes random values for the symbols, and on some
            # dynamic shapes torch 2.9 then fails `assert p >= 0` in a random compile.
            # Inductor's config notes the analysis does not yet apply to dynamic
            # shapes.
            options = {"triton.coalesce_tiling_analysis": False}
            self._forward_and_losses = torch.compile(  # type: ignore[method-assign]
                self._forward_and_losses, dynamic=True, options=options
            )
            # Its own graph, called by model_forward after _forward_and_losses:
            # inlined, the token count's side of gram_max_tokens would double the
            # variants of the graph it sits in.
            if self.model.location_token_distillation_head is not None:
                self.model.location_token_distillation_head.compile(
                    dynamic=True, options=options
                )
            # Also its own graph, for the same reason: in _forward_and_losses, its
            # `location_query_patch_size < patch_size` test would split the main
            # graph's shape variants in two.
            self._subpatch_offset_loss = torch.compile(
                subpatch_offset_loss, dynamic=True, options=options
            )

    def on_attach(self) -> None:
        """Check that the data loader masks this module's only_decode_modalities.

        The encoder skips embedding them, but the masks come from the data loader's
        masking strategy: a modality it lets into the encoder would be zeros. The data
        loader may list more (the encoder then embeds their tokens only to drop them). A
        data loader without a masking strategy (an evaluate job's mock) is not checked,
        nor are modalities its dataset doesn't train on, which never reach the encoder.
        """
        super().on_attach()
        masking_strategy = getattr(self.trainer.data_loader, "masking_strategy", None)
        if masking_strategy is None:
            return
        data_loader_modalities = (
            getattr(masking_strategy, "only_decode_modalities", None) or []
        )
        modalities = (
            getattr(self.masking_strategy, "only_decode_modalities", None) or []
        )
        dataset = getattr(self.trainer.data_loader, "dataset", None)
        training_modalities = getattr(dataset, "training_modalities", None)
        if training_modalities is not None:
            modalities = [m for m in modalities if m in training_modalities]
        if not set(modalities) <= set(data_loader_modalities):
            raise ValueError(
                f"only_decode_modalities of train module ({sorted(modalities)}) must "
                "all be only_decode_modalities of dataloader "
                f"({sorted(data_loader_modalities)})"
            )

    def pre_train(self) -> None:
        """Under ``compile_model_forward``, compile the graphs before the first step.

        Runs a dry-run batch (forward and backward, no update) for each combination of
        what the compiled graphs specialize on: patch size 1, the largest and one in
        between; one timestep or more; location queries as coarse as the patches or
        finer; with a distillation head, location tokens on each side of its
        ``gram_max_tokens``. Without it each new combination recompiles mid-run. The
        RNG states are restored afterwards.
        """
        super().pre_train()
        if not self.compile_model_forward:
            return
        # Nothing will train: a finished run, or a canceled one (an evaluate job
        # cancels after its startup evals). olmo-core skips its dry-run batch the same way.
        if self.trainer.training_complete:
            return
        data_loader = self.trainer.data_loader
        min_ps, max_ps = data_loader.min_patch_size, data_loader.max_patch_size
        variants: list[tuple[int, ...]] = [
            (patch_size, num_timesteps, location_query_patch_size)
            for patch_size in sorted({min_ps, (min_ps + max_ps) // 2, max_ps})
            for num_timesteps in (1, data_loader.max_timesteps)
            for location_query_patch_size in sorted(
                {
                    patch_size,
                    max(
                        [d for d in range(1, patch_size) if patch_size % d == 0],
                        default=patch_size,
                    ),
                }
            )
        ]
        head = self.model.location_token_distillation_head
        if head is not None:
            # The distillation head is its own graph, specialized on whether a
            # microbatch's location tokens exceed gram_max_tokens. The 6x6 grids above
            # can all exceed it (RC: 64 x 36), so add the largest grid that does not,
            # at one location query per token.
            microbatch_size = min(
                self.rank_microbatch_size,
                data_loader.global_batch_size // data_loader.dp_world_size,
            )
            sampled_hw_p = math.isqrt(head.gram_max_tokens // microbatch_size)
            if 2 <= sampled_hw_p < 6:
                variants.append((min_ps, 1, min_ps, sampled_hw_p))
        start = time.monotonic()
        numpy_state, python_state = np.random.get_state(), random.getstate()
        with torch.random.fork_rng(
            devices=[self.device] if self.device.type == "cuda" else []
        ):
            for variant in variants:
                self.train_batch(data_loader.get_mock_batch(*variant), dry_run=True)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        logger.info(
            f"Compiled model_forward for {len(variants)} batch variants "
            f"in {time.monotonic() - start:.0f}s"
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
        # The encoder counts the tokens of the batch modalities it supports, the
        # decoder those of them it supports too: one count serves both only when
        # these agree.
        modalities = set(batch_data.modalities) & set(
            self.model.encoder.supported_modality_names
        )
        decoder_lacks = modalities - set(self.model.decoder.supported_modality_names)
        seq_lengths: torch.Tensor | None = None
        if not decoder_lacks:
            seq_lengths = count_seq_lengths(batch_data, patch_size, modalities)
        elif not self._warned_seq_lengths:
            self._warned_seq_lengths = True
            logger.warning(
                f"The decoder does not support {sorted(decoder_lacks)}: the model reads "
                "its sequence lengths from the masks on the device (a host sync)"
            )

        # Split batch into microbatches
        masked_microbatches = split_masked_batch(batch_data, self.rank_microbatch_size)
        num_microbatches = len(masked_microbatches)
        max_lengths = (
            [
                microbatch_seq_lengths.amax(dim=0).tolist()
                for microbatch_seq_lengths in seq_lengths.split(
                    self.rank_microbatch_size
                )
            ]
            if seq_lengths is not None
            else [[None, None]] * num_microbatches
        )

        for microbatch_idx in range(num_microbatches):
            with self._train_microbatch_context(microbatch_idx, num_microbatches):
                microbatch_masked = masked_microbatches[microbatch_idx]
                logger.info(
                    f"Training microbatch {microbatch_idx} of {num_microbatches} "
                    f"with batch size {microbatch_masked.batch_size} on rank {get_local_rank()}"
                )
                masked_batch = microbatch_masked.to_device(self.device)
                max_length_of_unmasked_tokens, max_length_of_decoded_tokens = (
                    max_lengths[microbatch_idx]
                )

                # Run Encoder and decoder on the augmented input
                loss, latent, decoded, target_output, extra_metrics = (
                    self.model_forward(
                        masked_batch,
                        patch_size,
                        self.token_exit_cfg,
                        location_query_patch_size=location_query_patch_size,
                        max_length_of_unmasked_tokens=max_length_of_unmasked_tokens,
                        max_length_of_decoded_tokens=max_length_of_decoded_tokens,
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

                self._backward(loss, microbatch_idx)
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

    def model_forward(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        token_exit_cfg: dict[str, int],
        location_query_patch_size: int | None = None,
        max_length_of_unmasked_tokens: int | None = None,
        max_length_of_decoded_tokens: int | None = None,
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
        ``max_length_of_unmasked_tokens``, ``max_length_of_decoded_tokens``: the batch's
        most ``MaskValue.ONLINE_ENCODER`` and ``MaskValue.DECODER`` tokens in a sample,
        known on the CPU (see :meth:`LatentMIM.forward`). None = read from the masks.
        """
        loss, latent, decoded, target_output, extra_metrics, location_tokens = (
            self._forward_and_losses(
                batch,
                patch_size,
                token_exit_cfg,
                location_query_patch_size=location_query_patch_size,
                max_length_of_unmasked_tokens=max_length_of_unmasked_tokens,
                max_length_of_decoded_tokens=max_length_of_decoded_tokens,
            )
        )
        loss, extra_metrics = self._location_token_losses(
            loss,
            extra_metrics,
            location_tokens,
            batch,
            patch_size,
            location_query_patch_size,
        )
        return loss, latent, decoded, target_output, extra_metrics

    def _location_token_losses(
        self,
        loss: torch.Tensor,
        extra_metrics: dict[str, Any] | None,
        location_tokens: tuple[torch.Tensor, torch.Tensor | None] | None,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        location_query_patch_size: int | None,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        """Add the losses on the location tokens (distillation, sub-patch offset).

        After :meth:`_forward_and_losses` rather than in it: under
        ``compile_model_forward`` each is its own graph (see ``__init__``). A call that
        broke the main graph would have Dynamo trace it twice up to the break.
        """
        if location_tokens is None:
            return loss, extra_metrics
        teacher_tokens, student_tokens = location_tokens
        head = self.model.location_token_distillation_head
        with torch.autocast(torch.device(self.device).type, enabled=False):
            if head is not None and student_tokens is not None:
                # Detached-student loss: the head detaches the teacher location
                # tokens and the student's inputs were detached inside the encoder,
                # so none of this reaches the encoder or the AttentionPooler.
                distill_loss, distill_metrics = head(teacher_tokens, student_tokens)
                loss = loss + distill_loss
                if extra_metrics is None:
                    extra_metrics = {}
                extra_metrics.update(distill_metrics)
            if (
                self.subpatch_offset_loss_weight > 0
                and location_query_patch_size is not None
                and location_query_patch_size < patch_size
            ):
                offset_loss = self._subpatch_offset_loss(
                    teacher_tokens,
                    spatial_token_grid(batch, patch_size),
                    patch_size // location_query_patch_size,
                )
                loss = loss + self.subpatch_offset_loss_weight * offset_loss
                if extra_metrics is None:
                    extra_metrics = {}
                extra_metrics["subpatch_offset_loss"] = offset_loss.detach()
        return loss, extra_metrics

    def _draw_pixel_offsets(
        self, batch: MaskedOlmoEarthSample, patch_size: int
    ) -> torch.Tensor:
        """Pixel targets: the drawn pixel of each token cell (``sample_pixel_offsets``).

        One method, so a compiled caller can leave the random draw to eager code.
        """
        return sample_pixel_offsets(
            batch.batch_size,
            spatial_token_grid(batch, patch_size),
            patch_size,
            device=self.device,
        )

    def _restrict_decode_targets(
        self,
        batch: MaskedOlmoEarthSample,
        pixel_offsets: torch.Tensor | None,
        patch_size: int,
    ) -> tuple[MaskedOlmoEarthSample, dict[str, Any] | None]:
        """Hook before the forward: take decode tokens out of the MIM targets (off here).

        A subclass may turn DECODER tokens TARGET_ENCODER_ONLY (neither encoded nor
        decoded, so not scored and not a negative). ``pixel_offsets`` are the drawn
        target pixels (None at patch size 1 or without pixel targets). Returns the
        batch and metrics to log (None).
        """
        return batch, None

    def _target_input(self, batch: MaskedOlmoEarthSample) -> MaskedOlmoEarthSample:
        """The target encoder's input: the batch with every present token visible.

        One method, so a subclass can change what only the target branch sees.
        """
        return batch.unmask()

    def _supervision_targets(
        self, batch: MaskedOlmoEarthSample
    ) -> MaskedOlmoEarthSample:
        """The batch the supervision heads' losses read their targets from (the batch).

        One method, so a subclass can change what only the supervision losses see.
        """
        return batch

    def _unused_token_skips(
        self, batch: MaskedOlmoEarthSample, patch_size: int
    ) -> tuple[
        dict[str, int] | None,
        dict[str, tuple[torch.Tensor, int]] | None,
        bool,
    ]:
        """Exact skips of work the losses never read (off here; see the lean module).

        Returns the encoder's per-modality embedding bounds, the target projection's
        token selection, and whether to skip unused pooler/decoder outputs.
        """
        return None, None, False

    def _forward_and_losses(
        self,
        batch: MaskedOlmoEarthSample,
        patch_size: int,
        token_exit_cfg: dict[str, int],
        location_query_patch_size: int | None = None,
        max_length_of_unmasked_tokens: int | None = None,
        max_length_of_decoded_tokens: int | None = None,
    ) -> tuple[
        torch.Tensor,
        TokensAndMasks,
        TokensAndMasks,
        TokensAndMasks,
        dict[str, Any] | None,
        tuple[torch.Tensor, torch.Tensor | None] | None,
    ]:
        """:meth:`model_forward` up to the losses on the location tokens.

        The function ``compile_model_forward`` compiles. Also returns
        ``(location_tokens, student_location_tokens)`` for those losses, or None
        when there are none to compute (and a subclass does not set
        ``_wants_location_tokens``).
        """
        # Pixel targets: one uniformly drawn pixel per token cell. At ps=1 the cell IS
        # the pixel, so the standard path is already pixel-resolution.
        pixel_offsets = None
        query_pixel_shift = None
        if self.pixel_targets and patch_size > 1:
            pixel_offsets = self._draw_pixel_offsets(batch, patch_size)
            query_pixel_shift = offsets_to_query_shift(pixel_offsets, patch_size)
        batch, target_metrics = self._restrict_decode_targets(
            batch, pixel_offsets, patch_size
        )
        encoder_select, target_select, skip_outputs = self._unused_token_skips(
            batch, patch_size
        )
        speedups: dict[str, Any] = {}
        if encoder_select is not None:
            speedups["encoder_select_bounds"] = encoder_select
        if skip_outputs:
            speedups["skip_unused_outputs"] = True
        target_speedups: dict[str, Any] = {}
        if target_select is not None:
            target_speedups["token_select"] = target_select
        # The autocast of _model_forward_context, written out: torch.compile (Dynamo)
        # cannot trace its contextlib generator and ExitStack.
        with torch.autocast(
            torch.device(self.device).type,
            dtype=self.autocast_precision,
            enabled=self.autocast_precision is not None,
        ):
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
                only_decode_modalities=getattr(
                    self.masking_strategy, "only_decode_modalities", []
                ),
                max_length_of_unmasked_tokens=max_length_of_unmasked_tokens,
                max_length_of_decoded_tokens=max_length_of_decoded_tokens,
                **speedups,
            )
            if target_metrics is not None:
                extra_metrics = {**(extra_metrics or {}), **target_metrics}

            with torch.no_grad():
                target_input = self._target_input(batch)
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
                    **target_speedups,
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
                        self._supervision_targets(batch),
                        self.model.supervision_head,
                    )
                    loss = loss + sup_loss
                    for mod_name, mod_loss in per_modality_losses.items():
                        if extra_metrics is None:
                            extra_metrics = {}
                        extra_metrics[f"supervision/{mod_name}"] = mod_loss

            location_tokens = None
            if student_outputs is not None and (
                self.model.location_token_distillation_head is not None
                or self.subpatch_offset_loss_weight > 0
                or self._wants_location_tokens
            ):
                location_tokens = (
                    student_outputs["location_tokens"],
                    student_outputs["student_location_tokens"],
                )
            return (
                loss,
                latent,
                decoded,
                target_output,
                extra_metrics,
                location_tokens,
            )
