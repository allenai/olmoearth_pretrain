"""LatentMIM train module for the lean 1-GPU path: one CUDA graph per batch shape.

:class:`LeanLatentMIMTrainModule` trains the same model with the same objective as
:class:`~olmoearth_pretrain.train.train_module.latent_mim.LatentMIMTrainModule` (it
reuses its ``model_forward``, losses and optimizer step), but every step is one replay
of a CUDA graph captured per :class:`~olmoearth_pretrain.train.lean.buckets.LeanBucket`:

* the batch arrives as raw stored crops from
  :class:`~olmoearth_pretrain.data.lean_loader.LeanDataLoader` and is copied into the
  bucket's static input buffers (pinned memory, asynchronous);
* the graph assembles and masks it on the GPU
  (:class:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler`), runs the forward
  with the bucket's static encoder/decoder length bounds, every loss, and the backward,
  accumulating into persistent gradient buffers that it zeroes first;
* the loss and metrics land in one persistent vector, cloned per step for the Trainer.

The optimizer step (grad norm, non-finite skip, clipping, LR schedule, fused AdamW) is the
base class's, run eagerly: a few device-side launches that overlap the next graph. No
step reads a value back to the host.

Graphs are captured in :meth:`pre_train` (or on a bucket's first use), each after an
eager warm-up that triggers the per-block ``torch.compile`` of ``compile_model``. All
graphs share one memory pool, so the activation memory is that of the largest bucket.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import torch
from olmo_core.train.common import ReduceType
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from olmoearth_pretrain.data.lean_loader import LeanBatch, LeanDataLoader, LeanRawBatch
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.train.lean.buckets import (
    EncodableUnit,
    LeanBucket,
    TokenBounds,
    token_bounds,
)
from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec
from olmoearth_pretrain.train.masking import RandomTimeWithDecodeMaskingStrategy
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)
from olmoearth_pretrain.train.train_module.train_module import OlmoEarthTrainModule

logger = logging.getLogger(__name__)


@dataclass
class LeanLatentMIMTrainModuleConfig(LatentMIMTrainModuleConfig):
    """Config of :class:`LeanLatentMIMTrainModule`.

    Args:
        cuda_graphs: Capture each bucket's step as a CUDA graph (needs CUDA). False runs
            the same static-shape step eagerly (CPU tests, debugging).
        truncate_loss_to_decoded: Score only each modality's first ``K`` sorted tokens
            in the patch discrimination loss (``K`` = the bucket's decode bound); same
            loss up to float rounding.
        graph_warmup_steps: Eager steps per bucket before its capture.
        capture_all_buckets_in_pre_train: Capture every bucket before step 1 (else each
            on first use).
        compile_static_forward: Also ``torch.compile`` the batch assembly and the
            forward + losses (``_forward_and_losses``) with static shapes: one graph per
            bucket, fusing the glue around the per-block compiled blocks. Longer
            compile, less GPU time.
        sdpa_backends: Scaled-dot-product-attention backends in priority order
            (``SDPBackend`` names, e.g. ``["CUDNN_ATTENTION", "EFFICIENT_ATTENTION"]``);
            each call uses the first that supports it. None (default) keeps PyTorch's
            order (the memory-efficient kernel for the masked encoder attention).
            cuDNN runs the masked attention 1.35-2.7x faster in isolation, but on torch
            2.9.1 its kernels fault (illegal memory access) when replayed from a CUDA
            graph, so only use it with ``cuda_graphs=False``.
    """

    cuda_graphs: bool = True
    truncate_loss_to_decoded: bool = True
    graph_warmup_steps: int = 2
    capture_all_buckets_in_pre_train: bool = True
    compile_static_forward: bool = False
    sdpa_backends: list[str] | None = None

    def build(
        self,
        model: LatentMIM,
        device: torch.device | None = None,
    ) -> LeanLatentMIMTrainModule:
        """Build the train module."""
        kwargs = self.prepare_kwargs()
        return LeanLatentMIMTrainModule(model=model, device=device, **kwargs)


@dataclass
class _BucketState:
    """Static buffers, bounds and graph of one bucket."""

    bucket: LeanBucket
    bounds: TokenBounds
    inputs: dict[str, Tensor]
    out: Tensor | None = None
    metric_names: list[str] = field(default_factory=list)
    graph: torch.cuda.CUDAGraph | None = None
    warmup_s: float = 0.0
    capture_s: float = 0.0


class LeanLatentMIMTrainModule(LatentMIMTrainModule):
    """LatentMIM training with static bucket shapes, GPU batch assembly and CUDA graphs."""

    def __init__(
        self,
        *args: Any,
        cuda_graphs: bool = True,
        truncate_loss_to_decoded: bool = True,
        graph_warmup_steps: int = 2,
        capture_all_buckets_in_pre_train: bool = True,
        compile_static_forward: bool = False,
        sdpa_backends: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; see :class:`LeanLatentMIMTrainModuleConfig`."""
        if kwargs.get("cast_linear_weights_once"):
            raise ValueError(
                "the lean train module does not use cast_linear_weights_once (the "
                "autocast casts run inside the CUDA graph)"
            )
        super().__init__(*args, **kwargs)
        if self.is_fsdp:
            raise ValueError("the lean train module is single-GPU (no FSDP)")
        if not isinstance(self.masking_strategy, RandomTimeWithDecodeMaskingStrategy):
            raise ValueError(
                "the lean train module masks on the GPU with the random_time_with_decode "
                f"rules; got {type(self.masking_strategy).__name__}"
            )
        self.cuda_graphs = cuda_graphs and self.device.type == "cuda"
        self.truncate_loss_to_decoded = truncate_loss_to_decoded
        self.graph_warmup_steps = graph_warmup_steps
        self.capture_all_buckets_in_pre_train = capture_all_buckets_in_pre_train
        self._loader: LeanDataLoader | None = None
        self._assembler: GpuBatchAssembler | None = None
        self._states: dict[int, _BucketState] = {}
        self._grads: list[Tensor] | None = None
        self._grad_params: list[torch.nn.Parameter] | None = None
        self._pool: Any = None
        self._active_bounds: TokenBounds | None = None
        self.compile_static_forward = compile_static_forward
        self.sdpa_backends = (
            [getattr(SDPBackend, name) for name in sdpa_backends]
            if sdpa_backends
            else None
        )
        if compile_static_forward:
            if self.compile_model_forward:
                raise ValueError(
                    "compile_static_forward replaces compile_model_forward; set one"
                )
            # One graph per bucket (and per code object), so lift the recompile limit.
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit, 256
            )
            torch._dynamo.config.accumulated_recompile_limit = max(
                torch._dynamo.config.accumulated_recompile_limit, 4096
            )
            torch._dynamo.config.automatic_dynamic_shapes = False
            self._forward_and_losses = torch.compile(  # type: ignore[method-assign]
                self._forward_and_losses, dynamic=False
            )

    # ------------------------------------------------------------------ setup

    def on_attach(self) -> None:
        """Run the base checks, then set up the GPU assembly from the lean loader."""
        super().on_attach()
        loader = self.trainer.data_loader
        if isinstance(loader, LeanDataLoader):
            self.attach_lean_loader(loader)

    def attach_lean_loader(self, loader: LeanDataLoader) -> None:
        """Build the GPU batch assembler and the per-bucket token bounds."""
        strategy = self.masking_strategy
        assert isinstance(strategy, RandomTimeWithDecodeMaskingStrategy)
        source = loader.dataset
        supported = set(self.model.encoder.supported_modality_names)
        missing = set(source.training_modalities) - supported
        if missing:
            raise ValueError(f"the encoder does not support {sorted(missing)}")
        layouts = build_layouts(
            source.training_modalities,
            source.multitemporal,
            list(strategy.only_decode_modalities),
            strategy.tokenization_config,
            source.unsigned16,
        )
        assembler = GpuBatchAssembler(
            layouts,
            encode_ratio=strategy.encode_ratio,
            decode_ratio=strategy.decode_ratio,
            random_ratio=strategy.random_ratio,
        ).to(self.device)
        if self.compile_static_forward:
            assembler.compile(dynamic=False)
        elif self.compile_model_forward:
            assembler.compile(dynamic=True)
        self._assembler = assembler
        self._encodable = [
            EncodableUnit(m.name, k, m.multitemporal)
            for m in layouts
            if not m.decode_only
            for k in range(m.num_bandsets)
        ]
        self._decode_only = {
            m.name: (m.multitemporal, m.num_bandsets) for m in layouts if m.decode_only
        }
        self._loader = loader

    def bounds_for(self, bucket: LeanBucket) -> TokenBounds:
        """Static token bounds of a bucket."""
        strategy = self.masking_strategy
        assert isinstance(strategy, RandomTimeWithDecodeMaskingStrategy)
        decode_only = {
            name: ((bucket.timesteps if multitemporal else 1), nb)
            for name, (multitemporal, nb) in self._decode_only.items()
        }
        return token_bounds(
            bucket,
            self._encodable,
            decode_only,
            strategy.encode_ratio,
            strategy.decode_ratio,
        )

    def pre_train(self) -> None:
        """Capture every bucket's graph before the first step (timed per bucket)."""
        # Skip LatentMIMTrainModule.pre_train: its compile_model_forward warm-up builds
        # v1.3 mock batches; the bucket warm-ups below compile what the lean step runs.
        OlmoEarthTrainModule.pre_train(self)
        if self.trainer.training_complete or self._loader is None:
            return
        if self.capture_all_buckets_in_pre_train:
            self.prepare_all_buckets()

    def prepare_all_buckets(self) -> dict[str, dict[str, float]]:
        """Warm up every bucket, then capture every graph; returns per-bucket seconds.

        All warm-ups (which compile, and run outside the graph pool) come before any
        capture, and the allocator's cache is emptied in between, so the peak memory is
        the larger of one eager step and the shared pool, not their sum.
        """
        assert self._loader is not None
        start = time.monotonic()
        for i in range(len(self._loader.buckets)):
            if i not in self._states:
                self._states[i] = self._warm_up(i)
        if self.cuda_graphs:
            torch.cuda.empty_cache()
            for state in self._states.values():
                if state.graph is None:
                    self._capture(state)
        report = {
            str(state.bucket): {
                "warmup_s": state.warmup_s,
                "capture_s": state.capture_s,
            }
            for state in self._states.values()
        }
        logger.info(
            f"lean: prepared {len(report)} buckets in {time.monotonic() - start:.0f}s: "
            f"{report}"
        )
        return report

    def _state(self, bucket_index: int) -> _BucketState:
        state = self._states.get(bucket_index)
        if state is None:
            state = self._warm_up(bucket_index)
            if self.cuda_graphs:
                self._capture(state)
            self._states[bucket_index] = state
        return state

    def _warm_up(self, bucket_index: int) -> _BucketState:
        """Static inputs, bounds and eager warm-up steps (compiling) of one bucket."""
        assert self._loader is not None
        bucket = self._loader.buckets[bucket_index]
        template = self._loader.get_mock_batch(bucket_index)
        inputs = {
            k: v.to(self.device, non_blocking=True).clone()
            for k, v in template.data.tensors().items()
        }
        state = _BucketState(
            bucket=bucket, bounds=self.bounds_for(bucket), inputs=inputs
        )
        logger.info(f"lean: bucket {bucket} bounds {state.bounds}")
        start = time.monotonic()
        if self.cuda_graphs:
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(max(1, self.graph_warmup_steps)):
                    self._step(state)
            torch.cuda.current_stream(self.device).wait_stream(side)
            torch.cuda.synchronize(self.device)
        else:
            self._step(state)
        state.warmup_s = time.monotonic() - start
        self._check_grads(bucket)
        logger.info(f"lean: bucket {bucket}: warm-up {state.warmup_s:.1f}s")
        return state

    def _capture(self, state: _BucketState) -> None:
        """Capture a warmed-up bucket's step as a CUDA graph in the shared pool."""
        start = time.monotonic()
        graph = torch.cuda.CUDAGraph()
        # thread_local: the loader's threads may allocate pinned memory meanwhile.
        with torch.cuda.graph(
            graph, pool=self._pool, capture_error_mode="thread_local"
        ):
            self._step(state)
        if self._pool is None:
            self._pool = graph.pool()
        torch.cuda.synchronize(self.device)
        state.graph = graph
        state.capture_s = time.monotonic() - start
        logger.info(f"lean: bucket {state.bucket}: capture {state.capture_s:.1f}s")

    def _check_grads(self, bucket: LeanBucket) -> None:
        """Fix the persistent gradient buffers after the first warm-up."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        with_grad = [p for p in params if p.grad is not None]
        if self._grad_params is None:
            # Fresh contiguous buffers outside any graph pool (the warm-up's gradients
            # may be views into buffers allocated on the side stream).
            for p in with_grad:
                p.grad = torch.zeros_like(p, memory_format=torch.contiguous_format)
            self._grad_params = with_grad
            self._grads = [p.grad for p in with_grad]  # type: ignore[misc]
            return
        known = {id(p) for p in self._grad_params}
        got = {id(p) for p in with_grad}
        new = [p for p in with_grad if id(p) not in known]
        missing = len(known - got)
        if new or missing:
            # More: the persistent buffers cannot cover them. Fewer: those parameters
            # would get a zero gradient (AdamW momentum and weight decay still apply)
            # where the v1.3 step leaves grad=None and skips them.
            raise RuntimeError(
                f"bucket {bucket} produced gradients for {len(new)} parameters the "
                f"first bucket did not, and none for {missing} that it did; every "
                "bucket must train the same parameters"
            )

    # ------------------------------------------------------------------ step

    def loss_fn(self, pred: Any, targets: Any) -> Tensor:
        """The base loss, scored over each modality's decode bound when enabled."""
        bounds = self._active_bounds
        if (
            bounds is not None
            and self.truncate_loss_to_decoded
            and isinstance(
                self.base_loss, ModalityPatchDiscriminationMaskedNegativesVec
            )
        ):
            return self.base_loss.compute(
                pred, targets, max_decoded_tokens=bounds.decoded_per_modality
            )
        return super().loss_fn(pred, targets)

    def _step(self, state: _BucketState) -> None:
        """Forward + backward of one bucket batch from its static inputs (captured)."""
        assert self._assembler is not None
        if self._grads:
            torch._foreach_zero_(self._grads)
        bucket = state.bucket
        inputs = state.inputs
        raw = {k[4:]: v for k, v in inputs.items() if k.startswith("raw/")}
        sample = self._assembler(
            raw,
            inputs["col0"],
            inputs["slots"],
            inputs["valid_mt"],
            inputs["present"],
            inputs["timestamps"],
            patch_size=bucket.patch_size,
            grid=bucket.grid,
        )
        self._active_bounds = state.bounds
        attention = (
            sdpa_kernel(self.sdpa_backends, set_priority=True)
            if self.sdpa_backends is not None and self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        try:
            with attention:
                loss, latent, _, _, extra_metrics = self.model_forward(
                    sample,
                    bucket.patch_size,
                    self.token_exit_cfg,
                    location_query_patch_size=bucket.query_patch_size,
                    max_length_of_unmasked_tokens=state.bounds.encoder,
                    max_length_of_decoded_tokens=state.bounds.decoder,
                )
                reg_term = self.compute_regularization(latent)
        finally:
            self._active_bounds = None
        metrics: dict[str, Tensor] = {f"train/{self.total_loss_name}": loss.detach()}
        if reg_term is not None:
            loss = loss + reg_term
            metrics[f"train/{self.regularizer.name}"] = reg_term.detach()  # type: ignore[union-attr]
        for key, value in (extra_metrics or {}).items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, Tensor):
                        metrics[f"{key}/{sub_key}"] = sub_value.detach()
            elif isinstance(value, Tensor):
                metrics[key] = value.detach()
        self._backward(loss, 0)
        values = torch.stack([v.float().reshape(()) for v in metrics.values()])
        if state.out is None:
            state.out = torch.zeros_like(values)
            state.metric_names = list(metrics)
        state.out.copy_(values)

    def train_batch(self, batch: tuple[Any, ...], dry_run: bool = False) -> None:
        """Train one lean batch: copy it into the bucket's inputs, replay the graph."""
        data = batch[1]
        if not isinstance(data, LeanRawBatch):
            raise TypeError(
                f"the lean train module takes LeanDataLoader batches, got {type(data)}"
            )
        if not dry_run:
            self.update_target_encoder()
        self.model.train()
        state = self._state(data.bucket_index)
        for key, tensor in data.tensors().items():
            state.inputs[key].copy_(tensor, non_blocking=True)
        if state.graph is not None:
            state.graph.replay()
        else:
            self._step(state)
        if dry_run:
            return
        assert state.out is not None
        values = state.out.clone()
        for i, name in enumerate(state.metric_names):
            reduce_type = ReduceType.mean if name.startswith("train/") else None
            self.trainer.record_metric(name, values[i], reduce_type)

    def zero_grads(self) -> None:
        """No-op once the gradient buffers are fixed: each step zeroes them itself."""
        if self._grads is None:
            super().zero_grads()

    def run_lean_step(self, batch: LeanBatch) -> Tensor:
        """Train one batch without a Trainer (benchmarks): returns the metric vector."""
        data = batch.data
        self.model.train()
        state = self._state(data.bucket_index)
        for key, tensor in data.tensors().items():
            state.inputs[key].copy_(tensor, non_blocking=True)
        if state.graph is not None:
            state.graph.replay()
        else:
            self._step(state)
        assert state.out is not None
        return state.out.clone()
