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
A bucket with its own ``batch_size`` (fewer rows than the loader's global batch) gets
static inputs and a graph of that many rows; every bucket shares the gradient buffers.
Which bucket a step replays is the loader's (host-side) choice, fixed weights or a
progress-dependent curriculum (``lean.curriculum``); with a curriculum the step also
logs ``lean/curriculum_progress``, ``lean/patch_size``, ``lean/timesteps`` and
``lean/batch_size`` (host values). Buckets may read another compact set than the
loader's main one (``LeanBucket.source``, e.g. 64 px crops for larger grids): their
static inputs have that set's crop width. With such extra sets the step logs the
bucket fields above plus ``lean/pixels``, ``lean/query_patch_size`` and
``lean/extra_source``. With per-row sampling weights on the loader (``row_weights``)
the step logs its rows' mean cropland pixel fraction ``lean/crop_frac`` and the share
of cropland rows ``lean/crop_rows``.

Opt-in two-view mode (``num_views=2``, default off): each sample is masked twice
independently inside the same graph and both views run as one ``2B`` batch (static
shapes), with every v1.3 loss on both views and an optional contrastive term between
them (``view_contrast``: ``"instance"``, v1.2's pooled InfoNCE, or ``"dense"``,
per-location InfoNCE on the location tokens). With one view the step runs exactly the
operations it ran before the option existed.

Opt-in gradient accumulation (the loader's ``grad_accum_steps = k``, default 1;
recipes: ``FR_LEAN_ACCUM``): each step's batch holds ``k`` microbatches of ONE bucket
(the loader draws the bucket once per step), and the step replays that bucket's graph
once per microbatch, so the graphs keep their static per-microbatch shapes and memory.
With ``k > 1`` the captured step does not zero the gradient buffers (the train step
zeroes them eagerly before the first microbatch) and backpropagates ``loss / k``, so the
buffers end up with the gradient of the mean loss over the step's ``k * B`` samples;
the optimizer step (grad norm, clipping, Muon/AdamW) runs once on it, and every count
the Trainer keeps (steps, LR schedule, time budget, samples/s) is per optimizer step.
The logged metrics are the means over the microbatches. This equals one batch of
``k * B`` up to float rounding for every term that is a mean of per-sample terms (tested).
Terms that pool statistics over the batch are taken per microbatch, each with weight
``1/k``, as the v1.3 module's own microbatching does: the patch-discrimination loss
of a modality is a mean over the samples that decode it (v1.3 masking decodes one
multitemporal modality per sample, so these counts differ between microbatches), the
supervision losses are means over the batch's valid pixels and the binary heads'
``pos_weight`` is a batch frequency, the student's Gram distillation relates the
(micro)batch's location tokens (``gram_max_tokens`` of them per microbatch), and the
two-view contrast's negatives are the microbatch's samples. Random draws (masks, band
dropout, pixel offsets) are per microbatch. With ``k = 1`` the step is exactly the one
before the option existed (bitwise on CPU).

Opt-in S2-only encoder dropout (``s2_only_prob = p``, default 0; recipes:
``FR_LEAN_S2ONLY_P``): with probability ``p`` per sample (one with Sentinel-2 data), the
GPU masking gives the online encoder only that sample's Sentinel-2 tokens, as the
S2-only evals (``pastis``, ``m-eurosat``) feed it; Sentinel-1 and Landsat are still
decoded when they draw the decode role (see
:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.token_masks`). The
bucket bounds, shapes and graphs are unchanged. The step then logs
``lean/encoder_s2_only``, the share of its samples whose encoder sees Sentinel-2 and
no other modality. With ``p = 0`` the step is exactly the one before the option existed.

Opt-in season-block time masking (``time_block = k``, default 0; recipes:
``FR_LEAN_TIME_BLOCK``): in the samples masked by whole timesteps, the decoded months are
alternating blocks of ``k`` consecutive months (random phase) instead of a random half,
with the same numbers of encoded and decoded months (see
:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler._time_block_keys`).
Same bounds, shapes and graphs; with ``k = 0`` the step is exactly the one before.

Opt-in denoised Sentinel-1 targets (``target_s1_multilook = k``, default 1; recipes:
``FR_TARGET_S1_MULTILOOK``): the target projection sees Sentinel-1 after a ``k x k``
spatial mean in linear power (multilook; :func:`~olmoearth_pretrain.nn.pixel_targets.multilook_db`),
the online encoder the raw values. With ``k = 1`` the step is exactly the one before.

Opt-in valid-observation targets (``drop_cloudy_targets = "cloud_snow"`` or ``"cloud"``,
default ``"off"``; recipes: ``FR_LEAN_DROP_CLOUDY_TARGETS``): Sentinel-2 and Landsat
decode tokens whose target pixel is flagged cloud (or snow) become
TARGET_ENCODER_ONLY, so they carry no loss and are no negatives; the encoder input is
unchanged (see :meth:`LeanLatentMIMTrainModule._restrict_decode_targets`). Decode counts
only fall, so the bounds, shapes and graphs hold. The step logs
``lean/cloudy_targets/<modality>``, the share of the modality's decode tokens dropped.
With ``"off"`` the step is exactly the one before.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from olmo_core.train.common import ReduceType
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from olmoearth_pretrain.data.lean_loader import LeanBatch, LeanDataLoader, LeanRawBatch
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.pixel_targets import multilook_db
from olmoearth_pretrain.train.lean.buckets import (
    EncodableUnit,
    LeanBucket,
    TokenBounds,
    token_bounds,
)
from olmoearth_pretrain.train.lean.gpu_batch import (
    CLOUD_SNOW_BANDS,
    DEC,
    SENTINEL2,
    TGT,
    GpuBatchAssembler,
    build_layouts,
    normalization_bounds,
)
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec
from olmoearth_pretrain.train.masking import RandomTimeWithDecodeMaskingStrategy
from olmoearth_pretrain.train.time_budget import seconds_since_job_start
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)
from olmoearth_pretrain.train.train_module.train_module import OlmoEarthTrainModule

logger = logging.getLogger(__name__)

VIEW_CONTRASTS = ("none", "instance", "dense")
SENTINEL1 = "sentinel1"
# drop_cloudy_targets: off, or the flags that drop a decode token (cloud_snow: either).
CLOUDY_TARGETS = ("off", "cloud_snow", "cloud")


def info_nce(
    a: Tensor,
    b: Tensor,
    tau: float,
    symmetric: bool = False,
    exclude: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """InfoNCE of the rows of ``a`` against the rows of ``b``, positives on the diagonal.

    As :class:`~olmoearth_pretrain.train.loss.InfoNCELoss` (v1.2's contrastive term,
    with weight 1): L2-normalize, ``logits = a @ b.T``, cross entropy of ``logits / tau``
    with row ``i``'s label ``i`` (``a`` retrieves ``b``).

    Args:
        a: ``[N, D]``.
        b: ``[N, D]``.
        tau: Softmax temperature.
        symmetric: Average with the ``b``-retrieves-``a`` direction.
        exclude: Optional ``[N, N]`` bool: off-diagonal pairs left out of the softmax.

    Returns:
        The loss and the top-1 accuracy of ``a`` retrieving ``b`` (detached).
    """
    a = F.normalize(a, p=2, dim=-1)
    b = F.normalize(b, p=2, dim=-1)
    logits = a @ b.transpose(-2, -1)
    if exclude is not None:
        logits = logits.masked_fill(exclude, float("-inf"))
    labels = torch.arange(len(a), device=a.device)
    loss = F.cross_entropy(logits / tau, labels)
    if symmetric:
        loss = 0.5 * (loss + F.cross_entropy(logits.transpose(-2, -1) / tau, labels))
    top1 = (logits.detach().argmax(-1) == labels).float().mean()
    return loss, top1


def sample_location_pairs(tokens: Tensor, max_locations: int) -> tuple[Tensor, Tensor]:
    """The same random location queries of both views, flattened.

    Args:
        tokens: ``[2B, N, D]``: view A in rows ``[:B]``, view B in ``[B:]``.
        max_locations: Locations ``k`` drawn per sample (uniform, without replacement;
            all ``N`` when ``N <= k``).

    Returns:
        View A's and view B's tokens, each ``[B * k, D]``, sample-major (row
        ``i * k + j`` is location ``j`` of sample ``i``): row ``r`` of one is the
        positive of row ``r`` of the other.
    """
    view_a, view_b = tokens.chunk(2)
    batch, num, dim = view_a.shape
    k = min(num, max_locations)
    if k < num:
        index = torch.rand(batch, num, device=tokens.device).topk(k, dim=-1).indices
        index = index[..., None].expand(batch, k, dim)
        view_a = view_a.gather(1, index)
        view_b = view_b.gather(1, index)
    return view_a.reshape(batch * k, dim), view_b.reshape(batch * k, dim)


def same_sample_pairs(rows: int, per_sample: int, device: torch.device) -> Tensor:
    """``[rows, rows]`` bool: distinct rows of the same sample (``per_sample`` each)."""
    sample = torch.arange(rows, device=device) // per_sample
    same = sample[:, None] == sample[None, :]
    return same & ~torch.eye(rows, dtype=torch.bool, device=device)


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
        num_views: Masked views per sample (1 or 2). With 2, every sample is assembled
            once and masked twice independently (same bucket shape), and both views
            run as one ``2B`` batch in the same captured step: every v1.3 loss is
            computed on the ``2B`` rows (the mean over both views). 1 (default) is the
            unchanged one-view step.
        view_contrast: Contrastive term between the two views (needs ``num_views=2``
            and an AttentionPooler): ``"none"``; ``"instance"``, InfoNCE between the
            views' pooled representations as the v1.2
            :class:`~olmoearth_pretrain.train.train_module.contrastive_latentmim.ContrastiveLatentMIMTrainModule`
            scores them (the encoder's ``project_and_aggregate``: mean over the
            location tokens, then its projection; L2-normalized, view A against view
            B, positives on the diagonal); or ``"dense"``, InfoNCE between the views'
            location tokens (positives: the same sample and location query; negatives:
            every other sampled location of every sample; symmetric).
        contrast_weight: Weight of the contrastive term (v1.2: 0.05).
        contrast_tau: Its softmax temperature (v1.2's InfoNCE default: 0.1).
        dense_max_locations: Dense: location queries drawn per sample (the same ones
            in both views), uniformly without replacement; all when a bucket has
            fewer. The logits are ``(B * k) x (B * k)``.
        dense_tokens: Dense: ``"teacher"`` (the ``pooler_dim`` location tokens the
            decoder and supervision heads read; gradients reach the pooler and
            encoder) or ``"student"`` (the detached low-dim student the evals read; its
            input is detached, so the term trains only the student projection).
        dense_projector: Dense, teacher tokens: score the tokens after the encoder's
            (otherwise unused) ``project_and_aggregate.projection``, a SimCLR-style
            projector without new parameters.
        dense_same_sample_negatives: Dense: other locations of the same sample are
            negatives (False: only other samples' locations are).
        skip_unused_tokens: Exact speed-up (same losses and gradients up to float
            rounding): with each bucket's static token bounds, patch-embed only the
            encoder-visible tokens, project targets only for the decoded tokens (the
            only ones the loss reads), let the v1.3 AttentionPooler read the compacted
            visible tokens, and run the decoder's output projection on decoded tokens
            only.
        supervision_direct: Exact speed-up (same function up to float rounding): the
            supervision heads predict at the target resolution directly instead of
            ``max_patch_size^2`` sub-pixels per location token that are then bilinearly
            resized (``SupervisionHead._direct_prediction``).
        flash_varlen_attention: Exact speed-up (same losses and gradients up to float
            rounding): the encoder's padded self-attention, and with
            ``skip_unused_tokens`` the AttentionPooler's read of the compacted tokens,
            run as flash-attn varlen segments (each sample's valid tokens, then its
            padding; ``attention.padded_varlen_attention``) instead of SDPA with a
            key-padding mask, which takes the slower memory-efficient kernel. Needs
            flash-attn on CUDA (CPU: an equivalent masked reference, for tests).
        graph_owned_grads: Exact speed-up (bitwise the same gradients): instead of
            zeroing persistent gradient buffers and accumulating into them, each step
            starts from ``grad=None``, so the backward writes the gradients directly
            (no zero fill, no add); with CUDA graphs each bucket's graph owns its
            gradient tensors (in the shared pool; ~4 bytes per trained parameter per
            bucket) and a replay points every ``p.grad`` at its graph's. One
            microbatch per step only.
        async_input_copy: Exact speed-up (the same inputs): copy each step's batch to
            its bucket's static inputs on a side CUDA stream, so the host-to-device
            copy overlaps the previous step's kernels instead of running between
            steps; the copy waits for the bucket's previous replay, the replay for the
            copy. CUDA graphs only.
        glue_rewrites: Exact speed-ups of the glue around the blocks (same values up to
            the sign of zeros): with ``skip_unused_tokens``, the encoder and the frozen
            target projection share each band set's resize to the base patch size
            (band dropout applied after it instead of before: it zeroes whole
            channels, which commutes with the per-channel resize), and the decoder
            places its decoded-only outputs with a pad instead of in-place slice
            writes (whose backward copies the gradient twice); the encoder skips its
            ``project_aggregated`` output, which no loss reads (without a view
            contrast).
        compile_glue: Compile the glue around the transformer blocks, with static
            shapes per bucket (``torch.compile(dynamic=False)`` of
            ``_forward_and_losses``), but run the encoder's, the pooler's and the
            decoder's block stacks as opaque calls that keep their own (per-block,
            dynamic) compiled code; the batch assembly and masking and the
            distillation head are compiled too. Every random draw (the masking, band
            dropout, the target pixels, the Gram subset, drop path, the pooler's
            content-query dropout) is left to the same
            code as without it: the same random numbers and the same math, up to float
            rounding (``compile_static_forward`` draws the masks, band dropout and
            target pixels with Inductor's generator instead, and gives unused
            parameters zero gradients). Fuses most of the eager glue as
            ``compile_static_forward`` does; it also compiles per bucket (the glue
            dominates that time), so use a persistent Inductor cache.
        s2_only_prob: S2-only encoder dropout (changes training; default 0, off): the
            probability, per sample with Sentinel-2 data, that the online encoder sees
            only its Sentinel-2 tokens. Sentinel-2 then takes an encode role, and its
            tokens follow the ``random_time_with_decode`` rules; Sentinel-1's and
            Landsat's encoder tokens become TARGET_ENCODER_ONLY (not encoded, not
            decoded), while their decode-role band sets are still decoded (the
            decoder predicts them from Sentinel-2 alone), as are the decode-only maps
            and the supervision targets. Drawn on the GPU with the masks (eager under
            ``compile_glue``). Same token bounds, so the same buckets and graphs.
        time_block: Season-block time masking (changes training; default 0, off): in
            the samples masked by whole timesteps, decode alternating blocks of
            ``time_block`` consecutive months (random phase per sample, clipped at the
            window's ends) instead of a random half of the months, with the same
            numbers of encoded and decoded months
            (:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler._time_block_keys`).
            The phase is one more mask draw on the GPU, after the others (eager under
            ``compile_glue``). Same token bounds, so the same buckets and graphs.
        target_s1_multilook: Denoised Sentinel-1 targets (changes training; default
            1, off): an odd ``k > 1`` gives the target projection Sentinel-1 after a
            ``k x k`` spatial mean (multilook) of the linear backscatter power (the
            data hold normalized dB; :func:`~olmoearth_pretrain.nn.pixel_targets.multilook_db`),
            the crop's edge replicated, same shape. The online encoder, the decoder
            and every other loss see the raw values. With ``glue_rewrites``,
            Sentinel-1 is then not in the encoder/target shared resize.
        drop_cloudy_targets: Valid-observation targets (changes training; default
            ``"off"``): ``"cloud_snow"`` (or ``"cloud"``) turns every Sentinel-2 and
            Landsat DECODER token whose target pixel (the drawn pixel of its cell with
            pixel targets, else the cell's majority) is flagged cloud or snow (cloud
            only) TARGET_ENCODER_ONLY: no loss, not a negative of the patch
            discrimination, the encoder input unchanged. The flags
            (:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.cloud_snow_flags`)
            compare each month with the pixel's other months in the bucket's window:
            deterministic, no random draw. Decode counts only fall, so the same token
            bounds, buckets and graphs.

    Gradient accumulation is set on the loader (``LeanDataLoaderConfig.grad_accum_steps``;
    see the module docstring); with it, ``rank_microbatch_size`` must be the loader's
    ``global_batch_size / grad_accum_steps``.
    """

    cuda_graphs: bool = True
    truncate_loss_to_decoded: bool = True
    graph_warmup_steps: int = 2
    capture_all_buckets_in_pre_train: bool = True
    compile_static_forward: bool = False
    sdpa_backends: list[str] | None = None
    num_views: int = 1
    view_contrast: str = "none"
    contrast_weight: float = 0.05
    contrast_tau: float = 0.1
    dense_max_locations: int = 16
    dense_tokens: str = "teacher"
    dense_projector: bool = True
    dense_same_sample_negatives: bool = True
    skip_unused_tokens: bool = False
    supervision_direct: bool = False
    flash_varlen_attention: bool = False
    graph_owned_grads: bool = False
    async_input_copy: bool = False
    glue_rewrites: bool = False
    compile_glue: bool = False
    s2_only_prob: float = 0.0
    time_block: int = 0
    target_s1_multilook: int = 1
    drop_cloudy_targets: str = "off"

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
    # graph_owned_grads: the gradients the step's backward produced (the graph's own).
    grads: list[Tensor] | None = None
    # async_input_copy: inputs copied (side stream) / last replay done (main stream).
    inputs_ready: Any = None
    replayed: Any = None
    mock_s: float = 0.0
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
        num_views: int = 1,
        view_contrast: str = "none",
        contrast_weight: float = 0.05,
        contrast_tau: float = 0.1,
        dense_max_locations: int = 16,
        dense_tokens: str = "teacher",
        dense_projector: bool = True,
        dense_same_sample_negatives: bool = True,
        skip_unused_tokens: bool = False,
        supervision_direct: bool = False,
        flash_varlen_attention: bool = False,
        graph_owned_grads: bool = False,
        async_input_copy: bool = False,
        glue_rewrites: bool = False,
        compile_glue: bool = False,
        s2_only_prob: float = 0.0,
        time_block: int = 0,
        target_s1_multilook: int = 1,
        drop_cloudy_targets: str = "off",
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
        # Microbatches per optimizer step: the attached loader's grad_accum_steps.
        self.grad_accum_steps = 1
        self._pool: Any = None
        self._active_bounds: TokenBounds | None = None
        self.compile_static_forward = compile_static_forward
        self.sdpa_backends = (
            [getattr(SDPBackend, name) for name in sdpa_backends]
            if sdpa_backends
            else None
        )
        self.skip_unused_tokens = skip_unused_tokens
        if supervision_direct:
            head = self.model.supervision_head
            if head is None:
                raise ValueError("supervision_direct needs supervision heads")
            head.direct_resolution = True
        self.flash_varlen_attention = flash_varlen_attention
        if flash_varlen_attention:
            self._enable_flash_varlen_attention()
        self.graph_owned_grads = graph_owned_grads
        self.async_input_copy = async_input_copy and self.cuda_graphs
        self._copy_stream: Any = None
        self._shared_resize: dict[Any, Tensor] | None = None
        if not 0.0 <= s2_only_prob <= 1.0:
            raise ValueError(f"s2_only_prob must be in [0, 1], got {s2_only_prob}")
        self.s2_only_prob = float(s2_only_prob)
        if time_block < 0:
            raise ValueError(f"time_block must be >= 0, got {time_block}")
        self.time_block = int(time_block)
        if target_s1_multilook < 1 or target_s1_multilook % 2 == 0:
            raise ValueError(
                f"target_s1_multilook must be odd and >= 1, got {target_s1_multilook}"
            )
        self.target_s1_multilook = int(target_s1_multilook)
        self._s1_db_bounds: tuple[Tensor, Tensor] | None = None
        # The loss's statistics of the step being traced/run (see loss_fn).
        self._loss_stats: dict[str, Tensor] | None = None
        if self.target_s1_multilook > 1:
            lo, hi = normalization_bounds(SENTINEL1)
            self._s1_db_bounds = (
                torch.tensor(lo, dtype=torch.float32, device=self.device),
                torch.tensor(hi, dtype=torch.float32, device=self.device),
            )
        if drop_cloudy_targets not in CLOUDY_TARGETS:
            raise ValueError(
                f"drop_cloudy_targets must be one of {CLOUDY_TARGETS}, got "
                f"{drop_cloudy_targets!r}"
            )
        self.drop_cloudy_targets = drop_cloudy_targets
        self._init_views(
            num_views,
            view_contrast,
            contrast_weight,
            contrast_tau,
            dense_max_locations,
            dense_tokens,
            dense_projector,
            dense_same_sample_negatives,
        )
        if glue_rewrites:
            self._enable_glue_rewrites()
        self.compile_glue = compile_glue
        if compile_glue:
            if compile_static_forward or self.compile_model_forward:
                raise ValueError(
                    "compile_glue replaces compile_static_forward and "
                    "compile_model_forward; set one"
                )
            self._enable_compile_glue()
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

    def _enable_compile_glue(self) -> None:
        """``compile_glue``: opaque block stacks and eager draws, then compile the rest."""
        opaque = 0
        for module in self.model.modules():
            for name in ("_apply_blocks", "_apply_layers"):
                method = getattr(module, name, None)
                if method is not None and callable(method):
                    # An instance attribute: the compiled caller graph-breaks around
                    # it, and the blocks inside run their own compiled code.
                    setattr(module, name, torch._dynamo.disable(method))
                    opaque += 1
        if opaque == 0:
            raise ValueError(
                "compile_glue: the model has no block stacks to keep opaque"
            )
        # The pixel targets' random pixels, drawn by eager code as without it.
        self._draw_pixel_offsets = torch._dynamo.disable(  # type: ignore[method-assign]
            self._draw_pixel_offsets
        )
        # The pooler's content-query dropout (AttentionPoolerConfig.content_query).
        pooler = getattr(self.model.encoder, "attention_pooler", None)
        content_query = getattr(pooler, "content_query", None)
        if content_query is not None:
            content_query._draw_keep = torch._dynamo.disable(content_query._draw_keep)
        embeddings = getattr(self.model.encoder, "patch_embeddings", None)
        if embeddings is not None and hasattr(embeddings, "_draw_band_dropout_masks"):
            embeddings.separate_band_dropout_draws = True
            embeddings._draw_band_dropout_masks = torch._dynamo.disable(
                embeddings._draw_band_dropout_masks
            )
        # The distillation head (after _forward_and_losses): compiled, its Gram token
        # subset drawn by eager code.
        head = self.model.location_token_distillation_head
        if head is not None and hasattr(head, "_draw_gram_index"):
            head._draw_gram_index = torch._dynamo.disable(head._draw_gram_index)
            head.forward = torch.compile(head.forward, dynamic=False)
        # One graph per bucket and per code object, as compile_static_forward.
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

    def _enable_glue_rewrites(self) -> None:
        """Turn on the exact glue rewrites (see the config)."""
        shared: dict[Any, Tensor] = {}
        for module in (self.model.encoder, self.model.target_encoder):
            embeddings = getattr(module, "patch_embeddings", None)
            if embeddings is not None and hasattr(embeddings, "shared_resize"):
                embeddings.shared_resize = shared
        self._shared_resize = shared
        if self.target_s1_multilook > 1:
            # The target projection embeds the multilooked Sentinel-1, not the
            # encoder's: its resize is its own.
            target = getattr(self.model.target_encoder, "patch_embeddings", None)
            if target is not None and hasattr(target, "unshared_resize_modalities"):
                target.unshared_resize_modalities = frozenset({SENTINEL1})
        decoder = self.model.decoder
        if hasattr(decoder, "pad_combine"):
            decoder.pad_combine = True
        if hasattr(self.model.encoder, "skip_project_aggregated") and (
            self.view_contrast == "none"
        ):
            self.model.encoder.skip_project_aggregated = True

    def _enable_flash_varlen_attention(self) -> None:
        """Turn on the encoder's padded varlen attention (see the config)."""
        from olmoearth_pretrain.nn import attention

        encoder = self.model.encoder
        if not hasattr(encoder, "padded_varlen_attn"):
            raise ValueError(
                f"flash_varlen_attention: {type(encoder).__name__} has no padded "
                "varlen attention"
            )
        if self.device.type == "cuda" and attention.flash_attn is None:
            raise ValueError("flash_varlen_attention needs flash-attn installed")
        encoder.padded_varlen_attn = True

    def _init_views(
        self,
        num_views: int,
        view_contrast: str,
        contrast_weight: float,
        contrast_tau: float,
        dense_max_locations: int,
        dense_tokens: str,
        dense_projector: bool,
        dense_same_sample_negatives: bool,
    ) -> None:
        """Check and store the two-view settings."""
        if num_views not in (1, 2):
            raise ValueError(f"num_views must be 1 or 2, got {num_views}")
        if view_contrast not in VIEW_CONTRASTS:
            raise ValueError(
                f"view_contrast must be one of {VIEW_CONTRASTS}, got {view_contrast!r}"
            )
        if dense_tokens not in ("teacher", "student"):
            raise ValueError(
                f"dense_tokens must be 'teacher' or 'student', got {dense_tokens!r}"
            )
        self.num_views = num_views
        self.view_contrast = view_contrast
        self.contrast_weight = contrast_weight
        self.contrast_tau = contrast_tau
        self.dense_max_locations = dense_max_locations
        self.dense_tokens = dense_tokens
        self.dense_projector = dense_projector
        self.dense_same_sample_negatives = dense_same_sample_negatives
        if view_contrast == "none":
            return
        if num_views != 2:
            raise ValueError(f"view_contrast={view_contrast!r} needs num_views=2")
        if contrast_tau <= 0 or dense_max_locations < 1:
            raise ValueError("contrast_tau must be > 0 and dense_max_locations >= 1")
        pooler = getattr(self.model.encoder, "attention_pooler", None)
        if pooler is None:
            raise ValueError("the view contrast reads the AttentionPooler's tokens")
        if view_contrast == "dense" and dense_tokens == "student":
            if pooler.student is None:
                raise ValueError("dense_tokens='student' needs a pooler student")
            if dense_projector:
                raise ValueError(
                    "dense_projector applies to the teacher tokens (it is pooler_dim "
                    "wide); set it False with dense_tokens='student'"
                )
        # _forward_and_losses returns the location tokens even without a distillation
        # head.
        self._wants_location_tokens = True

    def on_attach(self) -> None:
        """Run the base checks, then set up the GPU assembly from the lean loader."""
        super().on_attach()
        loader = self.trainer.data_loader
        if isinstance(loader, LeanDataLoader):
            self.attach_lean_loader(loader)

    def attach_lean_loader(self, loader: LeanDataLoader) -> None:
        """Build the GPU batch assembler and the per-bucket token bounds."""
        self._set_grad_accum_steps(loader)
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
            encoder_subset_prob=self.s2_only_prob,
            encoder_subset=(SENTINEL2,),
            time_block=self.time_block,
        ).to(self.device)
        if self.compile_static_forward:
            assembler.compile(dynamic=False)
        elif self.compile_model_forward:
            assembler.compile(dynamic=True)
        elif self.compile_glue:
            # Static per bucket, the mask draws left to eager code (same numbers).
            assembler._draw_mask_randoms = torch._dynamo.disable(  # type: ignore[method-assign]
                assembler._draw_mask_randoms
            )
            assembler.compile(dynamic=False)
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

    def _set_grad_accum_steps(self, loader: LeanDataLoader) -> None:
        """Take the loader's microbatches per step (fixed once a step is captured)."""
        k = loader.grad_accum_steps
        if k > 1 and self.graph_owned_grads:
            raise ValueError("graph_owned_grads supports one microbatch per step only")
        if self._states and k != self.grad_accum_steps:
            raise RuntimeError(
                f"the bucket steps were built for {self.grad_accum_steps} microbatches "
                f"per step; the new loader has {k}"
            )
        if k > 1 and self.rank_microbatch_size != loader.microbatch_size:
            # The lean module ignores rank_microbatch_size otherwise; with accumulation
            # a mismatch means the batch sizes were not set as intended.
            raise ValueError(
                f"grad_accum_steps={k}: the loader's global_batch_size "
                f"({loader.global_batch_size}) is the samples per optimizer step, so "
                f"each microbatch has {loader.microbatch_size}, but "
                f"rank_microbatch_size is {self.rank_microbatch_size}; set "
                f"global_batch_size = {k} x rank_microbatch_size"
            )
        self.grad_accum_steps = k
        if k > 1:
            logger.info(
                f"lean: gradient accumulation, {k} microbatches of "
                f"{loader.microbatch_size} samples per optimizer step "
                f"({loader.global_batch_size} samples)"
            )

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
        pending = [i for i in range(len(self._loader.buckets)) if i not in self._states]
        # The mock batches (the same values) are built in background threads while
        # the first bucket compiles.
        self._loader.prefetch_mock_batches(pending)
        for i in pending:
            self._states[i] = self._warm_up(i)
        warmed = time.monotonic()
        if self.cuda_graphs:
            torch.cuda.empty_cache()
            for state in self._states.values():
                if state.graph is None:
                    self._capture(state)
        report = {
            str(state.bucket): {
                "mock_s": state.mock_s,
                "warmup_s": state.warmup_s,
                "capture_s": state.capture_s,
            }
            for state in self._states.values()
        }
        states = list(self._states.values())
        since = seconds_since_job_start()
        logger.info(
            f"lean: prepared {len(report)} buckets in {time.monotonic() - start:.0f}s "
            f"(warm-ups {warmed - start:.0f}s, the first bucket's "
            f"{states[0].warmup_s if states else 0.0:.0f}s; waiting for mock batches "
            f"{sum(st.mock_s for st in states):.1f}s; captures "
            f"{sum(st.capture_s for st in states):.1f}s); RAM "
            f"{self._loader.dataset.ram_fraction():.0%} loaded"
            + ("" if since is None else f"; {since:.0f} s after job start")
            + f": {report}"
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
        mock_start = time.monotonic()
        template = self._loader.get_mock_batch(bucket_index)
        mock_s = time.monotonic() - mock_start
        inputs = {
            k: v.to(self.device, non_blocking=True).clone()
            for k, v in template.data.tensors().items()
        }
        state = _BucketState(
            bucket=bucket, bounds=self.bounds_for(bucket), inputs=inputs, mock_s=mock_s
        )
        logger.info(
            f"lean: bucket {bucket} bounds {state.bounds} (mock batch {mock_s:.1f}s, "
            f"inputs {time.monotonic() - mock_start - mock_s:.1f}s)"
        )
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
            # may be views into buffers allocated on the side stream). With
            # graph_owned_grads every step makes its own (the list only records them).
            if not self.graph_owned_grads:
                for p in with_grad:
                    p.grad = torch.zeros_like(p, memory_format=torch.contiguous_format)
            self._grad_params = with_grad
            # graph_owned_grads: no persistent buffers (an empty list keeps zero_grads
            # a no-op without holding the warm-up's gradients).
            self._grads = (
                [] if self.graph_owned_grads else [p.grad for p in with_grad]  # type: ignore[misc]
            )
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

    def _unused_token_skips(
        self, batch: MaskedOlmoEarthSample, patch_size: int
    ) -> tuple[dict[str, int] | None, dict[str, tuple[Tensor, int]] | None, bool]:
        """``skip_unused_tokens``: the active bucket's static bounds (see the config)."""
        bounds = self._active_bounds
        if not self.skip_unused_tokens or bounds is None:
            return None, None, False
        only_decode = set(getattr(self.masking_strategy, "only_decode_modalities", []))
        embeddings = self.model.encoder.patch_embeddings
        target_select: dict[str, tuple[Tensor, int]] = {}
        for name in bounds.encoded_per_bandset:
            if name in only_decode or getattr(batch, name, None) is None:
                continue
            mask = getattr(batch, batch.get_masked_modality_name(name))
            target_select[name] = (
                embeddings.token_mask(mask, name, patch_size)
                == MaskValue.DECODER.value,
                bounds.decoded_per_modality[name],
            )
        encoder_select = {
            name: bound
            for name, bound in bounds.encoded_per_bandset.items()
            if name not in only_decode
        }
        return encoder_select, target_select, True

    def _target_input(self, batch: MaskedOlmoEarthSample) -> MaskedOlmoEarthSample:
        """The base target input; with ``target_s1_multilook``, its S1 multilooked."""
        target = super()._target_input(batch)
        s1 = getattr(target, SENTINEL1, None)
        if self._s1_db_bounds is None or s1 is None:
            return target
        lo, hi = self._s1_db_bounds
        with torch.autocast(self.device.type, enabled=False):
            s1 = multilook_db(s1, self.target_s1_multilook, lo, hi)
        # Not _replace: torch.compile (Dynamo) cannot trace NamedTuple._replace.
        return type(target)(**{**target._asdict(), SENTINEL1: s1})

    def _restrict_decode_targets(
        self,
        batch: MaskedOlmoEarthSample,
        pixel_offsets: Tensor | None,
        patch_size: int,
    ) -> tuple[MaskedOlmoEarthSample, dict[str, Any] | None]:
        """``drop_cloudy_targets``: flagged S2/Landsat decode tokens become target-only.

        Per optical modality in the batch, the cloud (and snow) flag of each token
        cell's target pixel and month (:meth:`_target_pixel_flags`); its DECODER
        tokens with a flag become TARGET_ENCODER_ONLY (static shapes, no host sync, no
        random draw). Returns the batch with those masks and, per modality, the share
        of its decode tokens dropped. Off: the batch itself and None.
        """
        if self.drop_cloudy_targets == "off":
            return batch, None
        snow = self.drop_cloudy_targets == "cloud_snow"
        updates: dict[str, Tensor] = {}
        dropped: dict[str, Tensor] = {}
        for name in CLOUD_SNOW_BANDS:
            x = getattr(batch, name, None)
            if x is None:
                continue
            mask_name = batch.get_masked_modality_name(name)
            mask = getattr(batch, mask_name)
            flags = self._target_pixel_flags(name, x, pixel_offsets, patch_size, snow)
            # The pixel masks are constant over each patch (GpuBatchAssembler.forward).
            token = mask[:, ::patch_size, ::patch_size]  # [B, h, w, T, band sets]
            decode = token == DEC
            drop = decode & flags[..., None]
            token = torch.where(drop, TGT, token)
            b, h, w, t, nb = token.shape
            updates[mask_name] = (
                token[:, :, None, :, None]
                .expand(b, h, patch_size, w, patch_size, t, nb)
                .reshape(b, h * patch_size, w * patch_size, t, nb)
            )
            dropped[name] = drop.sum() / decode.sum().clamp(min=1)
        # Not _replace: torch.compile (Dynamo) cannot trace NamedTuple._replace.
        batch = type(batch)(**{**batch._asdict(), **updates})
        return batch, {"lean/cloudy_targets": dropped}

    def _target_pixel_flags(
        self,
        name: str,
        x: Tensor,
        pixel_offsets: Tensor | None,
        patch_size: int,
        snow: bool,
    ) -> Tensor:
        """``[B, h, w, T]`` cloud/snow flags of each token cell's target, per month.

        With pixel targets the drawn pixel's; at patch size 1 the cell's pixel;
        otherwise (patch targets) whether at least half the patch's pixels are flagged.
        """
        assert self._assembler is not None
        if pixel_offsets is not None:
            b, h, w, _ = pixel_offsets.shape
            device = pixel_offsets.device
            rows = (
                torch.arange(h, device=device).view(1, h, 1) * patch_size
                + pixel_offsets[..., 0]
            )
            cols = (
                torch.arange(w, device=device).view(1, 1, w) * patch_size
                + pixel_offsets[..., 1]
            )
            cell = x[torch.arange(b, device=device).view(b, 1, 1), rows, cols]
            return self._assembler.cloud_snow_flags(name, cell, snow)
        flags = self._assembler.cloud_snow_flags(name, x, snow)
        if patch_size == 1:
            return flags
        b, height, width, t = flags.shape
        cells = flags.view(
            b, height // patch_size, patch_size, width // patch_size, patch_size, t
        )
        return cells.float().mean((2, 4)) >= 0.5

    def loss_fn(self, pred: Any, targets: Any) -> Tensor:
        """The base loss, scored over each modality's decode bound when enabled.

        With the loss's same-month false-negative masking (``same_month_threshold``),
        its statistics are kept for the step's metrics (:meth:`_step`).
        """
        bounds = self._active_bounds
        if isinstance(self.base_loss, ModalityPatchDiscriminationMaskedNegativesVec):
            stats: dict[str, Tensor] | None = (
                {} if self.base_loss.same_month_threshold is not None else None
            )
            max_decoded = (
                bounds.decoded_per_modality
                if bounds is not None and self.truncate_loss_to_decoded
                else None
            )
            loss = self.base_loss.compute(
                pred, targets, max_decoded_tokens=max_decoded, stats=stats
            )
            if stats:
                self._loss_stats = stats
            return loss
        return super().loss_fn(pred, targets)

    def _step(self, state: _BucketState) -> None:
        """Forward + backward of one bucket batch from its static inputs (captured).

        One microbatch per step: zeroes the gradient buffers first. With gradient
        accumulation it adds the gradient of ``loss / grad_accum_steps`` to them (the
        train step zeroes them before the first microbatch).
        """
        assert self._assembler is not None
        if self._shared_resize is not None:
            # Shared within one step only.
            self._shared_resize.clear()
        if self.graph_owned_grads:
            # The backward writes fresh gradients (no zero fill, no accumulate).
            for p in self._grad_params or []:
                p.grad = None
        elif self._grads and self.grad_accum_steps == 1:
            torch._foreach_zero_(self._grads)
        bucket = state.bucket
        inputs = state.inputs
        raw = {k[4:]: v for k, v in inputs.items() if k.startswith("raw/")}
        # One view: the call (and so the compiled assembly) exactly as before views.
        views = {"num_views": self.num_views} if self.num_views > 1 else {}
        sample = self._assembler(
            raw,
            inputs["col0"],
            inputs["slots"],
            inputs["valid_mt"],
            inputs["present"],
            inputs["timestamps"],
            patch_size=bucket.patch_size,
            grid=bucket.grid,
            **views,
        )
        s2_only = (
            self._encoder_s2_only_fraction(sample) if self.s2_only_prob > 0 else None
        )
        self._active_bounds = state.bounds
        attention = (
            sdpa_kernel(self.sdpa_backends, set_priority=True)
            if self.sdpa_backends is not None and self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        contrast: tuple[Tensor, Tensor] | None = None
        try:
            with attention:
                if self.num_views == 1:
                    loss, latent, _, _, extra_metrics = self.model_forward(
                        sample,
                        bucket.patch_size,
                        self.token_exit_cfg,
                        location_query_patch_size=bucket.query_patch_size,
                        max_length_of_unmasked_tokens=state.bounds.encoder,
                        max_length_of_decoded_tokens=state.bounds.decoder,
                    )
                else:
                    loss, latent, extra_metrics, contrast = self._views_forward(
                        sample, state
                    )
                reg_term = self.compute_regularization(latent)
        finally:
            self._active_bounds = None
        metrics: dict[str, Tensor] = {f"train/{self.total_loss_name}": loss.detach()}
        if reg_term is not None:
            loss = loss + reg_term
            metrics[f"train/{self.regularizer.name}"] = reg_term.detach()  # type: ignore[union-attr]
        if contrast is not None:
            # Logged unweighted (the InfoNCE value), plus its top-1 retrieval accuracy.
            contrast_loss, contrast_top1 = contrast
            loss = loss + self.contrast_weight * contrast_loss
            metrics[f"train/contrast_{self.view_contrast}"] = contrast_loss.detach()
            metrics[f"contrast/{self.view_contrast}_top1"] = contrast_top1
        for key, value in (extra_metrics or {}).items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, Tensor):
                        metrics[f"{key}/{sub_key}"] = sub_value.detach()
            elif isinstance(value, Tensor):
                metrics[key] = value.detach()
        if s2_only is not None:
            metrics["lean/encoder_s2_only"] = s2_only
        loss_stats, self._loss_stats = self._loss_stats, None
        for key, value in (loss_stats or {}).items():
            metrics[key] = value.detach()
        if self.grad_accum_steps > 1:
            # The mean over the step's microbatches (metrics stay per microbatch).
            loss = loss / self.grad_accum_steps
        self._backward(loss, 0)
        if self._shared_resize is not None:
            self._shared_resize.clear()
        if self.graph_owned_grads and self._grad_params is not None:
            grads = [p.grad for p in self._grad_params]
            if any(g is None for g in grads):
                raise RuntimeError(
                    f"bucket {bucket}: a parameter of the first bucket got no gradient"
                )
            # Kept only from the capture (the graph's own tensors): eager steps'
            # gradients are p.grad until the next step and must not stay alive.
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                state.grads = grads  # type: ignore[assignment]
        values = torch.stack([v.float().reshape(()) for v in metrics.values()])
        if state.out is None:
            state.out = torch.zeros_like(values)
            state.metric_names = list(metrics)
        state.out.copy_(values)

    def _encoder_s2_only_fraction(self, sample: MaskedOlmoEarthSample) -> Tensor:
        """Share of the samples whose online encoder sees S2 and no other modality."""

        def encoded(name: str) -> Tensor:
            """[B] whether any of the modality's tokens is ONLINE_ENCODER."""
            mask = getattr(sample, MaskedOlmoEarthSample.get_masked_modality_name(name))
            return (mask == MaskValue.ONLINE_ENCODER.value).flatten(1).any(1)

        only = encoded(SENTINEL2)
        for unit in self._encodable:
            if unit.modality != SENTINEL2 and unit.bandset == 0:
                only = only & ~encoded(unit.modality)
        return only.float().mean()

    def _views_forward(
        self, sample: MaskedOlmoEarthSample, state: _BucketState
    ) -> tuple[
        Tensor, TokensAndMasks, dict[str, Any] | None, tuple[Tensor, Tensor] | None
    ]:
        """Forward and v1.3 losses of the stacked views, plus the view contrast.

        :meth:`model_forward` on the ``2B`` rows, split to keep the location tokens.
        Returns the loss, the encoder output, the extra metrics and the unweighted
        contrastive loss with its top-1 accuracy (None without a view contrast).
        """
        bucket = state.bucket
        loss, latent, _, _, extra_metrics, location_tokens = self._forward_and_losses(
            sample,
            bucket.patch_size,
            self.token_exit_cfg,
            location_query_patch_size=bucket.query_patch_size,
            max_length_of_unmasked_tokens=state.bounds.encoder,
            max_length_of_decoded_tokens=state.bounds.decoder,
        )
        loss, extra_metrics = self._location_token_losses(
            loss,
            extra_metrics,
            location_tokens,
            sample,
            bucket.patch_size,
            bucket.query_patch_size,
        )
        if self.view_contrast == "none":
            return loss, latent, extra_metrics, None
        assert location_tokens is not None
        teacher, student = location_tokens
        return loss, latent, extra_metrics, self._view_contrast_loss(teacher, student)

    def _view_contrast_loss(
        self, teacher: Tensor, student: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """InfoNCE between the two views (rows ``[:B]`` and ``[B:]``); see the config.

        Args:
            teacher: ``[2B, N, pooler_dim]`` location tokens of both views.
            student: ``[2B, N, d]`` detached student tokens, or None.

        Returns:
            The unweighted loss and the top-1 accuracy of view A retrieving view B.
        """
        device_type = torch.device(self.device).type
        encoder = self.model.encoder
        # The projections run under the model's autocast (as inside the encoder), the
        # scores in fp32 (as the v1.3 losses).
        autocast = torch.autocast(
            device_type,
            dtype=self.autocast_precision,
            enabled=self.autocast_precision is not None,
        )
        if self.view_contrast == "instance":
            # The encoder's own contrastive head on the location tokens: what its
            # project_aggregated output (v1.2's pooled_a / pooled_b) holds.
            with autocast:
                pooled = encoder.project_and_aggregate(teacher)
            with torch.autocast(device_type, enabled=False):
                pooled_a, pooled_b = pooled.float().chunk(2)
                return info_nce(pooled_a, pooled_b, self.contrast_tau)
        tokens = teacher if self.dense_tokens == "teacher" else student
        assert tokens is not None
        view_a, view_b = sample_location_pairs(tokens, self.dense_max_locations)
        if self.dense_projector:
            with autocast:
                projected = encoder.project_and_aggregate.projection(
                    torch.cat([view_a, view_b])
                )
            view_a, view_b = projected.chunk(2)
        exclude = None
        if not self.dense_same_sample_negatives:
            per_sample = view_a.shape[0] // (tokens.shape[0] // 2)
            exclude = same_sample_pairs(view_a.shape[0], per_sample, tokens.device)
        with torch.autocast(device_type, enabled=False):
            return info_nce(
                view_a.float(),
                view_b.float(),
                self.contrast_tau,
                symmetric=True,
                exclude=exclude,
            )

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
        state, values = self._run_batch(data, dry_run)
        if dry_run:
            return
        assert values is not None
        for i, name in enumerate(state.metric_names):
            reduce_type = ReduceType.mean if name.startswith("train/") else None
            self.trainer.record_metric(name, values[i], reduce_type)
        loader = self._loader
        if loader is not None and loader.dataset.loading:
            # Background RAM load still running: its progress (host value).
            self.trainer.record_metric(
                "lean/ram_loaded", float(loader.dataset.ram_fraction())
            )
        local_frac = None if loader is None else loader.local_cache_fraction()
        if local_frac is not None:
            # Local copies on: share of the bytes read from local disk (host value).
            self.trainer.record_metric("lean/local_cache_frac", local_frac)
        if data.crop_frac is not None:
            # Row weights on: the step's rows' cropland fraction (host values).
            self.trainer.record_metric("lean/crop_frac", data.crop_frac)
            if data.crop_rows is not None:
                self.trainer.record_metric("lean/crop_rows", data.crop_rows)
        if data.curriculum_progress is not None or (
            loader is not None and loader.extra_sources
        ):
            # Host values the loader already has: what the bucket curriculum drew (and,
            # with extra sources, the step's crop extent and source).
            bucket = data.bucket
            bucket_values: list[tuple[str, float]] = [
                ("lean/patch_size", bucket.patch_size),
                ("lean/timesteps", bucket.timesteps),
                ("lean/batch_size", data.batch_size),
            ]
            if data.curriculum_progress is not None:
                bucket_values.insert(
                    0, ("lean/curriculum_progress", data.curriculum_progress)
                )
            if loader is not None and loader.extra_sources:
                bucket_values += [
                    ("lean/pixels", bucket.pixels),
                    ("lean/query_patch_size", bucket.query_patch_size),
                    ("lean/extra_source", float(bucket.source is not None)),
                ]
            for name, value in bucket_values:
                self.trainer.record_metric(name, float(value))

    def zero_grads(self) -> None:
        """No-op once the gradient buffers are fixed: each step zeroes them itself."""
        if self._grads is None:
            super().zero_grads()

    def run_lean_step(self, batch: LeanBatch) -> Tensor:
        """Train one batch without a Trainer (benchmarks): returns the metric vector."""
        self.model.train()
        _, values = self._run_batch(batch.data)
        assert values is not None
        return values

    def _replay(self, state: _BucketState, tensors: dict[str, Tensor]) -> None:
        """Copy one microbatch into the bucket's static inputs and run its step."""
        if self.async_input_copy and state.graph is not None:
            self._copy_inputs_async(state, tensors)
        else:
            for key, tensor in tensors.items():
                state.inputs[key].copy_(tensor, non_blocking=True)
        if state.graph is not None:
            state.graph.replay()
            if self.async_input_copy:
                state.replayed.record(torch.cuda.current_stream(self.device))
            if self.graph_owned_grads:
                assert self._grad_params is not None and state.grads is not None
                for p, g in zip(self._grad_params, state.grads):
                    p.grad = g
        else:
            self._step(state)

    def _copy_inputs_async(
        self, state: _BucketState, tensors: dict[str, Tensor]
    ) -> None:
        """``async_input_copy``: the host-to-device copy on a side stream.

        It waits for the bucket's previous replay (which reads the same static inputs);
        the current stream waits for it before the replay.
        """
        main = torch.cuda.current_stream(self.device)
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=self.device)
        if state.inputs_ready is None:
            state.inputs_ready = torch.cuda.Event()
            state.replayed = torch.cuda.Event()
            # The inputs were last written on the current stream (capture).
            state.replayed.record(main)
        copy = self._copy_stream
        copy.wait_event(state.replayed)
        with torch.cuda.stream(copy):
            for key, tensor in tensors.items():
                state.inputs[key].copy_(tensor, non_blocking=True)
            state.inputs_ready.record(copy)
        main.wait_event(state.inputs_ready)

    def _run_batch(
        self, data: LeanRawBatch, dry_run: bool = False
    ) -> tuple[_BucketState, Tensor | None]:
        """Forward + backward of a step's batch; its metric vector (None on a dry run).

        One microbatch per step: one replay, as before accumulation existed. With
        ``grad_accum_steps = k``: zero the gradient buffers, then one replay per
        microbatch (each adds its ``1/k``-scaled gradients); the metrics are the means
        over the microbatches. A dry run (the Trainer's mock batch, one microbatch)
        may hold fewer microbatches.
        """
        k = self.grad_accum_steps
        if data.num_microbatches != k and not (dry_run and k > 1):
            raise ValueError(
                f"the batch holds {data.num_microbatches} microbatches, the train module "
                f"steps {k} per optimizer step"
            )
        state = self._state(data.bucket_index)
        if k == 1:
            self._replay(state, data.tensors())
            if dry_run:
                return state, None
            assert state.out is not None
            return state, state.out.clone()
        assert self._grads is not None
        torch._foreach_zero_(self._grads)
        total: Tensor | None = None
        for tensors in data.microbatches():
            self._replay(state, tensors)
            if dry_run:
                continue
            assert state.out is not None
            total = state.out.clone() if total is None else total.add_(state.out)
        if total is not None:
            total.div_(data.num_microbatches)
        return state, total
