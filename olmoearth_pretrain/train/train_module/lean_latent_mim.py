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
of cropland rows ``lean/crop_rows`` (the ``rarecrop`` scheme: ``lean/rare_frac``, the
rare-crop pixel fraction, and ``lean/rare_rows``, the share of upweighted rows).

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

Opt-in full-sensor encode buckets (``LeanBucket.all_sensors``, default False; recipes:
``FR_LEAN_BUCKETS=v13_like_wide2_all3``): such a bucket's samples encode every present
encodable band set (S2, S1 and Landsat together) at half the months and decode every
band set at the other half (see
:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.token_masks`); its
static bounds have room for that (:func:`~olmoearth_pretrain.train.lean.buckets.token_bounds`).
With such buckets the step logs ``lean/all_sensors`` (whether it is one, a host value).
Other buckets' steps are exactly the ones before the option.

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

Opt-in decoding of unused tokens ("encode once, decode more"; ``decode_unused = f``,
default 0; recipes: ``FR_LEAN_DECODE_UNUSED`` / ``FR_LEAN_DECODE_UNUSED_KIND``): a fraction
``f`` of the valid TARGET_ENCODER_ONLY tokens of the encodable band sets (S2 / S1 /
Landsat) also become DECODER targets of the same encoder pass: the encoded sensors at
the hidden timesteps (``temporal``), the decoded sensor at the encoded timesteps
(``cross``) or both (see
:meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.token_masks`). The
decoder's cross-attention-only blocks predict each query from the encoder tokens alone,
so this is the union of several subset passes. The bucket bounds grow by the added
tokens (static shapes, new graphs). The cloudy-target drop applies to the added tokens
too. The step logs ``pd_kind/loss_<kind>`` (the mean per-token patch-discrimination loss
of the decoded S2/S1/Landsat tokens of each kind: ``orig``, the masking's own, and the
added ``temporal`` / ``cross`` ones) and ``pd_kind/tokens_<kind>`` (their number per
sample). Opt-in partial map decoding (``map_decode_frac = g``, default 1; recipes:
``FR_LEAN_MAP_DECODE_FRAC``): each decode-only map decodes a random ``ceil(g * n)`` of
its ``n`` valid tokens, a cost offset (the supervision heads read the map pixels, not
the masks, so they are unchanged). With ``f = 0`` and ``g = 1`` the step is exactly the
one before the options.

The self-snapshot deep target (``self_target_at``, ``FR_SELF_TARGET_AT``), recorded as no
gain, was removed in the code-review cleanup (its code: git tag ``fr-pre-cleanup``).

Opt-in nonlinear-phenology target (``pheno_target``, default off; recipes:
``FR_PHENO_TARGET``; :mod:`~olmoearth_pretrain.train.lean.phenology`): the batch also
carries every stored slot's validity and calendar month (the loader's
``timeline_inputs``), and the step computes, from each sample's own stored inputs, 100
phenology descriptors of every pixel over its WHOLE stored timeline (monthly NDVI /
red-edge / NDMI / SWIR ratio / S1 curves by calendar month, green-up / peak / harvest
timing, amplitude, ...; clouds and missing months masked), standardized with training
statistics and averaged over each location query's pixels. The model's zero-initialized
``pheno_head`` maps each location token (the AttentionPooler's output, from the
encoder-visible tokens only) to them; the masked mean squared error, weighted
``pheno_weight``, is added to the v1.3 losses. Static shapes, no host sync, no random
draw (compiled with the glue under ``compile_glue``). The logged ``train/<total loss>``
stays the v1.3 losses; the term is logged unweighted as ``pheno/loss`` (with per-group
``pheno/loss_<group>`` and ``pheno/valid_frac``). The head is training-only: a model
rebuilt without it (final evals) loads the checkpoint. With the option off the step is
exactly the one before it existed.

Opt-in OSM land-use supervision (``osm_landuse``, default off; recipes:
``FR_OSM_LANDUSE``; :mod:`~olmoearth_pretrain.train.lean.osm_landuse`,
``research/eurolu_feasibility.md``): the loader's sources carry the ``osm_landuse`` side
layer (bit flags of OSM vineyard / orchard / olive / greenhouse / nursery / allotment /
farmland / meadow polygons, rasterized onto each row's window, and each row's validity:
False within 5 km of France and over the PASTIS tiles), and the step turns it into each
location cell's share of each class (``osm_landuse_classes``) with a per-cell weight
(``osm_landuse_neg``: ``all`` rows' cells, or only their OSM-mapped share). The model's
zero-initialized ``landuse_head`` maps each location token to per-class logits; the
cell-weighted binary cross-entropy with per-class batch ``pos_weight`` (as the v1.3 binary
heads), weighted ``osm_landuse_weight``, is added to the v1.3 losses. Static shapes, no
host sync, no random draw. The logged ``train/<total loss>`` stays the v1.3 losses; the
term is logged unweighted as ``osmlu/loss``, with ``osmlu/loss_<class>``,
``osmlu/pos_frac_<class>`` (the batch's weighted positive share), ``osmlu/skill``
(``1 - loss / the batch prior's loss``, summed over classes), ``osmlu/valid_rows`` (the
share of rows with any weight) and ``osmlu/valid_frac`` (the mean cell weight). A
bucket whose source has no side layer gets all-invalid rows (zero term, zero head
gradient; ``osmlu/skill`` logs 1 there, so average ``osmlu/labelled``-flagged steps,
or ``1 - sum(osmlu/skill_num) / sum(osmlu/skill_den)`` over a window: the sums weigh
each step by its cell weight). The head is training-only (final evals rebuild the model without it and load
the checkpoint). With the option off the step is exactly the one before it existed.

Opt-in climate-context supervision (``envctx``, default off; recipes: ``FR_ENVCTX``;
:mod:`~olmoearth_pretrain.train.lean.envctx`, lever #6 of ``research/big_levers.md``):
the loader's sources carry the ``envctx`` row layer (each row's window's 48-value
z-scored ERA5-Land climate vector, and its validity: False without ERA5-Land data,
i.e. over water) and, with ``envctx_koppen_weight > 0``, the ``koppen`` row layer (the
window centre's Koppen-Geiger class). The model's zero-initialized window-level
``envctx_head`` maps the mean of each sample's location tokens to the vector (and 30
Koppen logits after it); the smooth-L1 over the valid rows, weighted ``envctx_weight``,
and the Koppen cross-entropy, weighted ``envctx_koppen_weight``, are added to the v1.3
losses. Static shapes, no host sync, no random draw. The terms are logged unweighted
as ``envctx/loss`` and ``envctx/koppen_loss``, with ``envctx/r2`` (``1 - SSE / SST`` of
the valid rows about their batch mean), ``envctx/r2_<group>``, ``envctx/valid_frac``,
``envctx/koppen_acc`` and ``envctx/koppen_valid_frac``. A bucket whose source has no
row layer gets all-invalid rows (zero terms, zero head gradient; the R^2 and accuracy
log 0 there: over a window use ``1 - sum(envctx/sse) / sum(envctx/sst)`` and
``sum(envctx/koppen_correct) / sum(envctx/koppen_count)``, or the steps flagged
``envctx/labelled``). The head is
training-only (final evals rebuild the model without it and load the checkpoint). With
the option off the step is exactly the one before it existed.

Opt-in EuroCrops crop-type supervision (``eucrop``, default off; recipes: ``FR_EUCROP``;
:mod:`~olmoearth_pretrain.train.lean.eucrop`, ``research/big_levers.md`` lever #1): the
rows of the loader's EuroCrops sources (``datasets/fr_ec32`` / ``fr_ec64``, mixed in by
the loader's ``extra_rows``) carry the ``eucrop`` side layer (each pixel's fine crop
class and coarse group, 255 = ignore), and the step turns it into each location cell's
class shares. The model's zero-initialized ``eucrop_head`` maps each location token to
fine + coarse logits; the class-balanced soft-target cross-entropies (fine weighted
``eucrop_weight``, coarse ``eucrop_coarse_weight``) are added to the v1.3 losses. Rows
of sources without the layer (the main set) are invalid: zero term, zero head gradient.
Static shapes, no host sync, no random draw. The logged ``train/<total loss>`` stays the
v1.3 losses; the terms are logged unweighted as ``eucrop/loss_fine`` /
``eucrop/loss_coarse`` (class-weighted), with ``eucrop/loss_fine_unweighted``,
``eucrop/acc_fine`` / ``eucrop/acc_coarse`` (labelled pixels whose class is their cell's
argmax), ``eucrop/valid_rows`` and ``eucrop/valid_frac`` (the share of pixels with a
fine class). Steps without labels log 0 losses and accuracies: over a window use
``sum(eucrop/nll_<fine|coarse>) / sum(eucrop/px_<...>)`` and ``sum(eucrop/hit_<...>) /
sum(eucrop/px_<...>)``, or the steps flagged ``eucrop/labelled``. The head is
training-only. With the option off the step is exactly the
one before it existed.

Opt-in legend-driven label heads (``label_heads``, default None: off; recipes:
``FR_LABELHEADS``; :mod:`~olmoearth_pretrain.train.lean.labelhead`, "A1-lite" of
``research/v2_levers.md``): one generic categorical head per named side layer
(``lcside``, ``tropics``, ...), configured from the layer's ``meta.json`` legend. The
rows of the loader's sources that carry the layer (the main / wide set's
``side_layers``, an extra-rows set's ``<set>_<layer>``) give each location cell's share
of each class of every scored channel (255 = ignore); the model's zero-initialized
``label_heads[<layer>]`` maps each location token to the concatenated channel logits;
each channel's class-balanced soft-target cross-entropy, weighted ``weight x
channel weight``, is added to the v1.3 losses. Rows of sources without the layer are
invalid for that head: zero term, zero head gradient. Static shapes, no host sync, no
random draw. The terms are logged unweighted as ``<layer>/loss_<channel>`` (class
weighted), with ``<layer>/acc_<channel>``, ``<layer>/valid_rows``, ``<layer>/valid_frac``
(the share of pixels with a class in some scored channel) and, for windows of steps,
``<layer>/labelled``, ``<layer>/nll_<channel>``, ``<layer>/hit_<channel>`` and
``<layer>/px_<channel>`` (as eucrop's). The heads are training-only. With the option off
the step is exactly the one before it existed.

Opt-in supervision targets treated as missing near eval windows (``sup_mask_near_eval``,
default None; recipes: ``FR_SUP_MASK_NEAR_EVAL``; :mod:`~olmoearth_pretrain.train.lean.eval_mask`,
"WCm" of ``research/v2_levers/tropics/report.md``): every loader source carries the
``eval_dist_km`` row layer (``scripts/fast_recipe/build_eval_distance.py``: km from each
row's 128 px sample footprint to the nearest window of each eval, all splits), and for
each named supervision modality the step marks the rows within its ``km`` of any of its
evals' windows (rows of unknown distance too). Scope ``head``: the supervision heads'
loss reads that modality's target as ``MISSING_VALUE`` in those rows (no loss, no
``pos_weight`` count; :meth:`_supervision_targets`), everything else as before. Scope
``all``: the modality's ``present`` flag is off in those rows before the batch is
assembled, so its decode-only map tokens are missing too. The step logs
``sup_mask/<modality>_rows``, the share of its rows masked. Static shapes, no host sync,
no random draw. With the option off the step is exactly the one before it existed.
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
import time
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from olmo_core.train.common import ReduceType
from torch import Tensor, nn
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
from olmoearth_pretrain.train.lean.compile_cache import (
    MegaCache,
    allow_custom_autograd_in_aot_cache,
    cache_graphs_with_aliased_outputs,
    compile_stats,
    compile_time_summary,
    reuse_cached_coordesc_configs,
)
from olmoearth_pretrain.train.lean.envctx import (
    DEFAULT_BETA as ENVCTX_DEFAULT_BETA,
)
from olmoearth_pretrain.train.lean.envctx import (
    ENVCTX,
    KOPPEN,
    check_features,
    check_koppen,
    envctx_losses,
    head_dim,
    pool_tokens,
)
from olmoearth_pretrain.train.lean.eucrop import (
    DEFAULT_CLASS_BALANCE,
    DEFAULT_CLASS_BALANCE_CAP,
    EUCROP,
    EuCropTargets,
    check_legend,
    eucrop_ce_sums,
    load_class_weights,
    split_logits,
)
from olmoearth_pretrain.train.lean.eucrop import head_dim as eucrop_head_dim
from olmoearth_pretrain.train.lean.eval_mask import (
    EVAL_DIST,
    check_spec,
    mask_rows,
    near_eval_rows,
    resolve_columns,
)
from olmoearth_pretrain.train.lean.gpu_batch import (
    CLOUD_SNOW_BANDS,
    DEC,
    DECODE_UNUSED_KINDS,
    KIND_NAMES,
    SENTINEL2,
    TGT,
    GpuBatchAssembler,
    build_layouts,
    normalization_bounds,
)
from olmoearth_pretrain.train.lean.labelhead import LabelHead, LabelTargets
from olmoearth_pretrain.train.lean.osm_landuse import (
    DEFAULT_MAX_POS_WEIGHT,
    OSM_LANDUSE,
    LandUseTargets,
    check_bit_table,
    landuse_bce,
    parse_classes,
)
from olmoearth_pretrain.train.lean.phenology import (
    DEFAULT_MIN_MONTHS,
    PHENO_DIM,
    PHENO_GROUPS,
    PhenologyTargets,
    masked_mse,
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


_Fields = TypeVar("_Fields")


def _with_fields(batch: _Fields, **updates: Any) -> _Fields:
    """A NamedTuple (a sample) with some fields replaced.

    Not ``_replace``: torch.compile (Dynamo) cannot trace ``NamedTuple._replace``.
    """
    return type(batch)(**{**batch._asdict(), **updates})  # type: ignore[attr-defined]


# Code review B5: each head's labelled-step flag and the sums of its ratio metrics,
# logged after the head's other metrics (a window of steps aggregates them as ratios of
# sums; see the module docstring).
HEAD_SUM_METRICS: dict[str, tuple[str, ...]] = {
    "osmlu": ("osmlu/labelled", "osmlu/skill_num", "osmlu/skill_den"),
    "envctx": ("envctx/labelled", "envctx/sse", "envctx/sst"),
    "envctx_koppen": ("envctx/koppen_correct", "envctx/koppen_count"),
    "eucrop": (
        "eucrop/labelled",
        "eucrop/nll_fine",
        "eucrop/nll_coarse",
        "eucrop/hit_fine",
        "eucrop/hit_coarse",
        "eucrop/px_fine",
        "eucrop/px_coarse",
    ),
}


# block_compile_mode: torch.compile keyword arguments per mode name.
BLOCK_COMPILE_MODES: dict[str, dict[str, Any]] = {
    "max-autotune": {"mode": "max-autotune-no-cudagraphs"},
    "cdt": {"options": {"coordinate_descent_tuning": True}},
}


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
        fa3_attention: Speed-up, same math up to float rounding (default off): every
            attention module runs FlashAttention-3 (the ``flash_attn_3`` wheel, Hopper)
            for its unmasked attention (the pooler's self-attention, the decoder's
            cross-attention) and its padded varlen segments (with
            ``flash_varlen_attention``), instead of SDPA's flash kernel / flash-attn 2.
            Needs zero attention dropout.
        block_compile_mode: Speed-up, same math up to float rounding (default None:
            the per-block ``torch.compile(dynamic=True)`` as is): re-apply each
            transformer block's compile with Inductor options, one of
            :data:`BLOCK_COMPILE_MODES` (``"max-autotune"``: Triton GEMM templates
            with fused epilogues, benchmarked against cuBLAS, plus coordinate-descent
            tuning; ``"cdt"``: coordinate-descent tuning of the fused kernels only).
            Longer cold compile (cached in the Inductor cache).
        compile_pooler: Speed-up, same math up to float rounding (default off): the
            AttentionPooler's read and self-attention blocks get the per-block compile
            the encoder's and decoder's blocks have (``apply_compile`` never reached
            them, so they ran eagerly: ~25% of a per-pixel-query step), and with
            ``compile_glue`` the supervision heads' direct-resolution path is traced
            into the compiled glue instead of running eagerly (it is static per bucket
            there, so the recompile its ``torch.compiler.disable`` avoids does not
            arise).
        fast_resize: Speed-up, same math up to float rounding (default off): the patch
            embeddings' whole-image resize to the base patch size (bicubic, antialias)
            runs as two fused tap sums with torch's own weights
            (:func:`~olmoearth_pretrain.nn.flexi_patch_embed.separable_resize`) instead
            of torch's antialias kernel, which is slow on many small images (the
            encoder's and the target projection's resizes, ~4 ms per step).
        aot_cache_custom_autograd: Start-up (default off): graphs that trace a custom
            ``torch.autograd.Function`` (the flash-attention wrappers) use the
            AOTAutograd cache instead of re-tracing and partitioning their joint graph
            at every start (``compile_cache.allow_custom_autograd_in_aot_cache``).
            The cache key is the traced graph, the function's forward and backward
            included, so a hit is the code a re-trace compiles to.
        aot_cache_aliased_outputs: Start-up (default off): graphs that return a view
            of an input use the AOTAutograd cache too: such outputs are rebuilt with
            ``as_strided`` instead of torch's view replay, whose metadata does not
            pickle (``compile_cache.cache_graphs_with_aliased_outputs``). The same
            values and gradients (the view's backward is a copy either way).
        reuse_coordesc_configs: Start-up (default off): with ``block_compile_mode``
            ``"cdt"``, a kernel loaded from the Inductor cache runs the
            coordinate-descent config a previous run's tuning found (cached next to
            the kernel) instead of being tuned again at every start, which torch 2.9
            does for single-config kernels
            (``compile_cache.reuse_cached_coordesc_configs``). Same kernels; the
            config is the cached tuning's choice instead of this start's (each a
            benchmark's pick, so a tuning at every start may pick differently).
        mega_cache: Start-up (default None, off): the path of a one-file compile cache
            (``compile_cache.MegaCache``): if it exists, it is unpacked into a cache
            directory on local disk (``mega_cache_local_dir``) in the background from
            the lean loader's attach, and every compile reads from there instead of
            ``TORCHINDUCTOR_CACHE_DIR``; else the run compiles as without it and writes
            the file after its first optimizer step (also when the file lacked a graph
            the run compiled). Triton's cache is ``<mega_cache_local_dir>/triton``
            either way. Turns on ``reuse_coordesc_configs`` (the file carries the
            tuned configs, not the binaries of every configuration a tuning tries).
        mega_cache_local_dir: The local directory for ``mega_cache`` (default: a
            ``lean_mega_cache`` directory under the system's temporary directory).
        residual_bf16: Changes the numerics (default off): the residual stream of the
            encoder's, the pooler's and the decoder's block stacks runs in bf16 (cast at
            each stack's entry, back to the input dtype at its exit) instead of fp32,
            so the residual adds, the LayerNorm inputs and their gradients move half
            the bytes. The matmuls are bf16 either way (autocast).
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
        decode_unused: Decode unused tokens (changes training; default 0, off; see the
            module docstring and
            :meth:`~olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.token_masks`):
            the fraction in ``[0, 1]`` of each encodable band set's eligible
            TARGET_ENCODER_ONLY tokens that become DECODER (the ``floor(f * n)`` drawn on
            the GPU after the other mask draws, eager under ``compile_glue``; all of
            them for 1, no draw). Larger decoder bounds, so new graphs.
        decode_unused_kind: The eligible tokens: ``"temporal"`` (encode-role band
            sets: the encoded sensors at the hidden timesteps), ``"cross"``
            (decode-role band sets: the decoded sensor at the encoded timesteps) or
            ``"both"``.
        map_decode_frac: Partial map decoding (changes training; default 1, off): each
            decode-only modality decodes a random ``ceil(g * n)`` of a sample's ``n``
            valid tokens (drawn after the other mask draws); smaller bounds.
        pheno_target: Nonlinear-phenology target (changes training; default False; see
            the module docstring and :mod:`~olmoearth_pretrain.train.lean.phenology`).
            Needs the model built with ``pheno_head_dim = PHENO_DIM`` and a loader with
            ``timeline_inputs`` (the recipes' ``FR_PHENO_TARGET`` sets all three); one
            view only.
        pheno_weight: Weight of its masked-MSE term (added to the v1.3 losses). At
            the end of a 25 min ViT-S smoke the unweighted term's encoder gradient is
            ~0.33x the v1.3 losses' (cosine ~+0.1), so 0.3 makes it ~9% of the update
            (``runs/fr_pheno_smoke1/grad_probe.json`` in the fast-recipe folder).
        pheno_stats: The per-feature training statistics the targets are standardized
            with (``scripts/fast_recipe/pheno_stats.py``); None: unscaled (tests).
        pheno_cloud: Optical observations treated as missing: flagged cloud or snow
            (``"cloud_snow"``), cloud only (``"cloud"``) or none (``"off"``).
        pheno_min_months: Calendar months with a valid observation a pixel's NDVI (VH)
            phenology scalars need.
        osm_landuse: OSM land-use supervision (changes training; default False; see the
            module docstring and :mod:`~olmoearth_pretrain.train.lean.osm_landuse`).
            Needs the model built with ``landuse_head_dim = len(classes)`` and the
            loader's main source with the ``osm_landuse`` side layer (the recipes'
            ``FR_OSM_LANDUSE`` sets both); one view only.
        osm_landuse_weight: Weight of its term (added to the v1.3 losses); default the
            v1.3 binary supervision heads' (``SUPERVISION_BASE_WEIGHT x
            TASK_TYPE_WEIGHTS[BINARY_CLASSIFICATION]`` = 0.1, the OSM raster head's). At
            the end of a 25 min ViT-S smoke the unweighted term's encoder gradient is
            ~2x the v1.3 losses' (0.7-5.6x over 12 batches of 6 buckets at batch 64,
            1.5-2.5x at 256; cosine ~0), so 0.1 makes it ~17% of the update and 0.3
            ~40% (``runs/fr_osmlu_smoke1/grad_probe*.json`` in the fast-recipe folder).
        osm_landuse_classes: The head's classes, in output order (``osm_landuse.BITS``
            names). None: ``osm_landuse.DEFAULT_CLASSES`` (vineyard, orchard, olive,
            greenhouse, plant_nursery, allotments, farmland, meadow).
        osm_landuse_neg: ``"all"`` (every pixel of a valid row without a class's
            polygon is that class's negative) or ``"mapped"`` (only pixels inside some
            OSM land-use / natural / leisure area count, as positives or negatives).
        osm_landuse_max_pos_weight: Cap of the per-class batch ``pos_weight``.
        envctx: Climate-context supervision (changes training; default False; see the
            module docstring and :mod:`~olmoearth_pretrain.train.lean.envctx`). Needs
            the model built with ``envctx_head_dim = envctx.head_dim(koppen)`` and the
            loader's main source with the ``envctx`` row layer (and ``koppen`` with
            the Koppen term; the recipes' ``FR_ENVCTX`` sets all); one view only.
        envctx_weight: Weight of the smooth-L1 term on the 48 z-scored values (the
            plan's 0.1).
        envctx_koppen_weight: Weight of the Koppen-Geiger cross-entropy (0: no Koppen
            term, and the head outputs the vector only).
        envctx_beta: The smooth-L1 transition (in standard deviations).
        eucrop: EuroCrops crop-type supervision (changes training; default False; see
            the module docstring and :mod:`~olmoearth_pretrain.train.lean.eucrop`).
            Needs the model built with ``eucrop_head_dim = eucrop.head_dim()`` and a
            loader source with the ``eucrop`` side layer (the recipes' ``FR_EUCROP``
            with ``FR_LEAN_EXTRA_ROWS`` sets both); one view only.
        eucrop_weight: Weight of the fine-class term (0.1: the CDL head's categorical
            weight).
        eucrop_coarse_weight: Weight of the coarse-group term.
        eucrop_stats: The side layer's ``stats/eucrop_px.npz`` (class pixel counts) for
            the class-balance weights; None: every class 1.
        eucrop_class_balance: Class-balance power (``class_balance_weights``; 0: off).
        eucrop_class_balance_cap: Largest class weight (in units of the mean).
        sup_mask_near_eval: Supervision targets treated as missing near eval windows
            (changes training; default None: off; see the module docstring and
            :mod:`~olmoearth_pretrain.train.lean.eval_mask`): ``{modality: {"km": km,
            "evals": [eval, ...], "scope": "head" | "all"}}`` for supervision head
            modalities (e.g. ``{"worldcereal": {"km": 5.0, "evals":
            ["africa_crop_mask", "ethiopia_crops"], "scope": "head"}}``). Needs every
            loader source with the ``eval_dist_km`` row layer (the recipes'
            ``FR_SUP_MASK_NEAR_EVAL`` sets both); one view only.
        label_heads: Legend-driven label heads (changes training; default None: off;
            see the module docstring and :mod:`~olmoearth_pretrain.train.lean.labelhead`):
            one ``labelhead.head_config`` dict per side layer (``layer``, ``weight``,
            ``class_balance``, ``class_balance_cap``, ``stats`` and the scored
            ``channels``, each ``name``, ``channel``, ``classes``, ``weight``). Needs
            the model built with ``label_heads[<layer>]`` of the scored classes' width
            and a loader source with each side layer of that legend (the recipes'
            ``FR_LABELHEADS`` sets all three); one view only.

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
    fa3_attention: bool = False
    block_compile_mode: str | None = None
    compile_pooler: bool = False
    fast_resize: bool = False
    aot_cache_custom_autograd: bool = False
    aot_cache_aliased_outputs: bool = False
    reuse_coordesc_configs: bool = False
    mega_cache: str | None = None
    mega_cache_local_dir: str | None = None
    residual_bf16: bool = False
    s2_only_prob: float = 0.0
    time_block: int = 0
    target_s1_multilook: int = 1
    drop_cloudy_targets: str = "off"
    decode_unused: float = 0.0
    decode_unused_kind: str = "both"
    map_decode_frac: float = 1.0
    pheno_target: bool = False
    pheno_weight: float = 0.3
    pheno_stats: str | None = None
    pheno_cloud: str = "cloud_snow"
    pheno_min_months: int = DEFAULT_MIN_MONTHS
    osm_landuse: bool = False
    osm_landuse_weight: float = 0.1
    osm_landuse_classes: list[str] | None = None
    osm_landuse_neg: str = "all"
    osm_landuse_max_pos_weight: float = DEFAULT_MAX_POS_WEIGHT
    envctx: bool = False
    envctx_weight: float = 0.1
    envctx_koppen_weight: float = 0.0
    envctx_beta: float = ENVCTX_DEFAULT_BETA
    eucrop: bool = False
    eucrop_weight: float = 0.1
    eucrop_coarse_weight: float = 0.05
    eucrop_stats: str | None = None
    eucrop_class_balance: float = DEFAULT_CLASS_BALANCE
    eucrop_class_balance_cap: float | None = DEFAULT_CLASS_BALANCE_CAP
    sup_mask_near_eval: dict[str, dict[str, Any]] | None = None
    label_heads: list[dict[str, Any]] | None = None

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


@dataclass
class AuxTerm:
    """One training-only head on the location tokens and its loss term (a registry entry).

    The step calls ``targets(inputs, raw, bucket)`` before the forward (no gradient;
    None: the term reads the step's inputs itself), ``term(tokens, targets, inputs)``
    after it on the AttentionPooler's location tokens (the unweighted term(s) and
    metrics), and ``add_to_loss(loss, out)`` to add the weighted term(s) to the v1.3
    losses (returns the new loss and the metrics to log). The step runs the targets and
    the loss additions in registry order, the terms in ``term_rank`` order (then
    registry order): the order their gradients accumulate in the backward.
    """

    name: str
    term: Callable[[Tensor, Any, dict[str, Tensor]], Any]
    add_to_loss: Callable[[Tensor, Any], tuple[Tensor, dict[str, Tensor]]]
    targets: (
        Callable[[dict[str, Tensor], dict[str, Tensor], LeanBucket], Any] | None
    ) = None
    term_rank: int = 1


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
        fa3_attention: bool = False,
        block_compile_mode: str | None = None,
        compile_pooler: bool = False,
        fast_resize: bool = False,
        aot_cache_custom_autograd: bool = False,
        aot_cache_aliased_outputs: bool = False,
        reuse_coordesc_configs: bool = False,
        mega_cache: str | None = None,
        mega_cache_local_dir: str | None = None,
        residual_bf16: bool = False,
        s2_only_prob: float = 0.0,
        time_block: int = 0,
        target_s1_multilook: int = 1,
        drop_cloudy_targets: str = "off",
        decode_unused: float = 0.0,
        decode_unused_kind: str = "both",
        map_decode_frac: float = 1.0,
        pheno_target: bool = False,
        pheno_weight: float = 0.3,
        pheno_stats: str | None = None,
        pheno_cloud: str = "cloud_snow",
        pheno_min_months: int = DEFAULT_MIN_MONTHS,
        osm_landuse: bool = False,
        osm_landuse_weight: float = 0.1,
        osm_landuse_classes: list[str] | None = None,
        osm_landuse_neg: str = "all",
        osm_landuse_max_pos_weight: float = DEFAULT_MAX_POS_WEIGHT,
        envctx: bool = False,
        envctx_weight: float = 0.1,
        envctx_koppen_weight: float = 0.0,
        envctx_beta: float = ENVCTX_DEFAULT_BETA,
        eucrop: bool = False,
        eucrop_weight: float = 0.1,
        eucrop_coarse_weight: float = 0.05,
        eucrop_stats: str | None = None,
        eucrop_class_balance: float = DEFAULT_CLASS_BALANCE,
        eucrop_class_balance_cap: float | None = DEFAULT_CLASS_BALANCE_CAP,
        sup_mask_near_eval: dict[str, dict[str, Any]] | None = None,
        label_heads: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; see :class:`LeanLatentMIMTrainModuleConfig`."""
        if kwargs.get("cast_linear_weights_once"):
            raise ValueError(
                "the lean train module does not use cast_linear_weights_once (the "
                "autocast casts run inside the CUDA graph)"
            )
        # Loaded from attach_lean_loader on (training only; not for an eval's build).
        self._mega_cache: MegaCache | None = None
        if mega_cache:
            self._mega_cache = MegaCache(
                mega_cache,
                mega_cache_local_dir
                or os.path.join(tempfile.gettempdir(), "lean_mega_cache"),
            )
            reuse_coordesc_configs = True
        self._compile_stats_logged = False
        if aot_cache_custom_autograd:
            allow_custom_autograd_in_aot_cache()
        if aot_cache_aliased_outputs:
            cache_graphs_with_aliased_outputs()
        if os.environ.get("FR_AOT_CACHE_DEBUG"):
            _debug_aot_cache_pickling()
        if reuse_coordesc_configs:
            reuse_cached_coordesc_configs()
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
        self.fa3_attention = fa3_attention
        if fa3_attention:
            self._enable_fa3_attention()
        self.compile_pooler = compile_pooler
        if compile_pooler:
            self._enable_compile_pooler(compile_glue)
        self.block_compile_mode = block_compile_mode
        if block_compile_mode is not None:
            self._recompile_blocks(block_compile_mode)
        self.fast_resize = fast_resize
        if fast_resize:
            self._enable_fast_resize()
        self.residual_bf16 = residual_bf16
        if residual_bf16:
            self._enable_residual_bf16()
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
        if not 0.0 <= decode_unused <= 1.0:
            raise ValueError(f"decode_unused must be in [0, 1], got {decode_unused}")
        if decode_unused_kind not in DECODE_UNUSED_KINDS:
            raise ValueError(
                f"decode_unused_kind must be one of {DECODE_UNUSED_KINDS}, got "
                f"{decode_unused_kind!r}"
            )
        if not 0.0 < map_decode_frac <= 1.0:
            raise ValueError(
                f"map_decode_frac must be in (0, 1], got {map_decode_frac}"
            )
        self.decode_unused = float(decode_unused)
        self.decode_unused_kind = decode_unused_kind
        self.map_decode_frac = float(map_decode_frac)
        # decode_unused: the token kinds of the step being traced/run (see loss_fn).
        self._token_kinds: dict[str, Tensor] | None = None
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
        self._init_pheno(
            pheno_target,
            pheno_weight,
            pheno_stats,
            pheno_cloud,
            pheno_min_months,
            unsupported={"num_views=2": num_views != 1},
        )
        self._init_osm_landuse(
            osm_landuse,
            osm_landuse_weight,
            osm_landuse_classes,
            osm_landuse_neg,
            osm_landuse_max_pos_weight,
            unsupported={"num_views=2": num_views != 1},
        )
        self._init_envctx(
            envctx,
            envctx_weight,
            envctx_koppen_weight,
            envctx_beta,
            unsupported={"num_views=2": num_views != 1},
        )
        self._init_eucrop(
            eucrop,
            eucrop_weight,
            eucrop_coarse_weight,
            eucrop_stats,
            eucrop_class_balance,
            eucrop_class_balance_cap,
            unsupported={"num_views=2": num_views != 1},
        )
        self._init_sup_mask(
            sup_mask_near_eval, unsupported={"num_views=2": num_views != 1}
        )
        self._init_label_heads(label_heads, unsupported={"num_views=2": num_views != 1})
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
        if self.pheno_target and (compile_glue or compile_static_forward):
            # Static per bucket, as the glue; it draws nothing.
            self._pheno_targets = torch.compile(  # type: ignore[method-assign]
                self._pheno_targets, dynamic=False
            )
        if self.osm_landuse and (compile_glue or compile_static_forward):
            # Static per bucket, as the glue; it draws nothing.
            self._landuse_targets = torch.compile(  # type: ignore[method-assign]
                self._landuse_targets, dynamic=False
            )
        if self.eucrop and (compile_glue or compile_static_forward):
            # Static per bucket, as the glue; it draws nothing.
            self._eucrop_targets = torch.compile(  # type: ignore[method-assign]
                self._eucrop_targets, dynamic=False
            )
        if self.label_heads and (compile_glue or compile_static_forward):
            # Static per bucket and layer, as the glue; it draws nothing.
            self._labelhead_targets = torch.compile(  # type: ignore[method-assign]
                self._labelhead_targets, dynamic=False
            )
        # The enabled location-token heads, in the order their terms join the loss.
        self.aux_terms: list[AuxTerm] = self._build_aux_terms()

    # ------------------------------------------------------------------ setup

    def _build_aux_terms(self) -> list[AuxTerm]:
        """The registry of the enabled aux heads (phenology, land use, climate, crops).

        A new head adds its config fields, an ``_init_*`` check, its target and term
        methods and an entry here; the step loops over the entries (see
        :class:`AuxTerm`). The climate term runs first after the forward (the gradient
        order of the code before the registry).
        """
        terms: list[AuxTerm] = []
        if self.pheno_target:
            terms.append(
                AuxTerm(
                    "pheno",
                    targets=lambda inputs, raw, bucket: self._pheno_targets(
                        raw,
                        inputs["col0"],
                        inputs["timeline_valid"],
                        inputs["timeline_month"],
                        bucket.pixels,
                        bucket.query_patch_size,
                    ),
                    term=lambda tokens, targets, inputs: self._pheno_term(
                        tokens, *targets
                    ),
                    add_to_loss=self._add_pheno_term,
                )
            )
        if self.osm_landuse:
            terms.append(
                AuxTerm(
                    "osmlu",
                    targets=lambda inputs, raw, bucket: self._landuse_targets(
                        inputs[f"side/{OSM_LANDUSE}"],
                        inputs["col0"],
                        inputs[f"side_valid/{OSM_LANDUSE}"],
                        bucket.pixels,
                        bucket.query_patch_size,
                    ),
                    term=lambda tokens, targets, inputs: self._landuse_term(
                        tokens, *targets
                    ),
                    add_to_loss=self._add_landuse_term,
                )
            )
        if self.envctx:
            terms.append(
                AuxTerm(
                    "envctx",
                    term=lambda tokens, targets, inputs: self._envctx_term(
                        tokens, inputs
                    ),
                    add_to_loss=self._add_envctx_term,
                    term_rank=0,
                )
            )
        if self.eucrop:
            terms.append(
                AuxTerm(
                    "eucrop",
                    targets=lambda inputs, raw, bucket: self._eucrop_targets(
                        inputs[f"side/{EUCROP}"],
                        inputs["col0"],
                        inputs[f"side_valid/{EUCROP}"],
                        bucket.pixels,
                        bucket.query_patch_size,
                    ),
                    term=lambda tokens, targets, inputs: self._eucrop_term(
                        tokens, *targets
                    ),
                    add_to_loss=self._add_eucrop_term,
                )
            )
        terms += [self._labelhead_aux_term(head.layer) for head in self.label_heads]
        return terms

    def _labelhead_aux_term(self, layer: str) -> AuxTerm:
        """The registry entry of one label head (after the named heads)."""

        def targets(
            inputs: dict[str, Tensor], raw: dict[str, Tensor], bucket: LeanBucket
        ) -> Tensor:
            return self._labelhead_targets(
                layer,
                inputs[f"side/{layer}"],
                inputs["col0"],
                inputs[f"side_valid/{layer}"],
                bucket.pixels,
                bucket.query_patch_size,
            )

        def term(
            tokens: Tensor, shares: Tensor, inputs: dict[str, Tensor]
        ) -> tuple[Tensor, dict[str, Tensor]]:
            return self._labelhead_term(layer, tokens, shares)

        return AuxTerm(
            layer, targets=targets, term=term, add_to_loss=self._add_labelhead_term
        )

    def _add_pheno_term(
        self, loss: Tensor, out: tuple[Tensor, dict[str, Tensor]]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        # Logged unweighted (with its per-group losses and valid share).
        term, metrics = out
        return loss + self.pheno_weight * term, metrics

    def _add_landuse_term(
        self, loss: Tensor, out: tuple[Tensor, dict[str, Tensor]]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        # Logged unweighted (with its per-class losses and positive shares).
        term, metrics = out
        return loss + self.osm_landuse_weight * term, metrics

    def _add_envctx_term(
        self, loss: Tensor, out: tuple[Tensor, Tensor | None, dict[str, Tensor]]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        # Logged unweighted (with the R^2 and the Koppen accuracy).
        term, koppen_term, metrics = out
        loss = loss + self.envctx_weight * term
        if koppen_term is not None:
            loss = loss + self.envctx_koppen_weight * koppen_term
        return loss, metrics

    def _add_eucrop_term(
        self, loss: Tensor, out: tuple[Tensor, Tensor, dict[str, Tensor]]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        # Logged unweighted (class-weighted CE, with accuracies and valid shares).
        fine_term, coarse_term, metrics = out
        loss = (
            loss
            + self.eucrop_weight * fine_term
            + self.eucrop_coarse_weight * coarse_term
        )
        return loss, metrics

    def _add_labelhead_term(
        self, loss: Tensor, out: tuple[Tensor, dict[str, Tensor]]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        # The term is already weighted (head x channel weights); logged unweighted.
        term, metrics = out
        return loss + term, metrics

    def _init_pheno(
        self,
        on: bool,
        weight: float,
        stats: str | None,
        cloud: str,
        min_months: int,
        unsupported: dict[str, bool],
    ) -> None:
        """Check the phenology-target settings; with it on, build the target computer."""
        self.pheno_target = bool(on)
        self.pheno_weight = float(weight)
        self._phenology: PhenologyTargets | None = None
        if not on:
            return
        if weight <= 0:
            raise ValueError(f"pheno_weight must be > 0, got {weight}")
        for name, bad in unsupported.items():
            if bad:
                raise ValueError(f"the phenology target does not support {name}")
        head = getattr(self.model, "pheno_head", None)
        if head is None:
            raise ValueError(
                "pheno_target needs the model built with pheno_head_dim (recipes: "
                "FR_PHENO_TARGET sets it)"
            )
        linears = [m for m in head.modules() if isinstance(m, nn.Linear)]
        if not linears or linears[-1].out_features != PHENO_DIM:
            raise ValueError(f"the phenology head must output {PHENO_DIM} values")
        if getattr(self.model.encoder, "attention_pooler", None) is None:
            raise ValueError("the phenology head reads the AttentionPooler's tokens")
        self._phenology = PhenologyTargets(stats, cloud, min_months).to(self.device)
        # _forward_and_losses returns the location tokens even without a
        # distillation head.
        self._wants_location_tokens = True
        logger.info(
            f"phenology target: weight {weight}, statistics {stats}, cloud rule "
            f"{cloud}, min months {min_months}"
        )

    def _init_osm_landuse(
        self,
        on: bool,
        weight: float,
        classes: list[str] | None,
        neg: str,
        max_pos_weight: float,
        unsupported: dict[str, bool],
    ) -> None:
        """Check the OSM land-use settings; with it on, build the target computer."""
        self.osm_landuse = bool(on)
        self.osm_landuse_weight = float(weight)
        self.osm_landuse_max_pos_weight = float(max_pos_weight)
        self._landuse: LandUseTargets | None = None
        if not on:
            return
        if weight <= 0 or max_pos_weight < 1:
            raise ValueError(
                f"osm_landuse_weight must be > 0 and osm_landuse_max_pos_weight >= 1, "
                f"got {weight} and {max_pos_weight}"
            )
        for name, bad in unsupported.items():
            if bad:
                raise ValueError(f"the OSM land-use term does not support {name}")
        landuse = LandUseTargets(parse_classes(classes), neg)
        head = getattr(self.model, "landuse_head", None)
        if head is None:
            raise ValueError(
                "osm_landuse needs the model built with landuse_head_dim (recipes: "
                "FR_OSM_LANDUSE sets it)"
            )
        linears = [m for m in head.modules() if isinstance(m, nn.Linear)]
        if not linears or linears[-1].out_features != len(landuse.classes):
            raise ValueError(
                f"the land-use head must output {len(landuse.classes)} values (one per "
                f"class of {list(landuse.classes)})"
            )
        if getattr(self.model.encoder, "attention_pooler", None) is None:
            raise ValueError("the land-use head reads the AttentionPooler's tokens")
        self._landuse = landuse.to(self.device)
        # _forward_and_losses returns the location tokens even without a
        # distillation head.
        self._wants_location_tokens = True
        logger.info(
            f"OSM land-use term: weight {weight}, classes {list(landuse.classes)}, "
            f"negatives {neg}, pos_weight <= {max_pos_weight}"
        )

    def _init_envctx(
        self,
        on: bool,
        weight: float,
        koppen_weight: float,
        beta: float,
        unsupported: dict[str, bool],
    ) -> None:
        """Check the climate-context settings and the model's head."""
        self.envctx = bool(on)
        self.envctx_weight = float(weight)
        self.envctx_koppen_weight = float(koppen_weight)
        self.envctx_beta = float(beta)
        if not on:
            return
        if weight <= 0 or koppen_weight < 0 or beta <= 0:
            raise ValueError(
                f"envctx_weight and envctx_beta must be > 0 and envctx_koppen_weight "
                f">= 0, got {weight}, {beta} and {koppen_weight}"
            )
        for name, bad in unsupported.items():
            if bad:
                raise ValueError(f"the climate-context term does not support {name}")
        head = getattr(self.model, "envctx_head", None)
        if head is None:
            raise ValueError(
                "envctx needs the model built with envctx_head_dim (recipes: FR_ENVCTX "
                "sets it)"
            )
        want = head_dim(koppen_weight > 0)
        linears = [m for m in head.modules() if isinstance(m, nn.Linear)]
        if not linears or linears[-1].out_features != want:
            raise ValueError(
                f"the climate-context head must output {want} values (the vector"
                + (" and the Koppen logits)" if koppen_weight > 0 else ")")
            )
        if getattr(self.model.encoder, "attention_pooler", None) is None:
            raise ValueError(
                "the climate-context head reads the AttentionPooler's tokens"
            )
        # _forward_and_losses returns the location tokens even without a
        # distillation head.
        self._wants_location_tokens = True
        logger.info(
            f"climate-context term: weight {weight}, Koppen weight {koppen_weight}, "
            f"smooth-L1 beta {beta}"
        )

    def _init_eucrop(
        self,
        on: bool,
        weight: float,
        coarse_weight: float,
        stats: str | None,
        class_balance: float,
        class_balance_cap: float | None,
        unsupported: dict[str, bool],
    ) -> None:
        """Check the EuroCrops settings; with it on, build the target computer."""
        self.eucrop = bool(on)
        self.eucrop_weight = float(weight)
        self.eucrop_coarse_weight = float(coarse_weight)
        self._eucrop: EuCropTargets | None = None
        if not on:
            return
        if weight < 0 or coarse_weight < 0 or weight + coarse_weight <= 0:
            raise ValueError(
                "eucrop_weight and eucrop_coarse_weight must be >= 0 with a positive "
                f"sum, got {weight} and {coarse_weight}"
            )
        for name, bad in unsupported.items():
            if bad:
                raise ValueError(f"the EuroCrops term does not support {name}")
        head = getattr(self.model, "eucrop_head", None)
        if head is None:
            raise ValueError(
                "eucrop needs the model built with eucrop_head_dim (recipes: FR_EUCROP "
                "sets it)"
            )
        linears = [m for m in head.modules() if isinstance(m, nn.Linear)]
        if not linears or linears[-1].out_features != eucrop_head_dim():
            raise ValueError(
                f"the EuroCrops head must output {eucrop_head_dim()} values (fine + "
                "coarse classes)"
            )
        if getattr(self.model.encoder, "attention_pooler", None) is None:
            raise ValueError("the EuroCrops head reads the AttentionPooler's tokens")
        fine_w, coarse_w = load_class_weights(stats, class_balance, class_balance_cap)
        self._eucrop = EuCropTargets().to(self.device)
        self._eucrop_fine_w = torch.tensor(
            fine_w, dtype=torch.float32, device=self.device
        )
        self._eucrop_coarse_w = torch.tensor(
            coarse_w, dtype=torch.float32, device=self.device
        )
        # _forward_and_losses returns the location tokens even without a
        # distillation head.
        self._wants_location_tokens = True
        logger.info(
            f"EuroCrops term: fine weight {weight}, coarse weight {coarse_weight}, "
            f"class balance {class_balance} (cap {class_balance_cap}) from {stats}: "
            f"fine weights {fine_w.min():.2f}..{fine_w.max():.2f}, coarse "
            f"{coarse_w.min():.2f}..{coarse_w.max():.2f}"
        )

    def _init_sup_mask(
        self,
        spec: dict[str, dict[str, Any]] | None,
        unsupported: dict[str, bool],
    ) -> None:
        """Check the near-eval supervision mask settings (columns: at attach)."""
        self.sup_mask_near_eval: dict[str, dict[str, Any]] = {}
        # Per masked modality: its evals' columns of the row layer (attach_lean_loader).
        self._sup_mask_columns: dict[str, Tensor] = {}
        # The modalities of scope head (masked in the heads' targets) and, for scope
        # all, each one's static ``present`` column and name (attach_lean_loader).
        self._sup_mask_head: list[str] = []
        self._sup_mask_drop: list[tuple[int, str]] = []
        # The step's head-scope rows to mask, per modality (see _supervision_targets).
        self._sup_near: dict[str, Tensor] | None = None
        if not spec:
            return
        head = self.model.supervision_head
        if head is None:
            raise ValueError("sup_mask_near_eval needs the model's supervision heads")
        for name, bad in unsupported.items():
            if bad:
                raise ValueError(
                    f"the near-eval supervision mask does not support {name}"
                )
        self.sup_mask_near_eval = check_spec(spec, list(head.modality_configs))
        logger.info(f"near-eval supervision mask: {self.sup_mask_near_eval}")

    def _init_label_heads(
        self,
        configs: list[dict[str, Any]] | None,
        unsupported: dict[str, bool],
    ) -> None:
        """Check the label-head settings; build each layer's target computer."""
        self.label_heads: list[LabelHead] = []
        self._label_specs: dict[str, LabelHead] = {}
        self._label_targets: dict[str, LabelTargets] = {}
        self._label_class_w: dict[str, list[Tensor]] = {}
        if not configs:
            return
        for name, bad in unsupported.items():
            if bad:
                raise ValueError(f"the label heads do not support {name}")
        modules = getattr(self.model, "label_heads", None)
        if modules is None:
            raise ValueError(
                "label_heads needs the model built with label_heads (recipes: "
                "FR_LABELHEADS sets both)"
            )
        if getattr(self.model.encoder, "attention_pooler", None) is None:
            raise ValueError("the label heads read the AttentionPooler's tokens")
        for config in configs:
            head = LabelHead.from_config(config)
            if head.layer in self._label_targets:
                raise ValueError(f"label_heads: layer {head.layer!r} twice")
            if head.layer not in modules:
                raise ValueError(
                    f"label head {head.layer!r}: the model has no such head (it has "
                    f"{list(modules)})"
                )
            linears = [
                m for m in modules[head.layer].modules() if isinstance(m, nn.Linear)
            ]
            if not linears or linears[-1].out_features != head.dim:
                raise ValueError(
                    f"label head {head.layer!r} must output {head.dim} values (the "
                    f"classes of {[c.name for c in head.channels]})"
                )
            weights = head.class_weights()
            self.label_heads.append(head)
            self._label_specs[head.layer] = head
            self._label_targets[head.layer] = LabelTargets(head).to(self.device)
            self._label_class_w[head.layer] = [
                torch.tensor(w, dtype=torch.float32, device=self.device)
                for w in weights
            ]
            logger.info(
                f"label head {head.layer!r}: weight {head.weight}, channels "
                + ", ".join(
                    f"{c.name} ({len(c.classes)} classes, x{c.weight}, class weights "
                    f"{w.min():.2f}..{w.max():.2f})"
                    for c, w in zip(head.channels, weights)
                )
                + f", class balance {head.class_balance} (cap "
                f"{head.class_balance_cap}) from {head.stats}"
            )
        # _forward_and_losses returns the location tokens even without a
        # distillation head.
        self._wants_location_tokens = True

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
        # The decoder's location-core dropout (LatentMIMConfig.location_core_dims).
        if getattr(self.model, "location_core_dims", None) is not None:
            self.model._draw_location_core_only = torch._dynamo.disable(  # type: ignore[method-assign]
                self.model._draw_location_core_only
            )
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

    def _enable_fa3_attention(self) -> None:
        """Turn on FlashAttention-3 in every attention module (see the config)."""
        from olmoearth_pretrain.nn import attention

        if self.device.type == "cuda" and attention.flash_attn_3 is None:
            raise ValueError(
                "fa3_attention needs the flash_attn_3 wheel (flash_attn_interface)"
            )
        count = 0
        for module in self.model.modules():
            if isinstance(module, attention.Attention):
                if module.attn_drop.p != 0.0:
                    raise ValueError("fa3_attention needs zero attention dropout")
                module.fa3 = True
                count += 1
        if count == 0:
            raise ValueError("fa3_attention: the model has no attention modules")
        logger.info(f"fa3_attention: FlashAttention-3 in {count} attention modules")

    def _enable_compile_pooler(self, compile_glue: bool) -> None:
        """Compile the pooler's blocks (and trace the direct heads); see the config."""
        from olmoearth_pretrain.nn.flexi_vit import AttentionPooler
        from olmoearth_pretrain.nn.supervision_head import SupervisionHead

        if self.device.type != "cuda":
            # As compile_model: the per-block compile is CUDA-only.
            logger.info("compile_pooler: not on CUDA, nothing compiled")
            return
        blocks = [
            blk
            for m in self.model.modules()
            if isinstance(m, AttentionPooler)
            for blk in [*m.read_blocks, *m.self_attn_blocks]
        ]
        if not blocks:
            raise ValueError("compile_pooler: the model has no AttentionPooler blocks")
        for blk in blocks:
            if blk._compiled_call_impl is None:
                blk.apply_compile()
        head = self.model.supervision_head
        traced = False
        if (
            compile_glue
            and isinstance(head, SupervisionHead)
            and head.direct_resolution
        ):
            inner = getattr(SupervisionHead._forward_direct, "__wrapped__", None)
            if inner is None:
                raise ValueError(
                    "compile_pooler: SupervisionHead._forward_direct moved"
                )
            head._forward_direct = types.MethodType(inner, head)  # type: ignore[method-assign]
            traced = True
        logger.info(
            f"compile_pooler: {len(blocks)} pooler blocks compiled; direct supervision "
            f"heads {'traced into the glue' if traced else 'unchanged'}"
        )

    def _enable_fast_resize(self) -> None:
        """The patch embeddings' resize as separable tap sums (see the config)."""
        from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchEmbed

        embeds = [m for m in self.model.modules() if isinstance(m, FlexiPatchEmbed)]
        if not embeds:
            raise ValueError("fast_resize: the model has no FlexiPatchEmbed")
        for module in embeds:
            module.fast_resize = True
        logger.info(f"fast_resize: {len(embeds)} patch embeddings")

    def _enable_residual_bf16(self) -> None:
        """bf16 residual streams in every block stack (see the config)."""
        if self.autocast_precision != torch.bfloat16:
            raise ValueError(
                "residual_bf16 needs bf16 autocast (the blocks' fp32 weights meet bf16 "
                "activations only through autocast)"
            )
        stacks = [
            m
            for m in self.model.modules()
            if callable(getattr(m, "_apply_blocks", None))
            or callable(getattr(m, "_apply_layers", None))
        ]
        if not stacks:
            raise ValueError("residual_bf16: the model has no block stacks")
        for module in stacks:
            module.residual_dtype = torch.bfloat16
        logger.info(f"residual_bf16: {len(stacks)} block stacks")

    def _recompile_blocks(self, mode: str) -> None:
        """Re-apply every transformer block's compile with ``mode``'s Inductor options."""
        from olmoearth_pretrain.nn.attention import Block

        if mode not in BLOCK_COMPILE_MODES:
            raise ValueError(
                f"block_compile_mode must be one of {sorted(BLOCK_COMPILE_MODES)}, "
                f"got {mode!r}"
            )
        blocks = [m for m in self.model.modules() if isinstance(m, Block)]
        compiled = [b for b in blocks if b._compiled_call_impl is not None]
        if not compiled:
            raise ValueError(
                "block_compile_mode needs the per-block compile (compile_model on CUDA)"
            )
        for block in compiled:
            block.compile(dynamic=True, **BLOCK_COMPILE_MODES[mode])
        logger.info(f"block_compile_mode {mode!r}: {len(compiled)} blocks")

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
        if self._mega_cache is not None and not self._mega_cache.started:
            # Unpacks in the background while the trainer starts (waited for by the
            # first warm-up).
            self._mega_cache.start_load()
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
            decode_unused=self.decode_unused,
            decode_unused_kind=self.decode_unused_kind,
            map_decode_frac=self.map_decode_frac,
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
        if self.pheno_target:
            if not loader.timeline_inputs:
                raise ValueError(
                    "pheno_target needs a loader with timeline_inputs (recipes: "
                    "FR_PHENO_TARGET sets it)"
                )
            needed = {SENTINEL2, SENTINEL1} - set(assembler.multitemporal)
            if needed:
                raise ValueError(
                    f"the phenology target reads {sorted(needed)} (multitemporal)"
                )
        if self.osm_landuse:
            if OSM_LANDUSE not in source.side_dirs:
                raise ValueError(
                    f"osm_landuse needs the loader's main source with the {OSM_LANDUSE!r} "
                    "side layer (CompactSourceConfig.side_layers; recipes: "
                    "FR_OSM_LANDUSE sets it)"
                )
            for src in loader.sources():
                if OSM_LANDUSE in src.side_meta:
                    check_bit_table(src.side_meta[OSM_LANDUSE].get("bits", []))
            unlabeled = sorted(
                str(b)
                for b in loader.buckets
                if OSM_LANDUSE not in loader.source_of(b).side_dirs
            )
            if unlabeled:
                logger.info(
                    f"OSM land-use term: no labels (all rows invalid) for {unlabeled}"
                )
        if self.envctx:
            layers = [ENVCTX, KOPPEN] if self.envctx_koppen_weight > 0 else [ENVCTX]
            for name in layers:
                if name not in source.row_dirs:
                    raise ValueError(
                        f"envctx needs the loader's main source with the {name!r} row "
                        "layer (CompactSourceConfig.row_layers; recipes: FR_ENVCTX "
                        "sets it)"
                    )
            for src in loader.sources():
                if ENVCTX in src.row_meta:
                    check_features(src.row_meta[ENVCTX])
                if KOPPEN in src.row_meta and self.envctx_koppen_weight > 0:
                    check_koppen(src.row_meta[KOPPEN])
            for name in layers:
                unlabeled = sorted(
                    str(b)
                    for b in loader.buckets
                    if name not in loader.source_of(b).row_dirs
                )
                if unlabeled:
                    logger.info(
                        f"climate-context term: no {name} targets (all rows invalid) "
                        f"for {unlabeled}"
                    )
        if self.eucrop:
            labelled = [src for src in loader.sources() if EUCROP in src.side_dirs]
            if not labelled:
                raise ValueError(
                    f"eucrop needs a loader source with the {EUCROP!r} side layer "
                    "(CompactSourceConfig.side_layers; recipes: FR_EUCROP with "
                    "FR_LEAN_EXTRA_ROWS)"
                )
            for src in labelled:
                check_legend(src.side_meta[EUCROP])
            logger.info(
                "EuroCrops term: labels in "
                f"{[src.compact_dir for src in labelled]}; every other source's rows "
                "are invalid"
            )
        for head in self.label_heads:
            labelled = [src for src in loader.sources() if head.layer in src.side_dirs]
            if not labelled:
                raise ValueError(
                    f"label head {head.layer!r} needs a loader source with the "
                    f"{head.layer!r} side layer (CompactSourceConfig.side_layers; "
                    "recipes: FR_LABELHEADS dir= / dirwide=, or an FR_LEAN_EXTRA_ROWS "
                    f"set with <set>_{head.layer})"
                )
            dtype, shape = loader.side_layers[head.layer]
            if dtype != "uint8" or max(c.channel for c in head.channels) >= shape[-1]:
                raise ValueError(
                    f"label head {head.layer!r}: the side layer is {dtype} with "
                    f"{shape[-1]} channels"
                )
            for src in labelled:
                head.check_legend(src.side_meta[head.layer], src.side_dirs[head.layer])
            logger.info(
                f"label head {head.layer!r}: labels in "
                f"{[src.compact_dir for src in labelled]}; every other source's rows "
                "are invalid"
            )
        if self.sup_mask_near_eval:
            self._attach_sup_mask(loader, assembler)
        self._loader = loader

    def _attach_sup_mask(
        self, loader: LeanDataLoader, assembler: GpuBatchAssembler
    ) -> None:
        """Resolve the near-eval mask's columns; every source must carry the layer."""
        lacking = [
            src.compact_dir for src in loader.sources() if EVAL_DIST not in src.row_meta
        ]
        if lacking:
            raise ValueError(
                f"sup_mask_near_eval needs every loader source with the {EVAL_DIST!r} "
                f"row layer (CompactSourceConfig.row_layers; recipes: "
                f"FR_SUP_MASK_NEAR_EVAL sets it); missing in {lacking}"
            )
        columns = resolve_columns(
            self.sup_mask_near_eval,
            [src.row_meta[EVAL_DIST] for src in loader.sources()],
        )
        for name, entry in self.sup_mask_near_eval.items():
            if entry["scope"] == "all" and name not in assembler.static:
                raise ValueError(
                    f"near-eval mask scope 'all' needs a single-timestep modality; "
                    f"{name!r} is not one of {assembler.static}"
                )
        self._sup_mask_head = [
            name
            for name, entry in self.sup_mask_near_eval.items()
            if entry["scope"] == "head"
        ]
        self._sup_mask_drop = [
            (assembler.static.index(name), name)
            for name, entry in self.sup_mask_near_eval.items()
            if entry["scope"] == "all"
        ]
        self._sup_mask_columns = {
            name: torch.tensor(cols, dtype=torch.long, device=self.device)
            for name, cols in columns.items()
        }
        logger.info(
            f"near-eval supervision mask: columns {columns} of {EVAL_DIST!r} in "
            f"{[src.compact_dir for src in loader.sources()]}"
        )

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
            decode_unused=self.decode_unused,
            decode_unused_kind=self.decode_unused_kind,
            map_decode_frac=self.map_decode_frac,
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
        logger.info(
            f"lean: compile after the warm-ups: {compile_stats()}; phases (calls, "
            f"s): {compile_time_summary()}"
        )
        all_states = list(self._states.values())
        if self.cuda_graphs:
            torch.cuda.empty_cache()
            for state in all_states:
                if state.graph is None:
                    self._capture(state)
        report = {
            str(state.bucket): {
                "mock_s": state.mock_s,
                "warmup_s": state.warmup_s,
                "capture_s": state.capture_s,
            }
            for state in all_states
        }
        states = all_states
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
        """The bucket's step (warmed up and captured on first use)."""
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
        if self._mega_cache is not None:
            # Before the first compile (a no-op after it).
            self._mega_cache.wait()
        bucket = self._loader.buckets[bucket_index]
        mock_start = time.monotonic()
        template = self._loader.get_mock_batch(bucket_index)
        mock_s = time.monotonic() - mock_start
        inputs = {
            k: v.to(self.device, non_blocking=True).clone()
            for k, v in template.data.tensors().items()
        }
        state = _BucketState(
            bucket=bucket,
            bounds=self.bounds_for(bucket),
            inputs=inputs,
            mock_s=mock_s,
        )
        logger.info(
            f"lean: bucket {bucket} bounds {state.bounds} (mock batch "
            f"{mock_s:.1f}s, inputs {time.monotonic() - mock_start - mock_s:.1f}s)"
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
        return _with_fields(target, **{SENTINEL1: s1})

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
        return _with_fields(batch, **updates), {"lean/cloudy_targets": dropped}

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
            kinds = self._token_kinds
            stats: dict[str, Tensor] | None = (
                {}
                if self.base_loss.same_month_threshold is not None or kinds is not None
                else None
            )
            max_decoded = (
                bounds.decoded_per_modality
                if bounds is not None and self.truncate_loss_to_decoded
                else None
            )
            extra: dict[str, Any] = {}
            if kinds is not None:
                extra = {"token_kinds": kinds, "num_kinds": len(KIND_NAMES)}
            loss = self.base_loss.compute(
                pred, targets, max_decoded_tokens=max_decoded, stats=stats, **extra
            )
            if stats and kinds is not None:
                self._kind_metrics(stats, kinds)
            if stats:
                self._loss_stats = stats
            return loss
        return super().loss_fn(pred, targets)

    def _kind_metrics(self, stats: dict[str, Tensor], kinds: dict[str, Tensor]) -> None:
        """``decode_unused``: the loss's per-kind sums -> ``pd_kind/*`` (in place).

        Per kind (the masking's own, and the enabled added kinds): the mean per-token
        loss of the scored decoded S2/S1/Landsat tokens of that kind (0 without any)
        and their number per sample.
        """
        loss_sum = stats.pop("pd_kind_loss_sum", None)
        count = stats.pop("pd_kind_count", None)
        if loss_sum is None or count is None:
            return
        rows = next(iter(kinds.values())).shape[0]
        shown = ["orig"]
        if self.decode_unused_kind in ("temporal", "both"):
            shown.append("temporal")
        if self.decode_unused_kind in ("cross", "both"):
            shown.append("cross")
        for k, name in enumerate(KIND_NAMES):
            if name not in shown:
                continue
            stats[f"pd_kind/loss_{name}"] = loss_sum[k] / count[k].clamp(min=1)
            stats[f"pd_kind/tokens_{name}"] = count[k] / rows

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
        grad_params = self._grad_params
        if self.graph_owned_grads:
            # The backward writes fresh gradients (no zero fill, no accumulate).
            for p in grad_params or []:
                p.grad = None
        elif self._grads and self.grad_accum_steps == 1:
            torch._foreach_zero_(self._grads)
        bucket = state.bucket
        inputs = state.inputs
        raw = {k[4:]: v for k, v in inputs.items() if k.startswith("raw/")}
        near = self._near_eval_rows(inputs) if self.sup_mask_near_eval else None
        present = inputs["present"]
        if near is not None:
            present = self._present_without_near(present, near)
        # One view: the call (and so the compiled assembly) exactly as before views; a
        # bucket without all_sensors: as before that option.
        views: dict[str, Any] = (
            {"num_views": self.num_views} if self.num_views > 1 else {}
        )
        if bucket.all_sensors:
            views["all_sensors"] = True
        kinds: dict[str, Tensor] | None = None
        if self.decode_unused > 0:
            # decode_unused: the token kinds, for the per-kind loss metrics.
            sample, kinds = self._assembler(
                raw,
                inputs["col0"],
                inputs["slots"],
                inputs["valid_mt"],
                present,
                inputs["timestamps"],
                patch_size=bucket.patch_size,
                grid=bucket.grid,
                return_kinds=True,
                **views,
            )
        else:
            sample = self._assembler(
                raw,
                inputs["col0"],
                inputs["slots"],
                inputs["valid_mt"],
                present,
                inputs["timestamps"],
                patch_size=bucket.patch_size,
                grid=bucket.grid,
                **views,
            )
        s2_only = (
            self._encoder_s2_only_fraction(sample) if self.s2_only_prob > 0 else None
        )
        # The aux heads' targets (no gradient), before the forward.
        aux_targets = [
            None if aux.targets is None else aux.targets(inputs, raw, bucket)
            for aux in self.aux_terms
        ]
        self._active_bounds = state.bounds
        self._token_kinds = kinds
        if near is not None:
            self._sup_near = {name: near[name] for name in self._sup_mask_head}
        attention = (
            sdpa_kernel(self.sdpa_backends, set_priority=True)
            if self.sdpa_backends is not None and self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        contrast: tuple[Tensor, Tensor] | None = None
        aux_out: list[Any] = []
        try:
            with attention:
                if self.num_views == 1:
                    if not self.aux_terms:
                        loss, latent, decoded, _, extra_metrics = self.model_forward(
                            sample,
                            bucket.patch_size,
                            self.token_exit_cfg,
                            location_query_patch_size=bucket.query_patch_size,
                            max_length_of_unmasked_tokens=state.bounds.encoder,
                            max_length_of_decoded_tokens=state.bounds.decoder,
                        )
                    else:
                        loss, latent, decoded, extra_metrics, aux_out = (
                            self._aux_forward(sample, state, aux_targets, inputs)
                        )
                else:
                    loss, latent, extra_metrics, contrast = self._views_forward(
                        sample, state
                    )
                reg_term = self.compute_regularization(latent)
        finally:
            self._active_bounds = None
            self._token_kinds = None
            self._sup_near = None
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
        for aux, out in zip(self.aux_terms, aux_out):
            # Each head's weighted term(s) join the loss; logged unweighted.
            loss, aux_metrics = aux.add_to_loss(loss, out)
            metrics.update(aux_metrics)
        for key, value in (extra_metrics or {}).items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, Tensor):
                        metrics[f"{key}/{sub_key}"] = sub_value.detach()
            elif isinstance(value, Tensor):
                metrics[key] = value.detach()
        if s2_only is not None:
            metrics["lean/encoder_s2_only"] = s2_only
        for name, rows in (near or {}).items():
            metrics[f"sup_mask/{name}_rows"] = rows.float().mean()
        loss_stats, self._loss_stats = self._loss_stats, None
        for key, value in (loss_stats or {}).items():
            metrics[key] = value.detach()
        if self.grad_accum_steps > 1:
            # The mean over the step's microbatches (metrics stay per microbatch).
            loss = loss / self.grad_accum_steps
        self._backward(loss, 0)
        if self._shared_resize is not None:
            self._shared_resize.clear()
        if self.graph_owned_grads and grad_params is not None:
            grads = [p.grad for p in grad_params]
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

    def _near_eval_rows(self, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
        """Per masked modality, the step's ``[B]`` rows near its evals' windows."""
        dist = inputs[f"row/{EVAL_DIST}"]
        valid = inputs[f"row_valid/{EVAL_DIST}"]
        return {
            name: near_eval_rows(dist, valid, self._sup_mask_columns[name], entry["km"])
            for name, entry in self.sup_mask_near_eval.items()
        }

    def _present_without_near(self, present: Tensor, near: dict[str, Tensor]) -> Tensor:
        """``present`` with the scope-``all`` modalities off in their near rows.

        A copy: ``present`` is the step's static input.
        """
        if not self._sup_mask_drop:
            return present
        present = present.clone()
        for column, name in self._sup_mask_drop:
            present[:, column] &= ~near[name]
        return present

    def _supervision_targets(
        self, batch: MaskedOlmoEarthSample
    ) -> MaskedOlmoEarthSample:
        """The batch, with the near-eval rows' head-scope targets ``MISSING_VALUE``."""
        near = self._sup_near
        if not near:
            return batch
        updates = {
            name: mask_rows(getattr(batch, name), rows)
            for name, rows in near.items()
            if getattr(batch, name, None) is not None
        }
        return _with_fields(batch, **updates)

    def _pheno_targets(
        self,
        raw: dict[str, Tensor],
        col0: Tensor,
        timeline_valid: Tensor,
        timeline_month: Tensor,
        pixels: int,
        query_patch_size: int,
    ) -> tuple[Tensor, Tensor]:
        """The step's phenology targets ``[B, N, PHENO_DIM]`` and validity (no grad).

        From the raw S2 / S1 crops over every stored slot (``timeline_*``: the loader's
        ``[B, M_mt, 12]`` slot validity and calendar month), on the bucket's
        location-query grid (``N`` cells, row-major). See
        :class:`~olmoearth_pretrain.train.lean.phenology.PhenologyTargets`.
        """
        assembler, phenology = self._assembler, self._phenology
        assert assembler is not None and phenology is not None
        j2 = assembler.multitemporal.index(SENTINEL2)
        j1 = assembler.multitemporal.index(SENTINEL1)
        with torch.no_grad():
            s2 = assembler.timeline_pixels(
                raw, col0, SENTINEL2, pixels, phenology.s2_bands
            )
            s1 = assembler.timeline_pixels(raw, col0, SENTINEL1, pixels)
            return phenology(
                s2,
                s1,
                timeline_valid[:, j2],
                timeline_valid[:, j1],
                timeline_month[:, j2],
                timeline_month[:, j1],
                query_patch_size,
            )

    def _aux_forward(
        self,
        sample: MaskedOlmoEarthSample,
        state: _BucketState,
        targets: list[Any],
        inputs: dict[str, Tensor],
    ) -> tuple[
        Tensor, TokensAndMasks, TokensAndMasks, dict[str, Any] | None, list[Any]
    ]:
        """:meth:`model_forward` (the same calls), plus the aux heads' terms.

        Returns the v1.3 loss, the encoder and decoder outputs, the extra metrics and,
        per :attr:`aux_terms` entry (in its order), its term output on the location
        tokens (from its ``targets`` entry); the terms run in ``term_rank`` order.
        """
        bucket = state.bucket
        loss, latent, decoded, _, extra_metrics, location_tokens = (
            self._forward_and_losses(
                sample,
                bucket.patch_size,
                self.token_exit_cfg,
                location_query_patch_size=bucket.query_patch_size,
                max_length_of_unmasked_tokens=state.bounds.encoder,
                max_length_of_decoded_tokens=state.bounds.decoder,
            )
        )
        loss, extra_metrics = self._location_token_losses(
            loss,
            extra_metrics,
            location_tokens,
            sample,
            bucket.patch_size,
            bucket.query_patch_size,
        )
        assert location_tokens is not None
        tokens = location_tokens[0]
        outs: list[Any] = [None] * len(self.aux_terms)
        order = sorted(
            range(len(self.aux_terms)), key=lambda k: self.aux_terms[k].term_rank
        )
        for k in order:
            outs[k] = self.aux_terms[k].term(tokens, targets[k], inputs)
        return loss, latent, decoded, extra_metrics, outs

    def _landuse_targets(
        self,
        side: Tensor,
        col0: Tensor,
        row_valid: Tensor,
        pixels: int,
        query_patch_size: int,
    ) -> tuple[Tensor, Tensor]:
        """The step's land-use targets ``[B, N, K]`` and cell weights ``[B, N]`` (no grad).

        From the batch's ``osm_landuse`` side-layer rows and their validity, on the
        bucket's location-query grid (``N`` cells, row-major). See
        :class:`~olmoearth_pretrain.train.lean.osm_landuse.LandUseTargets`.
        """
        assert self._landuse is not None
        with torch.no_grad():
            return self._landuse(side, col0, row_valid, pixels, query_patch_size)

    def _landuse_term(
        self, tokens: Tensor, targets: Tensor, weight: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """The land-use head's weighted BCE (unweighted by the term weight), metrics.

        Args:
            tokens: ``[B, N, pooler_dim]`` location tokens (row-major cells).
            targets: ``[B, N, K]`` soft targets.
            weight: ``[B, N]`` cell weights.
        """
        if tokens.shape[:2] != targets.shape[:2]:
            raise ValueError(
                f"{tokens.shape[1]} location tokens for {targets.shape[1]} "
                "land-use target cells"
            )
        head = self.model.landuse_head
        assert head is not None and self._landuse is not None
        device_type = torch.device(self.device).type
        # The head runs under the model's autocast (as the other heads), the loss in
        # fp32 (as the v1.3 losses).
        with torch.autocast(
            device_type,
            dtype=self.autocast_precision,
            enabled=self.autocast_precision is not None,
        ):
            logits = head(tokens)
        with torch.autocast(device_type, enabled=False):
            term, per_class, pos_frac, prior = landuse_bce(
                logits.float(), targets, weight, self.osm_landuse_max_pos_weight
            )
            metrics = {"osmlu/loss": term.detach()}
            per_class = per_class.detach()
            for k, name in enumerate(self._landuse.classes):
                metrics[f"osmlu/loss_{name}"] = per_class[k]
            for k, name in enumerate(self._landuse.classes):
                metrics[f"osmlu/pos_frac_{name}"] = pos_frac[k]
            metrics["osmlu/skill"] = 1.0 - per_class.sum() / prior.sum().clamp(min=1e-6)
            # Rows with any weight; the mean cell weight.
            metrics["osmlu/valid_rows"] = (weight > 0).any(1).float().mean()
            metrics["osmlu/valid_frac"] = weight.mean()
            # Sums for aggregating over steps (code review B5): a step without
            # labels logs skill 1 above; 1 - sum(skill_num) / sum(skill_den) over a
            # window weighs each step by its cell weight (0 without labels).
            mass = weight.sum()
            metrics["osmlu/labelled"] = (mass > 0).float()
            metrics["osmlu/skill_num"] = per_class.sum() * mass
            metrics["osmlu/skill_den"] = prior.sum() * mass
        return term, metrics

    def _envctx_term(
        self, tokens: Tensor, inputs: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor | None, dict[str, Tensor]]:
        """The climate-context terms (unweighted) and metrics from the location tokens.

        Args:
            tokens: ``[B, N, pooler_dim]`` location tokens; the head reads their mean.
            inputs: The step's static inputs (``row/envctx``, ``row_valid/envctx`` and,
                with the Koppen term, ``row/koppen``, ``row_valid/koppen``).
        """
        head = self.model.envctx_head
        assert head is not None
        device_type = torch.device(self.device).type
        # The head runs under the model's autocast (as the other heads), the losses in
        # fp32 (as the v1.3 losses).
        with torch.autocast(
            device_type,
            dtype=self.autocast_precision,
            enabled=self.autocast_precision is not None,
        ):
            out = head(pool_tokens(tokens))
        koppen = self.envctx_koppen_weight > 0
        with torch.autocast(device_type, enabled=False):
            return envctx_losses(
                out.float(),
                inputs[f"row/{ENVCTX}"],
                inputs[f"row_valid/{ENVCTX}"],
                inputs[f"row/{KOPPEN}"] if koppen else None,
                inputs[f"row_valid/{KOPPEN}"] if koppen else None,
                self.envctx_beta,
            )

    def _eucrop_targets(
        self,
        side: Tensor,
        col0: Tensor,
        row_valid: Tensor,
        pixels: int,
        query_patch_size: int,
    ) -> tuple[Tensor, Tensor]:
        """The step's fine / coarse class shares per location cell (no grad).

        From the batch's ``eucrop`` side-layer rows and their validity, on the bucket's
        location-query grid. See
        :class:`~olmoearth_pretrain.train.lean.eucrop.EuCropTargets`.
        """
        assert self._eucrop is not None
        with torch.no_grad():
            return self._eucrop(side, col0, row_valid, pixels, query_patch_size)

    def _eucrop_term(
        self, tokens: Tensor, fine: Tensor, coarse: Tensor
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """The crop-type head's fine and coarse CE (unweighted by the term weights).

        Args:
            tokens: ``[B, N, pooler_dim]`` location tokens (row-major cells).
            fine: ``[B, N, K_fine]`` per-cell fine class shares.
            coarse: ``[B, N, K_coarse]`` per-cell coarse group shares.
        """
        if tokens.shape[:2] != fine.shape[:2]:
            raise ValueError(
                f"{tokens.shape[1]} location tokens for {fine.shape[1]} "
                "crop-type target cells"
            )
        head = self.model.eucrop_head
        assert head is not None
        device_type = torch.device(self.device).type
        # The head runs under the model's autocast (as the other heads), the loss in
        # fp32 (as the v1.3 losses).
        with torch.autocast(
            device_type,
            dtype=self.autocast_precision,
            enabled=self.autocast_precision is not None,
        ):
            logits = head(tokens)
        with torch.autocast(device_type, enabled=False):
            fine_logits, coarse_logits = split_logits(logits.float())
            fine_term, fine_plain, fine_acc, fine_nll, fine_hit, fine_px = (
                eucrop_ce_sums(fine_logits, fine, self._eucrop_fine_w)
            )
            coarse_term, _, coarse_acc, coarse_nll, coarse_hit, coarse_px = (
                eucrop_ce_sums(coarse_logits, coarse, self._eucrop_coarse_w)
            )
            labelled = fine.sum(-1)  # [B, N]
            metrics = {
                "eucrop/loss_fine": fine_term.detach(),
                "eucrop/loss_coarse": coarse_term.detach(),
                "eucrop/loss_fine_unweighted": fine_plain.detach(),
                "eucrop/acc_fine": fine_acc,
                "eucrop/acc_coarse": coarse_acc,
                "eucrop/valid_rows": ((labelled + coarse.sum(-1)) > 0)
                .any(1)
                .float()
                .mean(),
                "eucrop/valid_frac": labelled.mean(),
                # Sums for aggregating over steps (code review B5): steps without
                # labels log 0 losses and accuracies above; over a window,
                # sum(nll_*) / sum(px_*) and sum(hit_*) / sum(px_*) are the
                # labelled pixels' loss and accuracy.
                "eucrop/labelled": ((fine_px + coarse_px) > 0).float(),
                "eucrop/nll_fine": fine_nll.detach(),
                "eucrop/nll_coarse": coarse_nll.detach(),
                "eucrop/hit_fine": fine_hit,
                "eucrop/hit_coarse": coarse_hit,
                "eucrop/px_fine": fine_px,
                "eucrop/px_coarse": coarse_px,
            }
        return fine_term, coarse_term, metrics

    def _labelhead_targets(
        self,
        layer: str,
        side: Tensor,
        col0: Tensor,
        row_valid: Tensor,
        pixels: int,
        query_patch_size: int,
    ) -> Tensor:
        """A label head's per-cell class shares and labelled share (no grad).

        From the batch's side-layer rows and their validity, on the bucket's
        location-query grid. See
        :class:`~olmoearth_pretrain.train.lean.labelhead.LabelTargets`.
        """
        with torch.no_grad():
            return self._label_targets[layer](
                side, col0, row_valid, pixels, query_patch_size
            )

    def _labelhead_term(
        self, layer: str, tokens: Tensor, targets: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """A label head's weighted CE sum over its channels, and its metrics.

        Args:
            layer: The head's side layer.
            tokens: ``[B, N, pooler_dim]`` location tokens (row-major cells).
            targets: ``[B, N, dim + 1]`` per-cell class shares, then labelled share.
        """
        if tokens.shape[:2] != targets.shape[:2]:
            raise ValueError(
                f"{tokens.shape[1]} location tokens for {targets.shape[1]} "
                f"{layer} target cells"
            )
        assert self.model.label_heads is not None
        head = self.model.label_heads[layer]
        spec = self._label_specs[layer]
        device_type = torch.device(self.device).type
        # The head runs under the model's autocast (as the other heads), the loss in
        # fp32 (as the v1.3 losses).
        with torch.autocast(
            device_type,
            dtype=self.autocast_precision,
            enabled=self.autocast_precision is not None,
        ):
            logits = head(tokens)
        with torch.autocast(device_type, enabled=False):
            labelled = targets[..., -1]  # [B, N]
            logits_c = spec.split(logits.float())
            shares_c = spec.split(targets[..., :-1])
            term = tokens.new_zeros((), dtype=torch.float32)
            losses, accs, sums = {}, {}, {}
            total_px = tokens.new_zeros((), dtype=torch.float32)
            for c, lg, sh, w in zip(
                spec.channels, logits_c, shares_c, self._label_class_w[layer]
            ):
                loss, _, acc, nll, hit, px = eucrop_ce_sums(lg, sh, w)
                term = term + (spec.weight * c.weight) * loss
                losses[c.name], accs[c.name] = loss.detach(), acc
                sums[c.name] = (nll.detach(), hit, px)
                total_px = total_px + px
            metrics = {f"{layer}/loss_{n}": v for n, v in losses.items()}
            metrics.update({f"{layer}/acc_{n}": v for n, v in accs.items()})
            metrics[f"{layer}/valid_rows"] = (labelled > 0).any(1).float().mean()
            metrics[f"{layer}/valid_frac"] = labelled.mean()
            # Sums for aggregating over steps (code review B5): steps without labels
            # log 0 losses and accuracies above; over a window, sum(nll_*) / sum(px_*)
            # and sum(hit_*) / sum(px_*) are the labelled pixels' loss and accuracy.
            metrics[f"{layer}/labelled"] = (total_px > 0).float()
            for kind, k in (("nll", 0), ("hit", 1), ("px", 2)):
                for n, v in sums.items():
                    metrics[f"{layer}/{kind}_{n}"] = v[k]
        return term, metrics

    def _pheno_term(
        self, tokens: Tensor, targets: Tensor, valid: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """The phenology head's masked MSE (unweighted) and its metrics.

        Args:
            tokens: ``[B, N, pooler_dim]`` location tokens (row-major cells).
            targets: ``[B, N, PHENO_DIM]`` standardized targets.
            valid: ``[B, N, PHENO_DIM]`` their validity.
        """
        if tokens.shape[:2] != targets.shape[:2]:
            raise ValueError(
                f"{tokens.shape[1]} location tokens for {targets.shape[1]} "
                "phenology target cells"
            )
        head = self.model.pheno_head
        assert head is not None
        device_type = torch.device(self.device).type
        # The head runs under the model's autocast (as the other heads), the loss in
        # fp32 (as the v1.3 losses).
        with torch.autocast(
            device_type,
            dtype=self.autocast_precision,
            enabled=self.autocast_precision is not None,
        ):
            preds = head(tokens)
        with torch.autocast(device_type, enabled=False):
            preds = preds.float()
            term = masked_mse(preds, targets, valid)
            metrics = {"pheno/loss": term.detach()}
            detached = preds.detach()
            for group, (start, end) in PHENO_GROUPS.items():
                metrics[f"pheno/loss_{group}"] = masked_mse(
                    detached[..., start:end],
                    targets[..., start:end],
                    valid[..., start:end],
                )
            metrics["pheno/valid_frac"] = valid.float().mean()
        return term, metrics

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
            # Row weights on: the step's rows' cropland (rarecrop: rare-crop) fraction
            # (host values).
            name = data.row_stat_name
            self.trainer.record_metric(f"lean/{name}_frac", data.crop_frac)
            if data.crop_rows is not None:
                self.trainer.record_metric(f"lean/{name}_rows", data.crop_rows)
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
        if loader is not None and loader.extra_rows:
            # Extra rows on: whether this step read them (host value).
            self.trainer.record_metric(
                "lean/extra_rows", float(data.extra_rows is not None)
            )
        if loader is not None and any(b.all_sensors for b in loader.buckets):
            # Full-sensor buckets in use: whether this step is one (host value).
            self.trainer.record_metric(
                "lean/all_sensors", float(data.bucket.all_sensors)
            )

    def optim_step(self) -> None:
        """The base class's step; after the first, the compile log and mega-cache file.

        The first optimizer step is the run's last compile (the compiled Muon update).
        """
        super().optim_step()
        if self._compile_stats_logged:
            return
        self._compile_stats_logged = True
        logger.info(
            f"lean: compile after the first optimizer step: {compile_stats()}; "
            f"phases (calls, s): {compile_time_summary()}"
        )
        if self._mega_cache is not None:
            self._mega_cache.save()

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


def _debug_aot_cache_pickling() -> None:
    """Diagnosis only: log where an AOTAutograd cache entry fails to pickle."""
    import pickle as _pickle

    from torch._functorch._aot_autograd import autograd_cache

    def find(obj: Any, path: str, depth: int, seen: set[int]) -> str | None:
        try:
            _pickle.dumps(obj)
            return None
        except Exception:  # noqa: BLE001
            pass
        if id(obj) in seen or depth > 14:
            return f"{path} <{type(obj).__module__}.{type(obj).__qualname__}>"
        seen.add(id(obj))
        children: list[tuple[str, Any]] = []
        if isinstance(obj, dict):
            children = [(f"{path}[{k!r}]", v) for k, v in obj.items()]
        elif isinstance(obj, (list, tuple, set, frozenset)):
            children = [(f"{path}[{i}]", v) for i, v in enumerate(obj)]
        else:
            state: Any = None
            try:
                state = obj.__getstate__()
            except Exception:  # noqa: BLE001
                state = getattr(obj, "__dict__", None)
            if isinstance(state, tuple):
                state = {f"state{i}": s for i, s in enumerate(state)}
            if isinstance(state, dict):
                children = [(f"{path}.{k}", v) for k, v in state.items()]
        for child_path, child in children:
            found = find(child, child_path, depth + 1, seen)
            if found is not None:
                return found
        return f"{path} <{type(obj).__module__}.{type(obj).__qualname__}>"

    class _Shim:
        def __getattr__(self, name: str) -> Any:
            return getattr(_pickle, name)

        @staticmethod
        def dumps(obj: Any, *args: Any, **kwargs: Any) -> bytes:
            try:
                return _pickle.dumps(obj, *args, **kwargs)
            except Exception as exc:
                logger.warning(
                    f"AOT cache pickling failed ({exc!r}) at "
                    f"{find(obj, 'entry', 0, set())}"
                )
                raise

    autograd_cache.pickle = _Shim()  # type: ignore[assignment]
