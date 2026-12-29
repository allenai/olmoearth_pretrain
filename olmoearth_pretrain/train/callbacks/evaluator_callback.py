"""Downstream evaluator callback."""

import dataclasses
import gc
import logging
import os
import random
import time
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import Any

import numpy as np
import torch
from olmo_core.distributed.utils import get_rank
from olmo_core.train.callbacks.callback import Callback, CallbackConfig
from olmo_core.train.callbacks.checkpointer import CheckpointerCallback
from olmo_core.train.common import Duration
from olmo_core.train.trainer import Trainer
from torch.utils.data import DataLoader, IterableDataset, Subset
from upath import UPath

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataloader import _worker_ignore_sigterm
from olmoearth_pretrain.evals.balanced_trial import (
    BalancedTrialConfig,
    run_balanced_trials,
    trial_task_name,
)
from olmoearth_pretrain.evals.classifier_probes import (
    ClassifierProbeConfig,
    classifier_task_name,
    run_classifier_probes,
)
from olmoearth_pretrain.evals.datasets import get_eval_dataset
from olmoearth_pretrain.evals.datasets.configs import (
    DATASET_TO_CONFIG,
    EvalDatasetConfig,
    TaskType,
    dataset_to_config,
    get_eval_mode,
)
from olmoearth_pretrain.evals.datasets.normalize import NormMethod
from olmoearth_pretrain.evals.datasets.packed import PackedEvalDataset, localize_pack
from olmoearth_pretrain.evals.datasets.utils import eval_collate_fn_variable_time
from olmoearth_pretrain.evals.embedding_diagnostics import (
    compute_embedding_diagnostics,
    compute_spatial_embedding_diagnostics,
)
from olmoearth_pretrain.evals.embedding_transforms import (
    EmbeddingNormalization,
    EmbeddingNormalizer,
    QuantizationScheme,
    dequantize_embeddings,
    dequantize_embeddings_percentile,
    load_quantile_config,
    reduce_embedding_dim,
)
from olmoearth_pretrain.evals.embeddings import get_embeddings
from olmoearth_pretrain.evals.eval_wrapper import get_eval_wrapper
from olmoearth_pretrain.evals.finetune import run_finetune_eval
from olmoearth_pretrain.evals.knn import run_knn
from olmoearth_pretrain.evals.linear_probe import (
    ProbeType,
    train_and_eval_probe,
)
from olmoearth_pretrain.evals.metrics import EvalMetric, EvalResult, EvalTaskResult
from olmoearth_pretrain.nn.pooling import PoolingType
from olmoearth_pretrain.train.callbacks.wandb import OlmoEarthWandBCallback

logger = logging.getLogger(__name__)

# Beaker rejects experiment names longer than this many characters.
_BEAKER_MAX_NAME_LEN = 128
# common.build_launch_config forms the experiment name as
# ``{run_name}-{cmd}-{8-char-uuid}``; for in-loop evals ``cmd`` is ``evaluate``,
# so the suffix appended after the eval run name is ``-evaluate-`` + 8 chars.
_BEAKER_LAUNCH_NAME_SUFFIX_LEN = len("-evaluate-") + 8


def _seed_worker(worker_id: int, base_seed: int) -> None:
    """Seed DataLoader worker RNGs deterministically."""
    _worker_ignore_sigterm(worker_id)
    worker_seed = base_seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def few_label_subset(
    keep: np.ndarray,
    fraction: float | None,
    seed: int,
    group_size: int = 1,
    count: int | None = None,
) -> np.ndarray:
    """Deterministic group-wise train subset (see DownstreamTaskConfig.fast_train_fraction).

    keep: sorted kept pack indices. Groups are index // group_size; they are ordered by a
    permutation seeded with ``seed`` and the first round(fraction * n_groups) (at least
    one) are kept, or the first ``count`` groups (fast_train_count; all if there are fewer),
    so the subset depends only on (keep, fraction or count, seed, group_size) and a
    smaller fraction / count is a subset of a larger one with the same seed.
    """
    if (fraction is None) == (count is None):
        raise ValueError("give exactly one of fraction and count")
    groups = np.unique(keep // group_size)
    order = np.random.default_rng(seed).permutation(len(groups))
    if fraction is not None:
        if not 0 < fraction <= 1:
            raise ValueError(f"fast_train_fraction must be in (0, 1], got {fraction}")
        n = max(1, int(round(fraction * len(groups))))
    else:
        assert count is not None
        if count < 1:
            raise ValueError(f"fast_train_count must be >= 1, got {count}")
        n = min(count, len(groups))
    chosen = groups[np.sort(order[:n])]
    return keep[np.isin(keep // group_size, chosen)]


def _class_quotas(
    counts: dict[int, int], total: int, rng: np.random.Generator
) -> dict[int, int]:
    """Split ``total`` pixels evenly over classes, capped at each class's count.

    Water-filling: a class with fewer pixels than its share gives all of them and the
    rest is re-split over the other classes; a remainder smaller than the number of
    open classes goes one pixel each to classes in a seeded random order.
    """
    quota = {c: 0 for c in counts}
    active = sorted(counts)
    remaining = total
    while remaining > 0 and active:
        share, rem = divmod(remaining, len(active))
        if share == 0:
            for j in rng.permutation(len(active))[:rem]:
                quota[active[j]] += 1
            break
        still = []
        for c in active:
            add = min(share, counts[c] - quota[c])
            quota[c] += add
            remaining -= add
            if quota[c] < counts[c]:
                still.append(c)
        active = still
    return quota


def draw_label_pixels(
    labels: np.ndarray,
    total: int | None = None,
    per_class: int | None = None,
    seed: int = 0,
) -> dict[int, np.ndarray]:
    """Class-stratified, seeded draw of labeled pixels (fast_train_label_pixels).

    labels: (n, *spatial) integer labels of the candidate samples (negative = ignore).
    per_class: keep up to this many pixels of every class present (PLANTEUR "X per
    class"); total: keep this many pixels split evenly over the classes present
    (_class_quotas). Within a class the pixels are ordered by a permutation seeded with
    (seed, class) and the first quota are kept, so the draw is deterministic, independent
    of the model, and nested across budgets for a fixed seed (per_class mode).
    Returns {row in labels: sorted flat pixel positions kept}; rows with no kept pixel
    are absent.
    """
    if (total is None) == (per_class is None):
        raise ValueError("give exactly one of total and per_class")
    if labels.ndim < 2:
        raise ValueError(
            "label-pixel subsets need dense labels (n, H, W); got shape "
            f"{labels.shape} (use fast_train_count for point/classification tasks)"
        )
    flat = labels.reshape(len(labels), -1)
    classes, counts = np.unique(flat[flat >= 0], return_counts=True)
    count_of = {int(c): int(k) for c, k in zip(classes, counts)}
    if per_class is not None:
        quota = {c: min(per_class, k) for c, k in count_of.items()}
    else:
        assert total is not None
        quota = _class_quotas(count_of, total, np.random.default_rng(seed))
    rows_out: list[np.ndarray] = []
    pos_out: list[np.ndarray] = []
    for c in sorted(count_of):
        if quota[c] == 0:
            continue
        rows, pos = np.nonzero(flat == c)
        perm = np.random.default_rng([seed, c]).permutation(len(rows))[: quota[c]]
        rows_out.append(rows[perm])
        pos_out.append(pos[perm])
    keep: dict[int, np.ndarray] = {}
    if not rows_out:
        return keep
    rows_all = np.concatenate(rows_out)
    pos_all = np.concatenate(pos_out)
    order = np.lexsort((pos_all, rows_all))
    rows_all, pos_all = rows_all[order], pos_all[order]
    bounds = np.flatnonzero(np.diff(rows_all)) + 1
    for r, p in zip(np.split(rows_all, bounds), np.split(pos_all, bounds)):
        keep[int(r[0])] = p.astype(np.int64)
    return keep


class CyclingPermutationSampler(torch.utils.data.Sampler[int]):
    """num_samples indices drawn from consecutive random permutations of range(n)."""

    def __init__(
        self, n: int, num_samples: int, generator: torch.Generator | None = None
    ) -> None:
        """n: dataset size; num_samples: indices per epoch."""
        self.n = n
        self.num_samples = num_samples
        self.generator = generator

    def __iter__(self) -> Any:
        """One epoch of indices."""
        out: list[int] = []
        while len(out) < self.num_samples:
            out.extend(torch.randperm(self.n, generator=self.generator).tolist())
        return iter(out[: self.num_samples])

    def __len__(self) -> int:
        """Indices per epoch."""
        return self.num_samples


class EvalMode(StrEnum):
    """Eval mode."""

    KNN = "knn"
    LINEAR_PROBE = "linear_probe"
    FINETUNE = "finetune"
    EMBEDDING_DIAGNOSTICS = "embedding_diagnostics"


@dataclass
class DownstreamTaskConfig:
    """Config for a downstream task."""

    dataset: str
    num_workers: int = 8
    pooling_type: str = PoolingType.MEAN
    norm_stats_from_pretrained: bool = True
    # Only for multimodal tasks, e.g. pastis, nandi, awf
    input_modalities: list[str] = field(default_factory=list)
    # Only for rslearn datasets, e.g. nandi, awf
    input_layers: list[str] = field(default_factory=list)
    # LP / KNN (embedding-based)
    embedding_batch_size: int = 128
    # LP
    probe_lr: float | None = None
    probe_batch_size: int = 32
    linear_probe_eval_interval: int = 50  # calculate val results every N epochs
    # FT
    ft_lr: float | None = None
    ft_batch_size: int = 32
    ft_grad_accum_steps: int = 1
    finetune_seed: int = 42
    ft_head_type: str = (
        "linear"  # "linear" or "unet" (unet only valid for segmentation/regression)
    )
    # LP / FT
    epochs: int = 50
    # LP / KNN / FT
    patch_size: int = 4
    eval_interval: Duration = field(default_factory=lambda: Duration.epochs(1))
    eval_mode: EvalMode | None = None
    probe_type: ProbeType = ProbeType.LINEAR
    use_pooled_tokens: bool = False
    # If the model has an AttentionPooler, probe the pooled encoder patch tokens
    # instead of the location-token grid. No effect without an AttentionPooler.
    eval_on_encoder_tokens: bool = False
    # If the model has a detached student projection (attention_pooler_config.student_dims),
    # probe the low-dim student_location_tokens instead of the location-token grid -- the same
    # checkpoint can then be evaluated at both widths by registering the task twice.
    # Mutually exclusive with eval_on_encoder_tokens.
    eval_on_student_location_tokens: bool = False
    # With eval_on_student_location_tokens: probe only the first N dims of the student (a
    # Matryoshka prefix, e.g. 64 of a [128, 64] student). None = full student width.
    eval_student_dim: int | None = None
    # For an AttentionPooler model: pixels per location query along each side at eval (must divide
    # patch_size; 1 = per-pixel location queries). None = one location query per token.
    location_query_patch_size: int | None = None
    # For geobench segmentation tasks: split each native image into
    # (height_width // tile_size)**2 non-overlapping tile_size x tile_size windows
    # (keeps every pixel, shrinks the token grid the model/pooler read sees).
    # Used to test whether the large-grid read dilution drives the location-token
    # regressions on the 256px tasks (sa_crop_type, cashew_plant). None = native size.
    tile_size: int | None = None
    # Use the center spatial patch embedding instead of pooling across all patches
    # for classification tasks. Has no effect on segmentation tasks.
    use_center_token: bool = False
    # Fraction of training labels to use for low-label evals. Dataset-specific
    # code translates this into fixed partitions or deterministic subsamples.
    label_fraction: float = 1.0
    # Fix the spatial context every embedding is computed from to
    # window_size x window_size at load time. None keeps the dataset's native
    # sample size. For pastis datasets each sample (and its labels) is tiled
    # into non-overlapping windows (e.g. 16 -> each 64x64 sample becomes
    # sixteen 16x16 windows); for registry (rslearn) datasets each sample is
    # center-cropped to a single window instead, since those carry one labeled
    # pixel — unless tile_samples is set. Not supported for other dataset
    # families.
    window_size: int | None = None
    # For registry (rslearn) datasets with dense labels (e.g. pastis_rslearn):
    # tile every stored sample into non-overlapping window_size x window_size
    # windows (the pastis convention above) instead of center-cropping one
    # window per sample. Mutually exclusive with label_at_center_pixel.
    tile_samples: bool = False
    # For registry datasets packed by Strata (olmoearth_strata data/eval_pack): read
    # sentinel2_l2a / sentinel1 from these every-capture HDF5 shards instead of the
    # rslearn layers, every capture on its own timestep (dense_pack.py). None = off.
    dense_pack_dir: str | None = None
    # Fast FT: read every split from a pack built once by
    # scripts/tools/build_ft_packs.py (evals/datasets/packed.py) instead of the dataset's
    # own loader: <fast_pack_dir>/{train,valid,test}. Each job copies the pack to node-local
    # disk (FT_PACK_LOCAL_ROOT, default /tmp/ftpack) and keeps its workers alive across
    # epochs. Samples equal the source loader's up to float16 rounding. None = off.
    fast_pack_dir: str | None = None
    # With fast_pack_dir: draw this many train samples (without replacement) per epoch
    # instead of the whole train split (e.g. solar_farm's many 64 px crops). None = all.
    fast_train_samples_per_epoch: int | None = None
    # With fast_pack_dir: validate every epoch on a fixed seeded subset of at most this
    # many val samples (best-epoch selection); test always uses the full split.
    fast_val_max_samples: int | None = None
    # Linear segmentation head: emit one logit block per output-grid cell sized to the
    # label (label_size / grid_size per side) instead of num_classes * patch_size**2 per
    # cell. With per-pixel location queries (location_query_patch_size=1) the grid is
    # already at label resolution, so the legacy head oversampled by patch_size**2 and
    # bilinearly downsampled back. False keeps the legacy head (results comparable to
    # runs before 2026-12-05).
    ft_linear_head_fix: bool = False
    # Per-epoch FT validation of segmentation tasks also computes per-pixel auroc/prauc
    # (sklearn over every val pixel: ~2 min/epoch on PASTIS). False skips them during
    # training (model selection uses the primary metric; kept if the primary metric is
    # auroc/prauc); the final val/test evaluation always computes every metric.
    ft_epoch_val_score_metrics: bool = True
    # FT recipe (round 2, 2026-12-06; all off = the earlier recipe):
    # per-sample random horizontal/vertical flips of train batches (image + label).
    ft_random_flip: bool = False
    # Layer-wise LR decay as Studio's FT default (rslearn LayerDecayAdamW, 0.65): block i
    # of N gets lr * decay ** (N - i), patch embeddings decay ** N, head/pooler lr; no
    # frozen-backbone phase. None = freeze the first 20% of epochs, then lr x 0.1.
    ft_llrd_decay: float | None = None
    # With ft_llrd_decay: keep the frozen-backbone head warmup (first 20% of epochs), then
    # unfreeze with the LLRD group LRs unchanged.
    ft_llrd_head_warmup: bool = False
    # With ft_llrd_head_warmup: length of the frozen-backbone (head only) phase in epochs
    # instead of the first 20% of epochs (e.g. 1-2 epochs of LP before full FT).
    ft_head_warmup_epochs: int | None = None
    # Head init (2026-12-29, md-headft): a torch file {"weight": [out, in], "bias": [out]}
    # copied into the linear FT head after it is built (shapes must match), e.g. a pretrained
    # open-set head composed down to the task's classes. None = the default random init.
    ft_head_init_path: str | None = None
    # Score val and test once before training (logged as "init val score" / "init test
    # score"); the RNG state is restored afterwards so training draws are unchanged.
    ft_eval_at_init: bool = False
    # ft_head_type multilevel / multilevelskip: encoder blocks (1-indexed counts) whose
    # outputs are fused with the location tokens (finetune/multilevel_head.py).
    ft_multilevel_blocks: tuple[int, ...] = (3, 6, 9)
    # Few-label FT (2026-12-06, open-set go/no-go), all with fast_pack_dir:
    # fast_keep_dir/<split>.npy lists the pack sample indices kept per split (e.g. dropping
    # samples whose window intersects the open-set label bank); a missing file keeps all.
    fast_keep_dir: str | None = None
    # Train on a deterministic fraction of the (kept) train groups. A group is
    # fast_subset_group_size consecutive pack samples (the 16 tiles of one 128 px PASTIS
    # patch), so a patch is in or out as a whole. The groups are ordered by a permutation
    # seeded with fast_subset_seed and the first round(fraction * n) are kept, so a smaller
    # fraction is a subset of a larger one, and the draw does not depend on the model.
    fast_train_fraction: float | None = None
    fast_subset_seed: int = 42
    fast_subset_group_size: int = 1
    # Epoch length floor: an epoch draws max(len(train subset), this) samples, cycling
    # through fresh permutations of the subset, so small fractions keep a minimum number
    # of optimizer steps (and the plateau scheduler a comparable epoch). Also applies to
    # the non-packed loader (e.g. a GEO-Bench label_fraction partition).
    fast_min_train_samples_per_epoch: int | None = None
    # An extra test evaluation on these pack test indices (.npy), logged as
    # "test_clean score: ..." and in extra_test_results["<task>_testclean"].
    fast_extra_test_indices: str | None = None
    # Few-shot budgets (2026-12-24, many-dataset FT evals), all with fast_pack_dir:
    # fast_train_count: train on N (kept) train groups instead of a fraction (point tasks:
    # N labeled windows), same seeded nested draw as fast_train_fraction.
    fast_train_count: int | None = None
    # Dense tasks: keep a class-stratified, seeded draw of labeled train pixels
    # (draw_label_pixels, seed fast_subset_seed): fast_train_label_pixels in total, split
    # evenly over the classes present, or fast_label_pixels_per_class of every class.
    # Every other label pixel becomes ignore (-1) and train samples with no kept pixel are
    # dropped. Drawn after fast_keep_dir / fast_train_fraction / fast_train_count.
    fast_train_label_pixels: int | None = None
    fast_label_pixels_per_class: int | None = None
    # Capped val for few-shot model selection (dense tasks): the same draw of this many
    # val pixels in total (seed fast_val_subset_seed, fixed across train seeds by
    # default); val samples with no kept pixel are dropped. For point tasks cap the val
    # windows with fast_val_max_samples instead (applied before this draw).
    fast_val_label_pixels: int | None = None
    fast_val_subset_seed: int = 0
    # For registry (rslearn) segmentation datasets with a single labeled pixel
    # per sample (the AEF supplemental sets): emit the labeled pixel's class as
    # a scalar label and run the task as classification, so only the token that
    # actually carries a label is kept. The window_size crop is centered on the
    # labeled pixel; pair with use_center_token=True (and patch_size=1) so the
    # probe reads exactly that token.
    label_at_center_pixel: bool = False
    # Default to 2std no clip - this matches what our model sees in pretraining,
    # so when using dataset stats (e.g. for MADOS) consistency is important.
    norm_method: NormMethod = field(
        default_factory=lambda: NormMethod.NORM_NO_CLIP_2_STD
    )
    select_best_by_primary_metric: bool = False
    # Subsample train embeddings for faster probe training (None = use all)
    max_train_samples: int | None = None
    # Seed for the max_train_samples subsample so the subset is reproducible
    # across checkpoints in a sweep.
    max_train_samples_seed: int = 42
    # Quantize embeddings to int8 for storage efficiency evaluation
    quantize_embeddings: bool = False
    # Number of bits for percentile-based quantization (1, 2, 4, or 8)
    # If None, uses legacy power-based int8 quantization when quantize_embeddings=True
    quantize_bits: int | None = None
    # Path to HDF5 file with precomputed quantile boundaries for percentile quantization
    quantile_config_path: str | None = None
    # Which int8 scheme quantize_embeddings applies. AEF_POWER (the default) is
    # AlphaEarth's published scheme; TESSERA_PER_VECTOR is Tessera's, and is set
    # for the tessera_v2 arm so each product is scored under its own
    # quantization rather than under a competitor's (see QuantizationScheme).
    quantization_scheme: QuantizationScheme = QuantizationScheme.AEF_POWER
    # Normalize the extracted embeddings before the int8 round-trip and the
    # probe. Nothing in pretraining pins an embedding head's output geometry
    # (see EmbeddingNormalization), and three consumers care: the int8 power
    # scheme (assumes AEF's value range), KNN (uncentered cosine), and the
    # segmentation probe (no BatchNorm in front). NONE = today's behavior.
    embedding_normalization: EmbeddingNormalization = EmbeddingNormalization.NONE
    # Log embedding geometry, int8 clipping, and round-trip-damage diagnostics
    # alongside the task's score (bounded row subsample; no effect on scores).
    embedding_pipeline_diagnostics: bool = True
    # Reduce embedding dimensionality via PCA (None = no reduction)
    embedding_dim: int | None = None
    # Use weighted dice loss instead of cross-entropy (only for specific tasks like wildfire)
    use_dice_loss: bool = False
    # Additionally run the AlphaEarth Foundations balanced-trial protocol on the
    # embeddings this task materializes: a class-balanced draw of
    # min(cap, least class) points per class from the pooled splits, a
    # closed-form ridge (and kNN) fit on the draw, and metrics on the remainder,
    # repeated over AEF's k draws. Purely additive -- the task's own train -> val
    # result is unchanged and the trial metrics are logged beside it as ``bt_*``.
    # Only supported for single-label classification tasks in an embedding-based
    # eval mode (KNN / LINEAR_PROBE); it is hosted on the KNN twin so the trials
    # compute once instead of once per swept probe LR. None = don't run.
    balanced_trial: BalancedTrialConfig | None = None
    # Additionally fit off-the-shelf classifiers (random forest / MLP /
    # logistic regression, at library defaults) on the embeddings this task
    # materializes, under the task's own train -> val / test protocol. Purely
    # additive, like balanced_trial; each predictor is reported as its own
    # synthetic task ``{task}_clf_{predictor}``. Dense tasks are scored per
    # pixel (needs one embedding per label pixel, i.e. patch_size=1) with a
    # seeded cap on the training pixels. ``names`` empty (default) = don't run.
    classifier_probes: ClassifierProbeConfig = field(
        default_factory=ClassifierProbeConfig
    )
    # Override the default primary metric (e.g. EvalMetric.F1 instead of ACCURACY).
    # None = use the default for the task type (accuracy for classification, miou for segmentation).
    primary_metric: EvalMetric | None = None
    # Class index for CLASS_F1 primary metric. Required when primary_metric is CLASS_F1.
    primary_metric_class: int | None = None
    # For pretrain_subset dataset: path to training h5py data
    h5py_dir: str | None = None
    # For pretrain_subset: max samples to load
    pretrain_max_samples: int = 512
    # For pretrain subset auxiliary probes: target modality to predict.
    pretrain_target_modality: str | None = None
    pretrain_label_seed: int = 42
    pretrain_train_samples: int = 512
    pretrain_valid_samples: int = 512
    pretrain_test_samples: int = 512
    # Geographic vs random index selection for pretrain subset auxiliary probes.
    # "random" picks indices uniformly; "geographic" buckets samples into
    # latlon-bin holdouts so train/val/test are spatially disjoint.
    pretrain_split_strategy: str = "random"
    pretrain_geographic_bin_size_deg: float = 5.0


class DownstreamEvaluator:
    """Evaluator for downstream tasks."""

    def __init__(
        self,
        evaluation_name: str,
        task: DownstreamTaskConfig,
        trainer: Trainer,
        device: torch.device | None = None,
        run_on_test: bool = False,
        n_bootstrap: int = 0,
        bootstrap_seed: int = 42,
    ) -> None:
        """Initialize the downstream evaluator.

        Args:
            evaluation_name: Name of the evaluation.
            task: Task configuration.
            trainer: Trainer object.
            device: Device to evaluate on.
            run_on_test: Whether to run the evaluators on the val set
                only (=False) or on the test and val set (=True)
            n_bootstrap: Number of bootstrap samples for uncertainty estimation (0 = no bootstrap)
            bootstrap_seed: Random seed for bootstrap sampling
        """
        self.evaluation_name = evaluation_name
        self.config = dataset_to_config(task.dataset)
        # Registry-backed datasets are the ones dataset_to_config resolves via
        # the dynamic registry rather than the hardcoded config table.
        self._is_registry_dataset = task.dataset not in DATASET_TO_CONFIG
        self.window_size = task.window_size
        self.label_at_center_pixel = task.label_at_center_pixel
        self.tile_samples = task.tile_samples
        self.dense_pack_dir = task.dense_pack_dir
        self.fast_pack_dir = task.fast_pack_dir
        self.fast_train_samples_per_epoch = task.fast_train_samples_per_epoch
        self.fast_val_max_samples = task.fast_val_max_samples
        self.ft_linear_head_fix = task.ft_linear_head_fix
        self.ft_epoch_val_score_metrics = task.ft_epoch_val_score_metrics
        self.ft_random_flip = task.ft_random_flip
        self.ft_llrd_decay = task.ft_llrd_decay
        self.ft_llrd_head_warmup = task.ft_llrd_head_warmup
        self.ft_head_warmup_epochs = task.ft_head_warmup_epochs
        self.ft_head_init_path = task.ft_head_init_path
        self.ft_eval_at_init = task.ft_eval_at_init
        self.ft_multilevel_blocks = tuple(task.ft_multilevel_blocks)
        self.fast_keep_dir = task.fast_keep_dir
        self.fast_train_fraction = task.fast_train_fraction
        self.fast_subset_seed = task.fast_subset_seed
        self.fast_subset_group_size = task.fast_subset_group_size
        self.fast_min_train_samples_per_epoch = task.fast_min_train_samples_per_epoch
        self.fast_extra_test_indices = task.fast_extra_test_indices
        self.fast_train_count = task.fast_train_count
        self.fast_train_label_pixels = task.fast_train_label_pixels
        self.fast_label_pixels_per_class = task.fast_label_pixels_per_class
        self.fast_val_label_pixels = task.fast_val_label_pixels
        self.fast_val_subset_seed = task.fast_val_subset_seed
        if self.fast_train_fraction is not None and self.fast_train_count is not None:
            raise ValueError("fast_train_fraction and fast_train_count are exclusive")
        if (
            self.fast_train_label_pixels is not None
            and self.fast_label_pixels_per_class is not None
        ):
            raise ValueError(
                "fast_train_label_pixels and fast_label_pixels_per_class are exclusive"
            )
        if self.dense_pack_dir and not self._is_registry_dataset:
            raise ValueError("dense_pack_dir is only supported for registry datasets")
        if self.tile_samples:
            if not self._is_registry_dataset:
                raise ValueError(
                    f"tile_samples is only supported for registry datasets, "
                    f"got dataset '{task.dataset}'"
                )
            if self.window_size is None:
                raise ValueError("tile_samples requires window_size to be set")
            if self.label_at_center_pixel:
                raise ValueError(
                    "tile_samples and label_at_center_pixel are mutually exclusive"
                )
        if self.window_size is not None:
            if not (
                task.dataset in ("pastis", "pastis128") or self._is_registry_dataset
            ):
                raise ValueError(
                    f"window_size is only supported for pastis and registry "
                    f"datasets, got dataset '{task.dataset}'"
                )
            # The probe's spatial geometry must follow the tiled/cropped
            # sample size.
            self.config = dataclasses.replace(
                self.config, height_width=self.window_size
            )
        if self.label_at_center_pixel:
            if not self._is_registry_dataset:
                raise ValueError(
                    f"label_at_center_pixel is only supported for registry "
                    f"datasets, got dataset '{task.dataset}'"
                )
            if self.config.task_type != TaskType.SEGMENTATION:
                raise ValueError(
                    "label_at_center_pixel requires a segmentation dataset, "
                    f"got task type '{self.config.task_type.value}'"
                )
            # The dataset emits one scalar label per sample, so downstream the
            # task is a classification task over per-sample embeddings.
            self.config = dataclasses.replace(
                self.config, task_type=TaskType.CLASSIFICATION, height_width=None
            )
        self.trainer = trainer
        self.device = device
        # Add all task attributes to self
        self.dataset = task.dataset
        self.embedding_batch_size = task.embedding_batch_size
        self.num_workers = task.num_workers
        self.pooling_type = task.pooling_type
        self.norm_stats_from_pretrained = task.norm_stats_from_pretrained
        self.input_modalities = task.input_modalities
        self.probe_lr = task.probe_lr
        self.probe_batch_size = task.probe_batch_size
        self.ft_lr = task.ft_lr
        self.ft_batch_size = task.ft_batch_size
        self.ft_grad_accum_steps = task.ft_grad_accum_steps
        self.finetune_seed = task.finetune_seed
        self.ft_head_type = task.ft_head_type
        self.epochs = task.epochs
        self.linear_probe_eval_interval = task.linear_probe_eval_interval
        self.patch_size = task.patch_size
        self.max_train_samples = task.max_train_samples
        self.max_train_samples_seed = task.max_train_samples_seed
        self.eval_interval = task.eval_interval
        self.eval_mode = task.eval_mode
        self.probe_type = task.probe_type
        self.label_fraction = task.label_fraction
        self.norm_method = task.norm_method
        self.use_pooled_tokens = task.use_pooled_tokens
        self.eval_on_encoder_tokens = task.eval_on_encoder_tokens
        self.eval_on_student_location_tokens = task.eval_on_student_location_tokens
        self.eval_student_dim = task.eval_student_dim
        self.location_query_patch_size = task.location_query_patch_size
        self.use_center_token = task.use_center_token
        self.select_best_by_primary_metric = task.select_best_by_primary_metric
        self.quantize_embeddings = task.quantize_embeddings
        self.quantize_bits = task.quantize_bits
        self.quantization_scheme = task.quantization_scheme
        self.quantile_config_path = task.quantile_config_path
        # Load quantile config if path is provided
        self.quantile_config: dict | None = None
        if self.quantile_config_path is not None:
            logger.info(f"Loading quantile config from {self.quantile_config_path}")
            self.quantile_config = load_quantile_config(self.quantile_config_path)
        self.embedding_normalization = task.embedding_normalization
        self.embedding_pipeline_diagnostics = task.embedding_pipeline_diagnostics
        self.embedding_dim = task.embedding_dim
        self.use_dice_loss = task.use_dice_loss
        self.primary_metric = task.primary_metric
        self.primary_metric_class = task.primary_metric_class
        self.balanced_trial = task.balanced_trial
        self.classifier_probes = task.classifier_probes
        self.h5py_dir = task.h5py_dir
        self.pretrain_max_samples = task.pretrain_max_samples
        self.pretrain_target_modality = task.pretrain_target_modality
        self.pretrain_label_seed = task.pretrain_label_seed
        self.pretrain_train_samples = task.pretrain_train_samples
        self.pretrain_valid_samples = task.pretrain_valid_samples
        self.pretrain_test_samples = task.pretrain_test_samples
        self.pretrain_split_strategy = task.pretrain_split_strategy
        self.pretrain_geographic_bin_size_deg = task.pretrain_geographic_bin_size_deg
        self.run_on_test = run_on_test
        self.n_bootstrap = n_bootstrap
        self.bootstrap_seed = bootstrap_seed
        if self.select_best_by_primary_metric:
            assert self.run_on_test, (
                "if select_best_by_primary_metric is True, run_on_test must be True"
            )
        if self.eval_mode is None:
            self.eval_mode = get_eval_mode(self.config.task_type)  # type: ignore
        if isinstance(self.eval_mode, str) and self.eval_mode is not None:
            # This will check if the eval mode is valid
            self.eval_mode = EvalMode(self.eval_mode)

        assert self.eval_mode in EvalMode, f"Unexpected eval mode {self.eval_mode}"

        if self.balanced_trial is not None:
            # The trials reuse the embeddings an embedding-based eval already
            # materializes; there is nothing to hook onto in the other modes.
            if self.eval_mode not in (EvalMode.KNN, EvalMode.LINEAR_PROBE):
                raise ValueError(
                    f"balanced_trial requires an embedding-based eval mode "
                    f"(knn/linear_probe), got '{self.eval_mode}'"
                )
            # One-vs-rest squared error is the wrong objective for a dense
            # segmentation task's mIoU, and IoU is precision-aware anyway, so
            # the balanced-accuracy pathology the trials exist to measure does
            # not arise there.
            if self.config.task_type != TaskType.CLASSIFICATION:
                raise ValueError(
                    f"balanced_trial only supports classification tasks, got "
                    f"task type '{self.config.task_type.value}' for "
                    f"'{task.dataset}'"
                )
            if self.config.is_multilabel:
                raise ValueError(
                    f"balanced_trial does not support multilabel tasks "
                    f"('{task.dataset}'): a balanced draw is not well defined "
                    f"when a sample carries several classes"
                )

        if self.classifier_probes.names:
            self.classifier_probes.validate()
            if self.eval_mode not in (EvalMode.KNN, EvalMode.LINEAR_PROBE):
                raise ValueError(
                    f"classifier_probes require an embedding-based eval mode "
                    f"(knn/linear_probe), got '{self.eval_mode}'"
                )
            if self.config.task_type not in (
                TaskType.CLASSIFICATION,
                TaskType.SEGMENTATION,
            ):
                raise ValueError(
                    f"classifier_probes support classification and segmentation "
                    f"tasks, got '{self.config.task_type.value}' for '{task.dataset}'"
                )
            if self.config.is_multilabel:
                raise ValueError(
                    f"classifier_probes do not support multilabel tasks ('{task.dataset}')"
                )

        if self.eval_mode == EvalMode.LINEAR_PROBE:
            if self.probe_lr is None:
                raise ValueError("probe_lr cannot be none for segmentation tasks.")
            if self.config.task_type in (
                TaskType.SEGMENTATION,
                TaskType.PER_PIXEL_REGRESSION,
            ):
                if self.config.height_width is None:
                    raise ValueError(
                        "config.height_width cannot be none for segmentation tasks."
                    )
                if self.config.height_width % self.patch_size != 0:
                    raise ValueError(
                        f"Image height / width indivisable by patch size. {self.config.height_width} % {self.patch_size} != 0"
                    )

        if self.eval_mode == EvalMode.FINETUNE:
            if self.ft_lr is None:
                raise ValueError("ft_lr cannot be none for finetune tasks.")
            if self.ft_grad_accum_steps < 1:
                raise ValueError(
                    f"ft_grad_accum_steps must be >= 1, got {self.ft_grad_accum_steps}"
                )
            if self.config.task_type == TaskType.SEGMENTATION:
                if self.config.height_width is None:
                    raise ValueError(
                        "config.height_width cannot be none for segmentation tasks."
                    )
                if self.config.height_width % self.patch_size != 0:
                    raise ValueError("Image height / width indivisable by patch size.")

        self.eval_function = (
            partial(
                run_knn,
                primary_metric=self.primary_metric,
                primary_metric_class=self.primary_metric_class,
            )
            if self.eval_mode == EvalMode.KNN
            else (
                partial(
                    train_and_eval_probe,
                    batch_size=self.probe_batch_size,
                    epochs=self.epochs,
                    eval_interval=self.linear_probe_eval_interval,
                    probe_type=self.probe_type,
                    lr=self.probe_lr,
                    select_best_by_primary_metric=self.select_best_by_primary_metric,
                    use_dice_loss=self.use_dice_loss,
                    primary_metric=self.primary_metric,
                    primary_metric_class=self.primary_metric_class,
                )
                if self.eval_mode == EvalMode.LINEAR_PROBE
                else None
            )  # "finetune" handled explictly below in .val()
        )

    def _get_data_loader(
        self,
        split: str,
        batch_size: int,
        seed: int | None = None,
        shuffle: bool = False,
        max_samples: int | None = None,
    ) -> DataLoader:
        """Get the data loader for the given split.

        shuffle is only needed when the loader is trained on directly
        (finetuning). Embedding extraction should keep the default: order is
        irrelevant downstream (the probe re-shuffles its own DataLoader every
        epoch), and sequential access lets tiled datasets reuse the loaded
        base sample across its windows instead of re-reading it per tile.

        max_samples restricts the loader to a fixed random subset, for
        diagnostics that re-embed a split many times. The subset is drawn with
        max_train_samples_seed and kept in dataset order, so it is identical at
        every checkpoint and still reads sequentially.
        """
        if self.fast_pack_dir:
            return self._get_packed_data_loader(split, batch_size, seed, shuffle)
        logger.info(
            f"Getting data loader for {self.dataset} with norm method {self.norm_method} and norm stats from pretrained {self.norm_stats_from_pretrained}"
        )

        generator = None
        worker_init_fn: Any = _worker_ignore_sigterm
        if seed is not None:
            split_offsets = {"train": 0, "valid": 1, "test": 2}
            split_seed = seed + split_offsets.get(split, 0)
            generator = torch.Generator()
            generator.manual_seed(split_seed)
            worker_init_fn = partial(_seed_worker, base_seed=split_seed)

        extra_kwargs: dict[str, Any] = {}
        if self.dataset in ("pastis", "pastis128") and self.window_size is not None:
            extra_kwargs["window_size"] = self.window_size
        if self._is_registry_dataset:
            if self.window_size is not None:
                extra_kwargs["window_size"] = self.window_size
            if self.label_at_center_pixel:
                extra_kwargs["label_at_center_pixel"] = True
            if self.tile_samples:
                extra_kwargs["tile_samples"] = True
            if self.dense_pack_dir:
                extra_kwargs["dense_pack_dir"] = self.dense_pack_dir
        if self.dataset.startswith("pretrain_subset") and self.h5py_dir is not None:
            extra_kwargs["h5py_dir"] = self.h5py_dir
            extra_kwargs["training_modalities"] = self.input_modalities
            extra_kwargs["max_samples"] = self.pretrain_max_samples
            extra_kwargs["target_modality"] = self.pretrain_target_modality
            extra_kwargs["pretrain_split"] = split
            extra_kwargs["pretrain_label_seed"] = self.pretrain_label_seed
            extra_kwargs["pretrain_train_samples"] = self.pretrain_train_samples
            extra_kwargs["pretrain_valid_samples"] = self.pretrain_valid_samples
            extra_kwargs["pretrain_test_samples"] = self.pretrain_test_samples
            extra_kwargs["pretrain_split_strategy"] = self.pretrain_split_strategy
            extra_kwargs["pretrain_geographic_bin_size_deg"] = (
                self.pretrain_geographic_bin_size_deg
            )
        eval_ds = get_eval_dataset(
            eval_dataset=self.dataset,
            split=split,
            label_fraction=self.label_fraction,
            norm_stats_from_pretrained=self.norm_stats_from_pretrained,
            input_modalities=self.input_modalities,
            norm_method=self.norm_method,
            **extra_kwargs,
        )
        is_iterable = isinstance(eval_ds, IterableDataset)
        if max_samples is not None and not is_iterable and len(eval_ds) > max_samples:
            generator_for_subset = torch.Generator()
            generator_for_subset.manual_seed(self.max_train_samples_seed)
            indices = torch.randperm(len(eval_ds), generator=generator_for_subset)[
                :max_samples
            ]
            eval_ds = Subset(eval_ds, sorted(indices.tolist()))
        sampler: Any = None
        if (
            shuffle
            and split == "train"
            and not is_iterable
            and self.fast_min_train_samples_per_epoch is not None
            and len(eval_ds) < self.fast_min_train_samples_per_epoch
        ):
            sampler = CyclingPermutationSampler(
                len(eval_ds), self.fast_min_train_samples_per_epoch, generator
            )
            logger.info(
                f"Train split of {len(eval_ds)} samples, {len(sampler)} per epoch "
                "(fast_min_train_samples_per_epoch)"
            )
        return DataLoader(
            eval_ds,
            collate_fn=eval_collate_fn_variable_time,
            batch_size=batch_size,
            num_workers=self.num_workers,
            generator=None if (is_iterable or sampler is not None) else generator,
            sampler=sampler,
            worker_init_fn=worker_init_fn,
            shuffle=False if (is_iterable or sampler is not None) else shuffle,
        )

    def _get_packed_data_loader(
        self,
        split: str,
        batch_size: int,
        seed: int | None = None,
        shuffle: bool = False,
        indices_override: list[int] | None = None,
    ) -> DataLoader:
        """Data loader over the task's fast pack (see DownstreamTaskConfig.fast_pack_dir)."""
        assert self.fast_pack_dir is not None
        split_dir = "valid" if split in ("val", "valid") else split
        local = localize_pack(os.path.join(self.fast_pack_dir, split_dir))
        indices = None
        label_keep: dict[int, np.ndarray] | None = None
        if indices_override is not None:
            indices = sorted(indices_override)
        else:
            indices = self._packed_split_indices(
                split_dir, PackedEvalDataset(local).meta["n"]
            )
        if split_dir == "valid" and self.fast_val_max_samples is not None:
            pool = indices if indices is not None else None
            n = len(pool) if pool is not None else PackedEvalDataset(local).meta["n"]
            if n > self.fast_val_max_samples:
                g = torch.Generator().manual_seed(self.max_train_samples_seed)
                pick = torch.randperm(n, generator=g)[: self.fast_val_max_samples]
                indices = sorted(
                    (pool[i] for i in pick.tolist()) if pool is not None else pick.tolist()
                )
        if indices_override is None:
            indices, label_keep = self._packed_label_pixel_subset(
                local, split_dir, indices
            )
        eval_ds = PackedEvalDataset(local, indices=indices, label_keep=label_keep)
        logger.info(f"Packed {split} loader for {self.dataset}: {local} ({len(eval_ds)})")
        generator = None
        worker_init_fn: Any = _worker_ignore_sigterm
        if seed is not None:
            split_seed = seed + {"train": 0, "valid": 1, "test": 2}.get(split_dir, 0)
            generator = torch.Generator()
            generator.manual_seed(split_seed)
            worker_init_fn = partial(_seed_worker, base_seed=split_seed)
        sampler: Any = None
        if (
            shuffle
            and split_dir == "train"
            and self.fast_min_train_samples_per_epoch is not None
            and len(eval_ds) < self.fast_min_train_samples_per_epoch
        ):
            sampler = CyclingPermutationSampler(
                len(eval_ds), self.fast_min_train_samples_per_epoch, generator
            )
            logger.info(
                f"Train subset of {len(eval_ds)} samples, {len(sampler)} per epoch "
                "(fast_min_train_samples_per_epoch)"
            )
        elif (
            shuffle
            and split_dir == "train"
            and self.fast_train_samples_per_epoch is not None
        ):
            sampler = torch.utils.data.RandomSampler(
                eval_ds,
                replacement=False,
                num_samples=min(self.fast_train_samples_per_epoch, len(eval_ds)),
                generator=generator,
            )
        return DataLoader(
            eval_ds,
            collate_fn=eval_collate_fn_variable_time,
            batch_size=batch_size,
            num_workers=self.num_workers,
            generator=generator if sampler is None else None,
            sampler=sampler,
            worker_init_fn=worker_init_fn,
            shuffle=shuffle if sampler is None else False,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            prefetch_factor=4 if self.num_workers > 0 else None,
        )

    def _packed_split_indices(self, split_dir: str, n: int) -> list[int] | None:
        """Kept (fast_keep_dir) and, for train, fraction-subsampled pack indices; None = all."""
        keep: np.ndarray | None = None
        if self.fast_keep_dir:
            path = os.path.join(self.fast_keep_dir, f"{split_dir}.npy")
            if os.path.exists(path):
                keep = np.sort(np.load(path).astype(np.int64))
                logger.info(f"fast_keep_dir: keeping {len(keep)}/{n} {split_dir} samples")
        if split_dir == "train" and (
            self.fast_train_fraction is not None or self.fast_train_count is not None
        ):
            keep = few_label_subset(
                np.arange(n) if keep is None else keep,
                self.fast_train_fraction,
                self.fast_subset_seed,
                self.fast_subset_group_size,
                count=self.fast_train_count,
            )
            logger.info(
                f"fast_train_fraction {self.fast_train_fraction} / fast_train_count "
                f"{self.fast_train_count}: {len(keep)} train samples "
                f"(seed {self.fast_subset_seed}, group {self.fast_subset_group_size})"
            )
        return None if keep is None else keep.tolist()

    def _packed_label_pixel_subset(
        self, local: str, split_dir: str, indices: list[int] | None
    ) -> tuple[list[int] | None, dict[int, np.ndarray] | None]:
        """Apply the few-shot labeled-pixel draw (train or capped val), if configured.

        Returns the samples that keep >= 1 labeled pixel and their kept flat positions
        ({pack index: positions}), or the inputs unchanged (label_keep None).
        """
        total: int | None = None
        per_class: int | None = None
        seed = 0
        if split_dir == "train":
            total = self.fast_train_label_pixels
            per_class = self.fast_label_pixels_per_class
            seed = self.fast_subset_seed
        elif split_dir == "valid":
            total = self.fast_val_label_pixels
            seed = self.fast_val_subset_seed
        if total is None and per_class is None:
            return indices, None
        labels_mm = np.load(os.path.join(local, "label.npy"), mmap_mode="r")
        cand = (
            np.arange(labels_mm.shape[0])
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        labels = np.asarray(labels_mm[cand])
        drawn = draw_label_pixels(labels, total=total, per_class=per_class, seed=seed)
        rows = sorted(drawn)
        label_keep = {int(cand[r]): drawn[r] for r in rows}
        kept_px = sum(len(v) for v in drawn.values())
        kept_lab = np.concatenate(
            [labels[r].reshape(-1)[drawn[r]] for r in rows]
        ) if rows else np.zeros(0, dtype=np.int64)
        cls, cnt = np.unique(kept_lab, return_counts=True)
        logger.info(
            f"label-pixel subset ({split_dir}, total={total}, per_class={per_class}, "
            f"seed={seed}): {kept_px} labeled px in {len(rows)}/{len(cand)} samples; "
            f"per class {dict(zip(cls.tolist(), cnt.tolist()))}"
        )
        if not rows:
            raise ValueError(f"label-pixel subset of {split_dir} kept no pixel")
        return [int(cand[r]) for r in rows], label_keep

    def _resolve_normalizer(self) -> EmbeddingNormalizer | None:
        """The configured (stateless) embedding normalization, or None for NONE."""
        mode = self.embedding_normalization
        if mode == EmbeddingNormalization.NONE:
            return None
        return EmbeddingNormalizer(mode=mode)

    def _get_embeddings(
        self,
        data_loader: DataLoader,
        is_train: bool,
        sample_transform: Any | None = None,
        normalizer: EmbeddingNormalizer | None = None,
        quantize: bool | None = None,
        diagnostics_out: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the embeddings for the given data loader.

        ``quantize=None`` defers to the task's ``quantize_embeddings``.
        """
        print(
            f"Getting embeddings for {self.dataset} with norm method {self.norm_method}"
        )
        if hasattr(self.trainer.train_module.model, "encoder"):
            model = self.trainer.train_module.model.encoder
        else:
            model = self.trainer.train_module.model

        if hasattr(model, "patch_size"):
            # For non-helios models we override the task patch size with the model patch size
            self.patch_size = model.patch_size
            logger.info(
                f"Using patch size {self.patch_size} for {self.dataset} with model patch size {model.patch_size} and task patch size {self.patch_size}"
            )
        else:
            logger.info(
                f"No patch size found from model for {self.dataset}, using task patch size {self.patch_size}"
            )

        # Superset of the kwargs the wrapper may need
        wrapper_kwargs = {
            "task_type": self.config.task_type,
            "patch_size": self.patch_size,
            "pooling_type": self.pooling_type,
            "concat_features": (self.probe_type == "attn_pool"),
            "use_pooled_tokens": self.use_pooled_tokens,
            "eval_on_encoder_tokens": self.eval_on_encoder_tokens,
            "eval_on_student_location_tokens": self.eval_on_student_location_tokens,
            "eval_student_dim": self.eval_student_dim,
            "use_center_token": self.use_center_token,
            "location_query_patch_size": self.location_query_patch_size,
        }
        model = get_eval_wrapper(model, **wrapper_kwargs)
        return get_embeddings(
            data_loader=data_loader,
            model=model,
            is_train=is_train,
            quantize=(self.quantize_embeddings if quantize is None else quantize),
            quantize_bits=self.quantize_bits,
            quantile_config=self.quantile_config,
            sample_transform=sample_transform,
            quantization_scheme=self.quantization_scheme,
            normalizer=normalizer,
            diagnostics_out=diagnostics_out,
        )

    def _val_embed_probe(self) -> EvalTaskResult:
        """Validate the model using embeddings and probe (knn or linear probe)."""
        logger.info(f"Validating {self.dataset} with {self.eval_mode}")
        logger.info(f"Getting train loader for {self.dataset}...")
        train_loader = self._get_data_loader("train", self.embedding_batch_size)
        logger.info(f"Getting val loader for {self.dataset}...")
        val_loader = self._get_data_loader("valid", self.embedding_batch_size)

        normalizer = self._resolve_normalizer()
        diagnostics: dict[str, float] | None = (
            {} if self.embedding_pipeline_diagnostics else None
        )

        start_time = time.time()
        logger.info(f"Getting train embeddings for {self.dataset}...")
        train_embeddings, train_labels = self._get_embeddings(
            train_loader,
            is_train=True,
            normalizer=normalizer,
            diagnostics_out=diagnostics,
        )
        logger.info(f"Train embeddings shape: {train_embeddings.shape}")
        logger.info(
            f"Train label counts: {torch.unique(train_labels, return_counts=True)}"
        )

        # Subsample train embeddings if configured
        if (
            self.max_train_samples
            and train_embeddings.shape[0] > self.max_train_samples
        ):
            logger.info(
                f"Subsampling train embeddings from {train_embeddings.shape[0]} "
                f"to {self.max_train_samples} (seed={self.max_train_samples_seed})"
            )
            generator = torch.Generator().manual_seed(self.max_train_samples_seed)
            indices = torch.randperm(train_embeddings.shape[0], generator=generator)[
                : self.max_train_samples
            ]
            train_embeddings = train_embeddings[indices]
            train_labels = train_labels[indices]

        logger.info(f"Getting val embeddings for {self.dataset}...")
        val_embeddings, val_labels = self._get_embeddings(
            val_loader, is_train=False, normalizer=normalizer
        )
        logger.info(f"Val embeddings shape: {val_embeddings.shape}")
        logger.info(f"Val label counts: {torch.unique(val_labels, return_counts=True)}")
        if self.run_on_test:
            logger.info(f"Getting test loader for {self.dataset}...")
            test_loader = self._get_data_loader("test", self.embedding_batch_size)
            logger.info(f"Getting test embeddings for {self.dataset}...")
            test_embeddings, test_labels = self._get_embeddings(
                test_loader, is_train=False, normalizer=normalizer
            )
            logger.info(f"Test embeddings shape: {test_embeddings.shape}")
            logger.info(
                f"Test label counts: {torch.unique(test_labels, return_counts=True)}"
            )
        else:
            test_embeddings, test_labels = None, None
        logger.info(
            f"Time to get embeddings for {self.dataset}: {time.time() - start_time:.2f}s"
        )

        logger.info(
            f"train embeddings shape for {self.dataset}: {train_embeddings.shape}"
        )
        logger.info(f"val embeddings shape for {self.dataset}: {val_embeddings.shape}")
        if test_embeddings is not None:
            logger.info(
                f"test embeddings shape for {self.dataset}: {test_embeddings.shape}"
            )
        logger.info(f"train labels shape for {self.dataset}: {train_labels.shape}")
        logger.info(f"val labels shape for {self.dataset}: {val_labels.shape}")
        if test_labels is not None:
            logger.info(f"test labels shape for {self.dataset}: {test_labels.shape}")

        if (
            self.quantize_embeddings
            and self.quantization_scheme != QuantizationScheme.TESSERA_PER_VECTOR
        ):
            logger.info(f"Dequantizing embeddings for {self.dataset}")
            if self.quantize_bits is not None and self.quantile_config is not None:
                # Percentile-based dequantization
                key = f"{self.quantize_bits}bit"
                midpoints = self.quantile_config[key]["midpoints"]
                train_embeddings = dequantize_embeddings_percentile(
                    train_embeddings, midpoints
                )
                val_embeddings = dequantize_embeddings_percentile(
                    val_embeddings, midpoints
                )
                if test_embeddings is not None:
                    test_embeddings = dequantize_embeddings_percentile(
                        test_embeddings, midpoints
                    )
            else:
                # Legacy power-based dequantization
                train_embeddings = dequantize_embeddings(train_embeddings)
                val_embeddings = dequantize_embeddings(val_embeddings)
                if test_embeddings is not None:
                    test_embeddings = dequantize_embeddings(test_embeddings)

        # Reduce embedding dimensionality via PCA if specified
        if self.embedding_dim is not None:
            original_dim = train_embeddings.shape[-1]
            logger.info(
                f"Reducing embeddings from {original_dim} to {self.embedding_dim} dims for {self.dataset}"
            )
            train_embeddings, val_embeddings, test_embeddings, variance_retained = (
                reduce_embedding_dim(
                    train_embeddings,
                    val_embeddings,
                    test_embeddings,
                    self.embedding_dim,
                )
            )
            logger.info(f"PCA variance retained: {variance_retained:.4f}")

        kwargs = {
            "config": self.config,
            "train_embeddings": train_embeddings,
            "train_labels": train_labels,
            "val_embeddings": val_embeddings,
            "val_labels": val_labels,
            "test_embeddings": test_embeddings,
            "test_labels": test_labels,
            "device": self.device,
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_seed": self.bootstrap_seed,
        }
        result = self.eval_function(**kwargs)  # type: ignore

        if diagnostics:
            # Measured on the train split's pipeline: raw_* is what the model
            # emitted, norm_* what normalization made of it, roundtrip_* what
            # the int8 round-trip cost. Logged next to the score so a
            # geometry/quantization problem is visible on the same run.
            logger.info(
                f"Embedding pipeline diagnostics for {self.dataset}: {diagnostics}"
            )
            result.embedding_diagnostics = diagnostics

        # After the assignment above, which would otherwise drop these.
        result.embedding_diagnostics.update(self._geometry_diagnostics(val_embeddings))

        if self.balanced_trial is not None:
            # Run here rather than inside the probe so the trials see exactly the
            # embeddings the probe saw -- past the int8 round-trip and any PCA --
            # and so no second forward pass is needed.
            trial_start = time.time()
            trial_result = run_balanced_trials(
                config=self.config,
                embeddings_by_split={
                    "train": train_embeddings,
                    "val": val_embeddings,
                    "test": test_embeddings,
                },
                labels_by_split={
                    "train": train_labels,
                    "val": val_labels,
                    "test": test_labels,
                },
                trial_config=self.balanced_trial,
                device=self.device or self.trainer.device,
            )
            result.extra_results.update(
                {
                    trial_task_name(self.evaluation_name, predictor): predictor_result
                    for predictor, predictor_result in trial_result.results.items()
                }
            )
            logger.info(
                f"Balanced trials for {self.dataset} took "
                f"{time.time() - trial_start:.2f}s"
            )

        if self.classifier_probes.names:
            # Same embeddings the host probe saw (post round-trip, post PCA),
            # same splits; only the readout differs.
            clf_start = time.time()
            clf_results = run_classifier_probes(
                config=self.config,
                train_embeddings=train_embeddings,
                train_labels=train_labels,
                val_embeddings=val_embeddings,
                val_labels=val_labels,
                test_embeddings=test_embeddings,
                test_labels=test_labels,
                probe_config=self.classifier_probes,
                primary_metric=self.primary_metric,
                primary_metric_class=self.primary_metric_class,
            )
            for predictor, (val_result, test_result) in clf_results.items():
                name = classifier_task_name(self.evaluation_name, predictor)
                result.extra_results[name] = val_result
                if test_result is not None:
                    result.extra_test_results[name] = test_result
            logger.info(
                f"Classifier probes for {self.dataset} took "
                f"{time.time() - clf_start:.2f}s"
            )

        # Free memory aggressively between evals
        del train_embeddings, train_labels, test_embeddings, test_labels
        del val_embeddings, val_labels
        torch.cuda.empty_cache()
        gc.collect()

        return result

    def _geometry_diagnostics(self, val_embeddings: torch.Tensor) -> dict[str, float]:
        """Geometry of the embeddings the probe just scored, as ``geom_*`` metrics.

        Logged alongside every KNN / linear-probe task so an accuracy trend can be
        read against the shape of the space that produced it: a task can regress
        either because the encoder lost information or because the surviving
        information moved into a direction the probe cannot use, and only the
        second shows up as rising ``geom_common_mode_frac`` / falling
        ``geom_centered_effective_rank``.

        Spatial tasks are mean-pooled to one vector per sample first, matching how
        image-level probes consume them. Diagnostics never fail an eval.
        """
        try:
            embeddings = val_embeddings.detach()
            if embeddings.ndim > 2:
                embeddings = embeddings.reshape(
                    embeddings.shape[0], -1, embeddings.shape[-1]
                ).mean(dim=1)
            return {
                f"geom_{k}": v
                for k, v in compute_embedding_diagnostics(embeddings).items()
            }
        except Exception:
            logger.warning(
                f"Embedding geometry diagnostics failed for {self.dataset}",
                exc_info=True,
            )
            return {}

    def _get_best_checkpoint_path(self) -> str:
        """Get the best checkpoint path."""
        best_checkpoint_path = os.path.join(
            self.trainer.save_folder,
            self.evaluation_name,
            f"lr{self.ft_lr}",
            "best.ckpt",
        )
        return best_checkpoint_path

    def _get_resume_checkpoint_path(self) -> str:
        """Get the resume checkpoint path for resumable training."""
        resume_checkpoint_path = os.path.join(
            self.trainer.save_folder,
            self.evaluation_name,
            f"lr{self.ft_lr}",
            "last.ckpt",
        )
        return resume_checkpoint_path

    def _val_finetune(self) -> EvalTaskResult:
        """Validate the model using finetuning."""
        logger.info(f"Validating {self.dataset} with finetune")

        train_loader = self._get_data_loader(
            "train", self.ft_batch_size, seed=self.finetune_seed, shuffle=True
        )
        val_loader = self._get_data_loader("valid", self.ft_batch_size)

        if self.run_on_test:
            test_loader = self._get_data_loader("test", self.ft_batch_size)
        else:
            test_loader = None
        extra_test_loaders: dict[str, DataLoader] = {}
        if self.run_on_test and self.fast_extra_test_indices and self.fast_pack_dir:
            extra_idx = np.load(self.fast_extra_test_indices).astype(np.int64).tolist()
            extra_test_loaders["testclean"] = self._get_packed_data_loader(
                "test", self.ft_batch_size, indices_override=extra_idx
            )

        # Use encoder if present
        if hasattr(self.trainer.train_module.model, "encoder"):
            model = self.trainer.train_module.model.encoder
        else:
            model = self.trainer.train_module.model

        original_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

        # Resolve patch size if model exposes it
        if hasattr(model, "patch_size"):
            logger.info(
                f"Using patch size {max(self.patch_size, model.patch_size)} for {self.dataset}\
                with model patch size {model.patch_size} and task patch size {self.patch_size}\
                (max of {self.patch_size} and {model.patch_size})"
            )
            # Use the max patch size of the model and the task
            self.patch_size = max(self.patch_size, model.patch_size)
        else:
            logger.info(
                f"No patch size found for {self.dataset}, using patch size {self.patch_size}"
            )

        # Skip task if best checkpoint already exists
        best_checkpoint_path = self._get_best_checkpoint_path()
        resume_checkpoint_path = self._get_resume_checkpoint_path()
        if os.path.exists(best_checkpoint_path):
            logger.info(
                f"Best checkpoint for {self.evaluation_name} already exists, "
                f"skipping finetuning and evaluating on the best checkpoint..."
            )

        if os.path.exists(resume_checkpoint_path):
            logger.info(
                f"Found resume checkpoint at {resume_checkpoint_path}, will resume training"
            )
        else:
            logger.info("No resume checkpoint found, starting fresh")

        result = run_finetune_eval(
            task_name=self.evaluation_name,
            task_config=self.config,
            trainer=self.trainer,
            model=model,
            device=self.device or self.trainer.device,
            lr=self.ft_lr,  # type: ignore
            epochs=self.epochs,
            patch_size=self.patch_size,
            pooling_type=self.pooling_type,
            use_pooled_tokens=self.use_pooled_tokens,
            eval_on_encoder_tokens=self.eval_on_encoder_tokens,
            location_query_patch_size=self.location_query_patch_size,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            seed=self.finetune_seed,
            best_checkpoint_path=best_checkpoint_path,
            resume_checkpoint_path=resume_checkpoint_path,
            primary_metric=self.primary_metric,
            primary_metric_class=self.primary_metric_class,
            ft_grad_accum_steps=self.ft_grad_accum_steps,
            head_type=self.ft_head_type,  # type: ignore[arg-type]
            linear_head_fix=self.ft_linear_head_fix,
            epoch_val_score_metrics=self.ft_epoch_val_score_metrics,
            use_dice_loss=self.use_dice_loss,
            random_flip_aug=self.ft_random_flip,
            llrd_decay=self.ft_llrd_decay,
            llrd_head_warmup=self.ft_llrd_head_warmup,
            head_warmup_epochs=self.ft_head_warmup_epochs,
            head_init_path=self.ft_head_init_path,
            eval_at_init=self.ft_eval_at_init,
            multilevel_blocks=self.ft_multilevel_blocks,
            use_center_token=self.use_center_token,
            extra_test_loaders=extra_test_loaders or None,
        )
        logger.info(
            f"Downstream evaluator {self.evaluation_name} val score: {result.val_result}, test score: {result.test_result}"
        )
        for name, extra in result.extra_test_results.items():
            logger.info(
                f"Downstream evaluator {self.evaluation_name} {name} test_clean score: {extra}"
            )
        model.load_state_dict(original_state)
        del original_state

        torch.cuda.empty_cache()
        gc.collect()
        return result

    def _val_embedding_diagnostics(self) -> EvalTaskResult:
        """Compute embedding diagnostics only (no downstream task)."""
        logger.info(f"Computing embedding diagnostics for {self.dataset}")
        data_loader = self._get_data_loader("train", self.embedding_batch_size)
        normalizer = self._resolve_normalizer()
        pipeline: dict[str, float] = {}
        embeddings, _ = self._get_embeddings(
            data_loader,
            is_train=False,
            normalizer=normalizer,
            diagnostics_out=pipeline,
        )
        logger.info(f"Embeddings shape for {self.dataset}: {embeddings.shape}")

        if embeddings.ndim >= 3:
            diagnostics = compute_spatial_embedding_diagnostics(embeddings)
        else:
            diagnostics = compute_embedding_diagnostics(embeddings)
        diagnostics.update(pipeline)
        logger.info(f"Embedding diagnostics for {self.dataset}: {diagnostics}")

        result = EvalTaskResult(val_result=None, test_result=None)
        result.embedding_diagnostics = diagnostics
        return result

    def val(self) -> EvalTaskResult:
        """Validate the model on the downstream task."""
        if self.eval_mode == EvalMode.EMBEDDING_DIAGNOSTICS:
            return self._val_embedding_diagnostics()
        elif self.eval_mode in (EvalMode.KNN, EvalMode.LINEAR_PROBE):
            return self._val_embed_probe()
        elif self.eval_mode == EvalMode.FINETUNE:
            return self._val_finetune()
        else:
            raise ValueError(f"Unsupported eval_mode: {self.eval_mode}")


def _make_other_prefix(prefix: str) -> str:
    """Turn 'eval' -> 'eval_other', 'eval/test' -> 'eval_other/test'."""
    parts = prefix.split("/", 1)
    parts[0] = parts[0] + "_other"
    return "/".join(parts)


# Name of the wandb metric that eval curves are plotted against. It equals the
# training step at which the evaluated checkpoint was saved. Both the in-loop
# evals (this callback) and the built-in beaker-job evals log on this x-axis so
# their curves share one directly-comparable axis in wandb -- rather than the
# in-loop evals landing on wandb's native per-run ``step`` while the beaker-job
# evals (a separate run) land on ``checkpoint_step``.
CHECKPOINT_STEP_METRIC = "checkpoint_step"

# Eval metric prefixes bound to the ``checkpoint_step`` x-axis.
EVAL_METRIC_PREFIXES = (
    "eval/*",
    "eval/test/*",
    "eval_other/*",
    "eval_other/test/*",
    "eval_time/*",
    "eval_embed_diagnostics/*",
)


def define_checkpoint_step_metrics(wandb_module: Any) -> None:
    """Tell wandb to plot the eval metric prefixes against ``checkpoint_step``.

    ``wandb_module`` is the live ``wandb`` handle (e.g. ``wandb_callback.wandb``).
    Safe to call once after the run is initialized.
    """
    wandb_module.define_metric(CHECKPOINT_STEP_METRIC)
    for metric_prefix in EVAL_METRIC_PREFIXES:
        wandb_module.define_metric(metric_prefix, step_metric=CHECKPOINT_STEP_METRIC)


def eval_result_log_dict(
    prefix: str, name: str, result: EvalResult
) -> dict[str, float]:
    """Build the wandb log dict for an EvalResult.

    Primary metric goes to ``{prefix}/{name}`` (e.g. ``eval/m_eurosat``).
    Non-primary metrics go to ``{prefix}_other/.../{name}/{metric_name}``.
    """
    other_prefix = _make_other_prefix(prefix)
    log_dict: dict[str, float] = {f"{prefix}/{name}": result.primary}
    for metric_name, metric_value in result.metrics.items():
        if metric_name == result.primary_metric_key:
            continue
        log_dict[f"{other_prefix}/{name}/{metric_name}"] = metric_value
    return log_dict


def extra_results_log_dict(
    extra_results: dict[str, EvalResult], prefix: str = "eval"
) -> dict[str, float]:
    """Build the wandb log dict for results produced by a different protocol.

    Each lands under its own synthetic task name via the ordinary key layout --
    ``{prefix}/{trial_task}`` for the primary metric, ``{prefix}_other/.../*``
    for the rest -- so the CSV export and the dashboards treat a balanced trial
    as just another task, with no special case and no way to read it as the host
    task's own number.

    Balanced trials are deliberately NOT logged under ``eval/test/``: their eval
    set is their own remainder, not our test split. The classifier probes do
    score the test split, and pass ``prefix="eval/test"`` for those results.
    """
    log_dict: dict[str, float] = {}
    for name, result in extra_results.items():
        log_dict.update(eval_result_log_dict(prefix, name, result))
    return log_dict


def _log_eval_result_to_wandb(
    wandb_callback: Any, prefix: str, name: str, result: EvalResult
) -> None:
    """Log an EvalResult to wandb using the shared key layout."""
    wandb_callback.wandb.log(eval_result_log_dict(prefix, name, result))


def _record_eval_result(
    trainer: Trainer, prefix: str, name: str, result: EvalResult
) -> None:
    """Record an EvalResult to trainer metrics."""
    other_prefix = _make_other_prefix(prefix)
    trainer.record_metric(f"{prefix}/{name}", result.primary)
    for metric_name, metric_value in result.metrics.items():
        if metric_name == result.primary_metric_key:
            continue
        trainer.record_metric(f"{other_prefix}/{name}/{metric_name}", metric_value)


@dataclass
class DownstreamEvaluatorCallback(Callback):
    """Runs in-loop evaluations periodically during training."""

    evaluators: list[DownstreamEvaluator] = field(default_factory=list)
    eval_on_startup: bool = False
    cancel_after_first_eval: bool = False
    run_on_test: bool = False
    n_bootstrap: int = 0
    bootstrap_seed: int = 42
    run_as_beaker_job: bool = False
    beaker_eval_module_path: str | None = None
    beaker_eval_clusters: list[str] | None = None
    beaker_eval_priority: str | None = None
    beaker_eval_extra_overrides: list[str] | None = None

    def _check_supported_modalities(self, evaluator: DownstreamEvaluator) -> bool:
        """Check if the evaluator is supported by the model."""
        task_supported_modalities = evaluator.config.supported_modalities
        logger.info(f"Task supported modalities: {task_supported_modalities}")
        task_instance_used_modalities = evaluator.input_modalities
        logger.info(f"Task instance used modalities: {task_instance_used_modalities}")
        if len(task_instance_used_modalities) == 0:
            task_instance_used_modalities = task_supported_modalities

        if not self.trainer.train_module.model.supports_multiple_modalities_at_once:
            if len(task_instance_used_modalities) > 1:
                return False

        does_model_support_all_task_instance_used_modalities = set(
            task_instance_used_modalities
        ).issubset(set(self.model_supported_modalities))
        return does_model_support_all_task_instance_used_modalities

    @property
    def model_supported_modalities(self) -> list[str]:
        """Get the supported modalities for the model."""
        if hasattr(self.trainer.train_module.model, "supported_modalities"):
            return self.trainer.train_module.model.supported_modalities
        elif hasattr(self.trainer.train_module.model, "encoder"):
            if hasattr(
                self.trainer.train_module.model.encoder, "supported_modality_names"
            ):
                return self.trainer.train_module.model.encoder.supported_modality_names
        else:
            logger.info(
                "Can't find a supported_modalities attribute; defaulting to all modalities."
            )
        return Modality.names()

    def _check_input_requirements(self, evaluator: DownstreamEvaluator) -> bool:
        """Check if the evaluator is supported by the model."""
        model = self.trainer.train_module.model

        # Check required modalities
        required_modalities_present = True
        if hasattr(model, "required_modalities"):
            required_modalities_present = set(model.required_modalities).issubset(
                set(evaluator.input_modalities)
            )

        # Check timeseries requirement
        has_timeseries = True
        if hasattr(model, "requires_timeseries") and model.requires_timeseries:
            has_timeseries = evaluator.config.timeseries

        return required_modalities_present and has_timeseries

    def _log_eval_results_to_logger_pretrain(
        self, evaluator: DownstreamEvaluator, result: EvalTaskResult
    ) -> None:
        """Log the evaluation results."""
        val_result = result.val_result
        test_result = result.test_result
        bootstrap_stats = result.bootstrap_stats

        # Log bootstrap statistics if available
        if bootstrap_stats:
            logger.info(
                f"Downstream evaluator {evaluator.evaluation_name} bootstrap stats: "
                f"mean={bootstrap_stats.get('mean', 'N/A'):.4f}, "
                f"std={bootstrap_stats.get('std', 'N/A'):.4f}, "
                f"95% CI=[{bootstrap_stats.get('ci_lower', 'N/A'):.4f}, "
                f"{bootstrap_stats.get('ci_upper', 'N/A'):.4f}]"
            )

        if val_result is not None:
            logger.info(
                f"Downstream evaluator {evaluator.evaluation_name} score: {val_result.primary} (metrics: {val_result.metrics})"
            )
        for name, extra_result in result.extra_results.items():
            logger.info(
                f"Downstream evaluator {name} score: {extra_result.primary} "
                f"(metrics: {extra_result.metrics})"
            )
        for name, extra_result in result.extra_test_results.items():
            logger.info(
                f"Downstream evaluator {name} test score: {extra_result.primary} "
                f"(metrics: {extra_result.metrics})"
            )
        if self.run_on_test and test_result is not None:
            logger.info(
                f"Downstream evaluator {evaluator.evaluation_name} test score: {test_result.primary} (metrics: {test_result.metrics})"
            )

    def _log_eval_results_to_wandb_pretrain(
        self, evaluator: DownstreamEvaluator, result: EvalTaskResult
    ) -> None:
        """Log the evaluation results to wandb."""
        wandb_callback = next(
            callback
            for callback in self.trainer._iter_callbacks()
            if isinstance(callback, OlmoEarthWandBCallback)
        )
        val_result = result.val_result
        test_result = result.test_result
        eval_time = result.eval_time
        bootstrap_stats = result.bootstrap_stats

        if wandb_callback.enabled:
            if val_result is not None:
                _log_eval_result_to_wandb(
                    wandb_callback, "eval", evaluator.evaluation_name, val_result
                )
            if result.extra_results:
                wandb_callback.wandb.log(extra_results_log_dict(result.extra_results))
            if self.run_on_test and result.extra_test_results:
                wandb_callback.wandb.log(
                    extra_results_log_dict(
                        result.extra_test_results, prefix="eval/test"
                    )
                )
            wandb_callback.wandb.log(
                {"eval_time/" + evaluator.evaluation_name: eval_time}
            )
            if result.embedding_diagnostics:
                wandb_callback.wandb.log(
                    {
                        f"eval_embed_diagnostics/{evaluator.evaluation_name}/{k}": v
                        for k, v in result.embedding_diagnostics.items()
                    }
                )

        # Separate finetune step metric per task
        if evaluator.eval_mode == EvalMode.FINETUNE:
            if wandb_callback.enabled:
                wandb_callback.wandb.define_metric(
                    f"{evaluator.evaluation_name}/*",
                    step_metric=f"{evaluator.evaluation_name}_step",
                )
                wandb_callback.wandb.log({f"{evaluator.evaluation_name}_step": 0})

        # Log test results and bootstrap stats independently of val validity.
        # Don't gate on `test_result.primary >= 0` — for regression tasks with
        # neg-RMSE primary, valid test values are always negative.
        test_valid = test_result is not None
        if wandb_callback.enabled and test_valid:
            if bootstrap_stats:
                wandb_callback.wandb.log(
                    {
                        f"eval/test/{evaluator.evaluation_name}_bootstrap_mean": bootstrap_stats.get(
                            "mean"
                        ),
                        f"eval/test/{evaluator.evaluation_name}_bootstrap_std": bootstrap_stats.get(
                            "std"
                        ),
                        f"eval/test/{evaluator.evaluation_name}_bootstrap_ci_lower": bootstrap_stats.get(
                            "ci_lower"
                        ),
                        f"eval/test/{evaluator.evaluation_name}_bootstrap_ci_upper": bootstrap_stats.get(
                            "ci_upper"
                        ),
                    }
                )
            if self.run_on_test and test_result is not None:
                _log_eval_result_to_wandb(
                    wandb_callback, "eval/test", evaluator.evaluation_name, test_result
                )

    def pre_train(self) -> None:
        """Run the evaluators on startup."""
        # Bind eval metrics to the shared ``checkpoint_step`` x-axis so in-loop
        # eval curves line up with the built-in beaker-job evals (which log on the
        # same axis from a separate run). Only needed for in-loop (non-beaker)
        # evals; the beaker-job path defines these metrics in its own run.
        if not self.run_as_beaker_job:
            wandb_callback = self._get_wandb_callback()
            if (
                wandb_callback is not None
                and wandb_callback.enabled
                and get_rank() == 0
            ):
                define_checkpoint_step_metrics(wandb_callback.wandb)

        if self.eval_on_startup and self.run_as_beaker_job:
            supported = [
                evaluator
                for evaluator in self.evaluators
                if self._check_supported_modalities(evaluator)
            ]
            if supported:
                # Evaluates the checkpoint at the (possibly resumed) current step;
                # skipped inside the launcher if no such checkpoint exists yet.
                self._launch_beaker_eval_job(
                    self.step, [evaluator.evaluation_name for evaluator in supported]
                )
        elif self.eval_on_startup:
            logger.info(f"Running {len(self.evaluators)} evaluators on startup.")

            for evaluator in self.evaluators:
                if not self._check_supported_modalities(evaluator):
                    logger.info(
                        f"Skipping {evaluator.evaluation_name} because it requires a modality that is not supported by the model"
                    )
                    continue
                if not self._check_input_requirements(evaluator):
                    logger.info(
                        f"Skipping {evaluator.evaluation_name} because it doesn't match input requirements of the model"
                    )
                    continue
                result = self._perform_eval(evaluator)
                self._log_eval_results_to_logger_pretrain(evaluator, result)
                self._log_eval_results_to_wandb_pretrain(evaluator, result)

        if self.cancel_after_first_eval:
            self.trainer.cancel_run(
                "Cancelled from evaluator callback since 'cancel_after_first_eval' is set",
                no_sync=True,  # 'no_sync' because we're calling this from all ranks at the same time.
            )

    def _is_due(self, evaluator: DownstreamEvaluator) -> bool:
        """Whether ``evaluator`` is scheduled to run at the current step."""
        eval_interval_steps = self.trainer.convert_duration_to_steps(
            evaluator.eval_interval
        )
        return self.step > 1 and self.step % eval_interval_steps == 0

    def post_step(self) -> None:
        """Run the evaluators in-loop."""
        if self.run_as_beaker_job:
            due = [
                evaluator
                for evaluator in self.evaluators
                if self._is_due(evaluator)
                and self._check_supported_modalities(evaluator)
            ]
            if due:
                self._launch_beaker_eval_job(
                    self.step, [evaluator.evaluation_name for evaluator in due]
                )
            return

        for evaluator in self.evaluators:
            if not self._is_due(evaluator):
                continue
            if not self._check_supported_modalities(evaluator):
                logger.info(
                    f"Skipping {evaluator.evaluation_name} because it requires a modality that is not supported by the model"
                )
                continue
            self._perform_eval(evaluator)

    def _get_wandb_callback(self) -> OlmoEarthWandBCallback | None:
        """Return the wandb callback if one is registered."""
        return next(
            (
                callback
                for callback in self.trainer._iter_callbacks()
                if isinstance(callback, OlmoEarthWandBCallback)
            ),
            None,
        )

    def _permanent_save_interval(self) -> int | None:
        """Permanent-checkpoint interval (in steps) of the trainer's checkpointer.

        Beaker-job evals load a *saved* checkpoint at their eval step, but only
        permanent checkpoints (saved every ``save_interval`` steps) survive -- a
        single ephemeral checkpoint is kept at a time and deleted well before a
        queued eval job runs. This lets ``_launch_beaker_eval_job`` skip steps that
        will not have a durable checkpoint. Returns ``None`` if no enabled
        checkpointer is found (caller then falls back to the launcher's on-disk
        existence check).
        """
        checkpointer = next(
            (
                callback
                for callback in self.trainer._iter_callbacks()
                if isinstance(callback, CheckpointerCallback)
            ),
            None,
        )
        if checkpointer is None or not getattr(checkpointer, "enabled", True):
            return None
        return checkpointer.save_interval

    def _launch_beaker_eval_job(self, step: int, task_names: list[str]) -> None:
        """Launch a Beaker job to evaluate the checkpoint at ``step``.

        Runs only on rank 0 and never blocks training: it spawns a launcher
        subprocess that submits the eval experiment and returns immediately. The
        eval job evaluates the saved checkpoint (so it does not touch the live
        training model) and logs metrics on a ``checkpoint_step`` wandb x-axis.

        Note: the spawned job rebuilds its evaluators from the canonical eval task
        set, then filters to ``task_names`` -- so the task names used in the in-loop
        config must match those known to the eval job for the filter to select them.
        """
        # Importing lazily keeps the (optional) beaker dependency and import cost out
        # of the module-load path.
        from olmoearth_pretrain.internal.loop_eval_launch import (
            launch_checkpoint_eval_job,
            resolve_parent_priority,
        )

        if get_rank() != 0:
            return

        # The eval job loads the saved checkpoint at ``step``, but only permanent
        # checkpoints persist long enough for a queued Beaker job to load them
        # (ephemeral checkpoints are rotated out within a few hundred steps). If
        # ``step`` will not have a permanent checkpoint, skip the launch instead of
        # spawning a job that will crash with "No step directories found" once the
        # ephemeral checkpoint is gone.
        save_interval = self._permanent_save_interval()
        if save_interval is not None and step % save_interval != 0:
            logger.warning(
                "Skipping in-loop Beaker eval launch for step %d: it is not a "
                "permanent checkpoint step (checkpointer save_interval=%d). Set the "
                "evaluator eval_interval to a multiple of %d so a durable checkpoint "
                "exists for the eval job to load.",
                step,
                save_interval,
                save_interval,
            )
            return

        module_path = self.beaker_eval_module_path or os.environ.get(
            "TRAIN_SCRIPT_PATH"
        )
        if not module_path:
            logger.warning(
                "run_as_beaker_job is set but no module path is available "
                "(set beaker_eval_module_path or the TRAIN_SCRIPT_PATH env var); "
                "skipping eval launch for step %d.",
                step,
            )
            return

        clusters = self.beaker_eval_clusters
        if not clusters:
            env_clusters = os.environ.get("OE_LOOP_EVAL_CLUSTERS")
            clusters = (
                [c.strip() for c in env_clusters.split(",") if c.strip()]
                if env_clusters
                else None
            )
        if not clusters:
            logger.warning(
                "run_as_beaker_job is set but no clusters are available "
                "(set beaker_eval_clusters or the OE_LOOP_EVAL_CLUSTERS env var); "
                "skipping eval launch for step %d.",
                step,
            )
            return

        priority = self.beaker_eval_priority or resolve_parent_priority()

        save_folder = str(self.trainer.save_folder)
        wandb_callback = self._get_wandb_callback()
        train_run_name = (
            wandb_callback.name
            if wandb_callback is not None and wandb_callback.name
            else os.path.basename(save_folder.rstrip("/"))
        )

        # Beaker rejects experiment names longer than 128 chars. The launcher
        # (common.build_launch_config) turns ``run_name`` into the experiment name
        # ``{run_name}-evaluate-{8-char-uuid}`` (18 chars of suffix), so cap the eval
        # run name accordingly. The ``_eval_step{step}`` suffix is kept intact (each
        # step must map to a distinct job); only the train-run-name prefix is
        # truncated, and the trailing uuid still guarantees uniqueness.
        step_suffix = f"_eval_step{step}"
        max_run_name_len = _BEAKER_MAX_NAME_LEN - _BEAKER_LAUNCH_NAME_SUFFIX_LEN
        max_prefix_len = max_run_name_len - len(step_suffix)
        eval_run_name = f"{train_run_name[:max_prefix_len]}{step_suffix}"
        if len(eval_run_name) < len(train_run_name) + len(step_suffix):
            logger.warning(
                "Truncated in-loop eval experiment name to fit Beaker's %d-char "
                "limit (train run name %r is too long); using %r.",
                _BEAKER_MAX_NAME_LEN,
                train_run_name,
                eval_run_name,
            )

        launch_checkpoint_eval_job(
            module_path=module_path,
            checkpoint_dir=save_folder,
            step=step,
            cluster=clusters[0],
            run_name=eval_run_name,
            priority=priority,
            tasks_to_run=task_names,
            wandb_project=(
                wandb_callback.project if wandb_callback is not None else None
            ),
            wandb_entity=(
                wandb_callback.entity if wandb_callback is not None else None
            ),
            # Group all of this run's eval jobs together (and alongside training).
            wandb_group=train_run_name,
            # All eval steps log to one consolidated wandb run (resumed via the
            # shared runid file set in launch_checkpoint_eval_job), keyed on
            # checkpoint_step -- instead of a separate run per eval step.
            wandb_run_name=f"{train_run_name}_loop_evals",
            # Collect all of this run's eval experiments into one Beaker group
            # (same name as the consolidated wandb run) to declutter the console.
            beaker_group=f"{train_run_name}_loop_evals",
            extra_overrides=self.beaker_eval_extra_overrides,
            log_dir=os.path.join(save_folder, "loop_eval_launch_logs"),
        )

    def _perform_eval(self, evaluator: DownstreamEvaluator) -> EvalTaskResult:
        """Run the evaluator."""
        logger.info(f"Running {evaluator.evaluation_name} evaluations...")

        # Record the checkpoint step alongside the eval metrics so they share the
        # ``checkpoint_step`` x-axis with the built-in beaker-job evals. It is
        # numerically equal to the training step, so existing curves are unchanged.
        self.trainer.record_metric(CHECKPOINT_STEP_METRIC, self.step)

        start_time = time.monotonic()
        result = evaluator.val()

        val_result = result.val_result
        test_result = result.test_result
        bootstrap_stats = result.bootstrap_stats

        # Record validation metrics
        if val_result is not None:
            _record_eval_result(
                self.trainer, "eval", evaluator.evaluation_name, val_result
            )

        if self.run_on_test and test_result is not None:
            _record_eval_result(
                self.trainer, "eval/test", evaluator.evaluation_name, test_result
            )

        # Log bootstrap statistics if available
        if bootstrap_stats:
            self.trainer.record_metric(
                f"eval/test/{evaluator.evaluation_name}_bootstrap_mean",
                bootstrap_stats.get("mean"),
            )
            self.trainer.record_metric(
                f"eval/test/{evaluator.evaluation_name}_bootstrap_std",
                bootstrap_stats.get("std"),
            )
            self.trainer.record_metric(
                f"eval/test/{evaluator.evaluation_name}_bootstrap_ci_lower",
                bootstrap_stats.get("ci_lower"),
            )
            self.trainer.record_metric(
                f"eval/test/{evaluator.evaluation_name}_bootstrap_ci_upper",
                bootstrap_stats.get("ci_upper"),
            )
        if result.embedding_diagnostics:
            for metric_name, metric_value in result.embedding_diagnostics.items():
                self.trainer.record_metric(
                    f"eval_embed_diagnostics/{evaluator.evaluation_name}/{metric_name}",
                    metric_value,
                )

        eval_time = time.monotonic() - start_time
        self.trainer.record_metric(f"eval_time/{evaluator.evaluation_name}", eval_time)
        logger.info(
            f"Finished {evaluator.evaluation_name} evaluations in {eval_time:.1f} seconds."
        )

        result.eval_time = eval_time
        return result


@dataclass
class DownstreamEvaluatorCallbackConfig(CallbackConfig):
    """Config for the downstream evaluator callback."""

    tasks: dict[str, DownstreamTaskConfig]
    enabled: bool = True
    # Whether to run the evaluators on startup
    eval_on_startup: bool = False
    # Whether to cancel the training after the first evaluation
    # This combined with ``eval_on_startup=True`` is useful if you just want to run in-loop evals
    # without training any longer.
    cancel_after_first_eval: bool = False
    tasks_to_run: list[str] | None = None
    # whether to run the evaluators on the val set only (=False) or on the test and val set (=True)
    run_on_test: bool = False
    filter_for_eval_mode: EvalMode | None = None
    # Bootstrap sampling for uncertainty estimation (applies to KNN and Linear Probe)
    n_bootstrap: int = 0  # Number of bootstrap samples (0 = no bootstrap)
    bootstrap_seed: int = 42  # Random seed for bootstrap sampling

    # --- Run evals as separate Beaker jobs (instead of inline, blocking training) ---
    # When True, an eval that comes due launches a Beaker job (via
    # checkpoint_sweep_evals.py) that evaluates the just-saved checkpoint, and the
    # training loop continues without running the eval inline. Requires that a
    # checkpoint exists at the eval step, so eval_interval should be a multiple of the
    # checkpointer save_interval.
    run_as_beaker_job: bool = False
    # Module path used to rebuild the model/train-module config in the eval job
    # (passed as TRAIN_SCRIPT_PATH). Falls back to the $TRAIN_SCRIPT_PATH env var.
    beaker_eval_module_path: str | None = None
    # Cluster(s) the eval job may run on. The first is used as the launch positional.
    # Falls back to $OE_LOOP_EVAL_CLUSTERS (comma-separated) if unset.
    beaker_eval_clusters: list[str] | None = None
    # Priority for the eval job. None -> match the running training job's priority.
    beaker_eval_priority: str | None = None
    # Extra CLI overrides appended verbatim to the eval launch command.
    beaker_eval_extra_overrides: list[str] | None = None

    def verify_input_modalities(
        self, task: DownstreamTaskConfig, config: EvalDatasetConfig
    ) -> None:
        """Verify the input modality configuration for a task."""
        # Make sure input_modalities contains only unique modalities
        if len(task.input_modalities) != len(set(task.input_modalities)):
            raise ValueError(
                f"input_modalities must contain unique modalities, got {task.input_modalities}"
            )
        if not set(task.input_modalities).issubset(set(config.supported_modalities)):
            raise ValueError(
                f"input_modalities must be a subset of supported_modalities, got {task.input_modalities} and {config.supported_modalities}"
            )

    def build(self, trainer: Trainer) -> Callback | None:
        """Build the downstream evaluator callback."""
        if not self.enabled:
            return None

        evaluators: list[DownstreamEvaluator] = []
        # Check that probe_lr is set for segmentation tasks
        for evaluation_name, task in self.tasks.items():
            if (
                self.tasks_to_run is not None
                and evaluation_name not in self.tasks_to_run
            ):
                logger.info(
                    f"Skipping {evaluation_name} because it is not in the tasks_to_run list"
                )
                continue
            if (
                self.filter_for_eval_mode is not None
                and task.eval_mode != self.filter_for_eval_mode
            ):
                logger.info(
                    f"Skipping {evaluation_name} because it is not in the filter_for_eval_mode list"
                )
                continue

            if task.h5py_dir is not None and not UPath(task.h5py_dir).exists():
                raise FileNotFoundError(
                    f"h5py_dir for eval task '{evaluation_name}' does not exist: "
                    f"{task.h5py_dir}. Pretrain-subset eval snapshots are created "
                    f"by scripts/tools/20260611_snapshot_pretrain_eval_subset.py "
                    f"and must match the path constants in "
                    f"olmoearth_pretrain/internal/all_evals.py."
                )

            config = dataset_to_config(task.dataset)
            if (
                config.task_type
                in (
                    TaskType.SEGMENTATION,
                    TaskType.PER_PIXEL_REGRESSION,
                    TaskType.WINDOW_REGRESSION,
                )
                and task.eval_mode != EvalMode.EMBEDDING_DIAGNOSTICS
            ):
                if task.probe_lr is None and task.ft_lr is None:
                    raise ValueError(
                        f"probe_lr and ft_lr cannot both be None for {task.dataset}"
                    )

            self.verify_input_modalities(task, config)
            # Sort to ensure consistent order
            task.input_modalities.sort()
            logger.info(f"Adding {evaluation_name} with eval mode {task.eval_mode}")
            evaluators.append(
                DownstreamEvaluator(
                    evaluation_name=evaluation_name,
                    task=task,
                    trainer=trainer,
                    device=trainer.device,
                    run_on_test=self.run_on_test,
                    n_bootstrap=self.n_bootstrap,
                    bootstrap_seed=self.bootstrap_seed,
                )
            )
        return DownstreamEvaluatorCallback(
            evaluators=evaluators,
            eval_on_startup=self.eval_on_startup,
            cancel_after_first_eval=self.cancel_after_first_eval,
            run_on_test=self.run_on_test,
            n_bootstrap=self.n_bootstrap,
            bootstrap_seed=self.bootstrap_seed,
            run_as_beaker_job=self.run_as_beaker_job,
            beaker_eval_module_path=self.beaker_eval_module_path,
            beaker_eval_clusters=self.beaker_eval_clusters,
            beaker_eval_priority=self.beaker_eval_priority,
            beaker_eval_extra_overrides=self.beaker_eval_extra_overrides,
        )
