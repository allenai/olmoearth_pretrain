"""OlmoEarth Pretrain DataLoader."""

import faulthandler
import functools
import logging
import math
import multiprocessing as mp
import signal
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from olmo_core.data.data_loader import DataLoaderBase
from olmo_core.data.utils import get_rng, memmap_to_write
from olmo_core.distributed.utils import (
    barrier,
    get_fs_local_rank,
    get_rank,
    get_world_size,
)
from olmo_core.utils import get_default_device
from torch.utils.data import default_collate
from upath import UPath

from olmoearth_pretrain._compat import deprecated_class_alias as _deprecated_class_alias
from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.collate import (
    collate_double_masked_batched,
    collate_single_masked_batched,
)
from olmoearth_pretrain.data.concat import OlmoEarthConcatDataset
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import (
    GetItemArgs,
    OlmoEarthDataset,
    OlmoEarthSample,
    compute_bandset_rates,
    subset_sample_default,
)
from olmoearth_pretrain.data.transform import Transform, TransformConfig
from olmoearth_pretrain.nn.tokenization import TokenizationConfig
from olmoearth_pretrain.train.masking import MaskingConfig, MaskingStrategy

logger = logging.getLogger(__name__)

# All-token budget handed to the dataset when shapes come from an encoder token budget.
_UNLIMITED_TOKEN_BUDGET = 1 << 30


def _worker_ignore_sigterm(worker_id: int) -> None:
    """Make dataloader workers ignore SIGTERM.

    On preemption, torchrun delivers SIGTERM to each rank's whole process group,
    including dataloader workers. If the workers die, PyTorch's SIGCHLD watchdog
    raises a RuntimeError in the middle of the training step, which crashes ranks
    asymmetrically mid-NCCL-collective and prevents olmo-core's graceful cancel
    from running (stuck ranks then get SIGKILLed, which can leave GPUs in a bad
    state). Workers must instead stay alive until the parent shuts them down.

    Also dump the worker's Python stacks to stderr on SIGUSR1, which the eval
    hang watchdog sends when a loader stops making progress.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)


class OlmoEarthDataLoader(DataLoaderBase):
    """OlmoEarth Pretrain dataloader.

    This dataloader is adapted from OLMo-core's TextDataLoaderBase and NumpyDataLoaderBase,
    incorporating their core functionality for DDP, multi-threading, and multi-processing.
    """

    def __init__(
        self,
        dataset: OlmoEarthDataset | OlmoEarthConcatDataset,
        work_dir: UPath,
        global_batch_size: int,
        min_patch_size: int,
        max_patch_size: int,
        sampled_hw_p_list: list[int],
        token_budget: int | None = None,
        time_priority_prob: float = 0.0,
        temporal_bias: float = 0.0,
        min_tokens_per_instance: int = 0,
        max_timesteps: int = 12,
        tile_size: int = 128,
        max_location_queries: int | None = None,
        encoder_token_budget: int | None = None,
        min_encoder_tokens: int = 0,
        max_num_visible: int | None = None,
        encoder_budget_half_t: bool = False,
        sync_shapes_across_ranks: bool = False,
        num_kept_modalities_choices: list[int] | None = None,
        batch_per_sub_dataset: bool = False,
        sampling_group_fractions: dict[str, float] | None = None,
        fine_factor_choices: list[int] | None = None,
        fine_factor_probs: list[float] | None = None,
        max_fine_grid: int | None = None,
        dp_world_size: int = 1,
        dp_rank: int = 0,
        fs_local_rank: int = 0,
        seed: int = 0,
        shuffle: bool = True,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        collator: Callable = default_collate,
        target_device_type: str = "cpu",
        drop_last: bool = True,
        persistent_workers: bool = True,
        multiprocessing_context: str = "spawn",
        num_dataset_repeats_per_epoch: int = 1,
        # Dataloader-side masking
        transform: Transform | None = None,
        masking_strategy: MaskingStrategy | None = None,
        masking_strategy_b: MaskingStrategy | None = None,
        num_masked_views: int = 1,
        tokenization_config: TokenizationConfig | None = None,
    ):
        """Initialize the OlmoEarthDataLoader.

        The dataloader is responsible for subsetting our 128x128 24-timestep tiles.
        For a sampled patch size, we subset a spatiotemporal grid so that
        the number of tokens is <= token_budget and >= min_tokens_per_instance. Given
        this constraint, we use the following subsetting logic per microbatch:

        1. Define all possible grid sizes (hw, t) combinations that fit within the budget.
            Given the patch size we restrict hw so that hw * p is <= than the
            total 128x128 chip). We also restrict t to be <= max_timesteps
        2. with probability time_priority_prob, decide whether to sample timesteps or
            grid size.
            If sampling timesteps:
                i.  Sample some timestep t (from our possible timesteps, defined in step 1)
                ii. Sample some grid size hw which fits within this token budget and
                    yields at least min_tokens_per_instance
            If sampling grid size:
                i. Sample some grid size hw where there are timesteps that fit the min / max budgets
                ii. Sample a timestep t that respects the min / max budget
            In both the grid size and timestep sampling, we prefer more timesteps with a bias
            defined by temporal_bias.
        Decode only modalities are excluded from the token budget calculations.

        Args:
            dataset: The dataset to load from.
            work_dir: The working directory for storing indices.
            global_batch_size: The global batch size across all workers.
            min_patch_size: Minimum patch size for training.
            max_patch_size: Maximum patch size for training.
            sampled_hw_p_list: List of possible height/width in patches to sample.
            token_budget: Optional token budget per instance.
            time_priority_prob: Given a token burdget, we can either sample the a grid size
                and then find timesteps that fit this budget , or vice versa.
                time_priority_prob defines how often we sample a number of timesteps and
                find grid sizes that fit this budget. 1 - time_priority_prob is how often
                we start by sampling the grid size.
            temporal_bias: Skews the timestep draw toward the maximum of its feasible
                window; timesteps are sampled with weight ``t ** temporal_bias``. 0.0
                larger values favour fuller sequences
            min_tokens_per_instance: Minimum token count a sampled shape must cost.
                Shapes below the floor are excluded. 0 disables the floor.
            max_timesteps: Maximum number of timesteps a sample can contribute.
            tile_size: Spatial extent (in base-resolution pixels) of a training tile.
                Used to bound the sampled grid so ``sampled_hw_p * patch_size`` fits.
                A sub-dataset's own ``tile_size`` overrides it for its batches.
            batch_per_sub_dataset: Draw every global batch from a single sub-dataset of
                an OlmoEarthConcatDataset (batches are shuffled across sub-datasets;
                each sub-dataset's tail that does not fill a batch is dropped). Each
                batch then uses its sub-dataset's tile_size and token accounting
                (absent_modalities are left out of the budget). Required when the
                sub-datasets differ in tile_size or absent_modalities. A
                sub-dataset's ``patch_sizes`` replace the loader's patch sizes for its
                batches.
            sampling_group_fractions: With batch_per_sub_dataset, the share of each
                epoch's batches drawn from each sampling group (sub-datasets name their
                group with ``sampling_group``; within a group, batches are split by
                sub-dataset size). The epoch keeps the unweighted number of batches; a
                group drawn more often than its size allows repeats samples (fresh
                permutations), one drawn less often uses a random subset. None draws
                every sub-dataset in proportion to its size.
            max_location_queries: Per-sample location-query budget. If set, every rank batch
                also draws a ``location_query_patch_size`` next to its patch size: uniform
                among the divisors ``s`` of the patch size whose query count
                ``(sampled_hw_p * patch_size / s) ** 2`` fits the budget (``s ==
                patch_size``, one location query per token, is always allowed). None leaves
                it None (one location query per token).
            encoder_token_budget: If set, budget the ONLINE-ENCODER tokens instead of all
                tokens (``token_budget`` is then ignored for shapes). Every rank batch draws a
                visible band-set count ``e ~ U{1..max_num_visible}``, sizes its (grid, t) so
                ``e * hw^2 * ceil(t / 2) <= encoder_token_budget`` (an upper bound on what a
                masking strategy that encodes half of each visible band set's tokens, or the
                encode half of its timesteps, can show the encoder), and hands ``e`` to the
                masking strategy (``apply_mask(..., num_visible=e)``).
            min_encoder_tokens: Floor for the same encoder-token count (0 disables).
            max_num_visible: Largest visible band-set count drawn (the number of
                encode-decode band sets minus one). Required with encoder_token_budget.
            encoder_budget_half_t: size shapes by ``e * hw^2 * t / 2`` (no ceil) instead,
                so ``e = 2`` with budget ``B`` and floor ``F`` gives exactly the all-token
                shapes of ``hw^2 * t <= B`` / ``>= F`` (time mode with odd ``t`` may then
                encode up to ``e * hw^2 / 2`` tokens over the budget).
            sync_shapes_across_ranks: seed the per-batch shape draws (patch size, grid,
                t, visible count, kept count, location-query patch size) without the dp
                rank, so all ranks use the same shape at each step (data indices and
                masking stay per rank). Avoids the step waiting on whichever rank drew
                the most expensive shape.
            num_kept_modalities_choices: If set (e.g. ``[3, 4]``), every rank batch draws
                ``k`` uniformly from these and each of its samples keeps a uniform random
                subset of at most ``k`` of its present budgeted modalities (the others are
                dropped as if absent from the sample). The (grid, t) shape is sized for
                ``k`` single-band-set space-time modalities: ``k * hw^2 * t <=
                token_budget`` (and ``>= min_tokens_per_instance``), so with fewer
                modalities kept the crops are larger. Every budgeted (not decode-only)
                training modality must have exactly one band set.
            fine_factor_choices: If set (e.g. ``[1, 2, 3, 4]``), every rank batch of a
                sub-dataset with a fixed-input (``token_pixels``) modality draws a fine
                factor ``m`` from these (with ``fine_factor_probs``, else uniformly): the
                fixed-input modalities get ``m x m`` tokens per base token, i.e. a
                ``(sampled_hw_p * m)^2`` token grid nested in the base grid. The
                (grid, t) shape is still sized on the base grid; the masking strategy
                bounds the visible / predicted fine tokens. Other batches use ``m = 1``.
            fine_factor_probs: Probabilities of ``fine_factor_choices``.
            max_fine_grid: Largest fine grid side ``sampled_hw_p * m`` (grids above it
                are not candidates for the drawn ``m``; ``m`` falls back to 1 if none
                fits).
            dp_world_size: Data parallel world size.
            dp_rank: Data parallel rank.
            fs_local_rank: File system local rank.
            seed: Random seed.
            shuffle: Whether to shuffle the data.
            num_workers: Number of dataloader workers.
            prefetch_factor: Prefetch factor for dataloader.
            collator: Collation function.
            target_device_type: Target device type ("cpu" or "cuda").
            drop_last: Whether to drop the last incomplete batch.
            persistent_workers: Whether to keep workers alive between epochs.
            multiprocessing_context: Multiprocessing context ("spawn" or "forkserver").
            num_dataset_repeats_per_epoch: Number of times to repeat the dataset per epoch.
            transform: Optional transform to apply in the dataloader workers.
            masking_strategy: Masking strategy to apply in the dataloader workers.
            masking_strategy_b: Optional second masking strategy for Galileo-style training.
            num_masked_views: Number of masked views to return (1=single, 2=double).
            tokenization_config: Optional tokenization config for custom band groupings.
        """
        super().__init__(
            work_dir=work_dir,
            global_batch_size=global_batch_size,
            dp_world_size=dp_world_size,
            dp_rank=dp_rank,
            fs_local_rank=fs_local_rank,
        )
        self.dataset = dataset
        self.min_patch_size = min_patch_size
        self.max_patch_size = max_patch_size
        if token_budget is None:
            logger.warning("No token budget provided ALL PIXELS WILL BE USED")
        self.token_budget = token_budget
        self.patch_sizes = np.arange(min_patch_size, max_patch_size + 1)
        self.sampled_hw_p_list = sampled_hw_p_list
        self.time_priority_prob = time_priority_prob
        self.temporal_bias = temporal_bias
        self.min_tokens_per_instance = min_tokens_per_instance
        self.max_timesteps = max_timesteps
        self.tile_size = tile_size
        self.batch_per_sub_dataset = batch_per_sub_dataset
        if sampling_group_fractions is not None:
            if not batch_per_sub_dataset:
                raise ValueError("sampling_group_fractions needs batch_per_sub_dataset")
            if any(f < 0 for f in sampling_group_fractions.values()) or not any(
                f > 0 for f in sampling_group_fractions.values()
            ):
                raise ValueError(
                    f"sampling_group_fractions must be >= 0 with a positive one, got "
                    f"{sampling_group_fractions}"
                )
        self.sampling_group_fractions = sampling_group_fractions
        if max_location_queries is not None and max_location_queries < 1:
            raise ValueError(
                f"max_location_queries must be positive, got {max_location_queries}"
            )
        self.max_location_queries = max_location_queries
        if encoder_token_budget is not None and (
            max_num_visible is None or max_num_visible < 1
        ):
            raise ValueError("encoder_token_budget needs max_num_visible >= 1")
        self.encoder_token_budget = encoder_token_budget
        self.min_encoder_tokens = min_encoder_tokens
        self.max_num_visible = max_num_visible
        self.encoder_budget_half_t = encoder_budget_half_t
        self.sync_shapes_across_ranks = sync_shapes_across_ranks
        if fine_factor_choices is not None:
            if not fine_factor_choices or min(fine_factor_choices) < 1:
                raise ValueError(
                    f"fine_factor_choices must be positive, got {fine_factor_choices}"
                )
            if fine_factor_probs is not None and (
                len(fine_factor_probs) != len(fine_factor_choices)
                or abs(sum(fine_factor_probs) - 1) > 1e-6
            ):
                raise ValueError(
                    f"fine_factor_probs {fine_factor_probs} must match "
                    f"fine_factor_choices {fine_factor_choices} and sum to 1"
                )
        elif fine_factor_probs is not None:
            raise ValueError("fine_factor_probs needs fine_factor_choices")
        self.fine_factor_choices = fine_factor_choices
        self.fine_factor_probs = fine_factor_probs
        self.max_fine_grid = max_fine_grid
        if num_kept_modalities_choices is not None:
            if not num_kept_modalities_choices or min(num_kept_modalities_choices) < 1:
                raise ValueError(
                    f"num_kept_modalities_choices must be positive, got {num_kept_modalities_choices}"
                )
            if encoder_token_budget is not None:
                raise ValueError(
                    "num_kept_modalities_choices and encoder_token_budget are exclusive"
                )
            if token_budget is None:
                raise ValueError("num_kept_modalities_choices needs a token_budget")
        self.num_kept_modalities_choices = num_kept_modalities_choices
        self.collator = collator
        self.seed = seed
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.target_device_type = target_device_type
        self.drop_last = drop_last
        self._global_indices: np.ndarray | None = None
        self.persistent_workers = persistent_workers
        self.multiprocessing_context = multiprocessing_context
        self.num_dataset_repeats_per_epoch = num_dataset_repeats_per_epoch

        # Dataloader-side masking configuration
        self.transform = transform
        self.masking_strategy = masking_strategy
        self.masking_strategy_b = masking_strategy_b
        self.num_masked_views = num_masked_views
        self.tokenization_config = tokenization_config

        # Validate configuration
        if masking_strategy is None:
            raise ValueError("masking_strategy must be provided")
        if num_masked_views not in (1, 2):
            raise ValueError(f"num_masked_views must be 1 or 2, got {num_masked_views}")

        if self.num_workers > 0 and self.multiprocessing_context == "forkserver":
            # Overhead of loading modules on import by preloading them
            mp.set_forkserver_preload(["torch", "rasterio"])

        # Modalities kept out of the encoder token budget (decode-only targets are
        # never encoded, so they should not consume budget meant for the encoder).
        self.budget_exclude_modalities: frozenset[str] = frozenset(
            getattr(self.masking_strategy, "only_decode_modalities", []) or []
        )

        # Precompute per-instance band-set token rates so the shape sampler can
        # invert the budget without a concrete sample in hand. Uses the full
        # training modality set (a superset of any single sample), so the derived
        # max_t is conservative and always fits the per-sample budget downstream.
        training_modalities = getattr(self.dataset, "training_modalities", None)
        if training_modalities is not None:
            (
                self._space_time_bandsets,
                self._space_only_bandsets,
                self._static_bandsets,
                self._time_bandsets,
            ) = compute_bandset_rates(
                training_modalities,
                self.tokenization_config,
                exclude_modalities=self.budget_exclude_modalities,
            )
        else:
            # No modality metadata (e.g. mock datasets): the sampler falls back to
            # budget-unaware timestep sampling (max_t = max_timesteps).
            self._space_time_bandsets = self._space_only_bandsets = 0
            self._static_bandsets = self._time_bandsets = 0
        if self.num_kept_modalities_choices is not None and training_modalities:
            for name in training_modalities:
                if name in self.budget_exclude_modalities:
                    continue
                num_band_sets = (
                    self.tokenization_config.get_num_bandsets(name)
                    if self.tokenization_config is not None
                    else Modality.get(name).num_band_sets
                )
                if num_band_sets != 1:
                    raise ValueError(
                        f"num_kept_modalities_choices needs one band set per budgeted "
                        f"modality; {name} has {num_band_sets}"
                    )
        self._training_modalities_for_groups = training_modalities
        self._groups_ready = False

    def _init_sub_dataset_groups(self) -> None:
        """Set per-sub-dataset index ranges, tile sizes and token rates.

        Without batch_per_sub_dataset there is one group spanning the whole dataset,
        and its sub-datasets must agree on tile_size and absent_modalities. Done lazily
        since the sub-dataset lengths are only known once the dataset is prepared.
        """
        if self._groups_ready:
            return
        training_modalities = self._training_modalities_for_groups
        sub_datasets = (
            list(self.dataset.datasets)
            if isinstance(self.dataset, OlmoEarthConcatDataset)
            else [self.dataset]
        )
        settings = [
            (
                getattr(d, "tile_size", None) or self.tile_size,
                frozenset(getattr(d, "absent_modalities", []) or []),
                tuple(getattr(d, "patch_sizes", None) or self.patch_sizes),
            )
            for d in sub_datasets
        ]
        sampling_groups = [getattr(d, "sampling_group", None) for d in sub_datasets]
        if not self.batch_per_sub_dataset:
            if len(set(settings)) > 1:
                raise ValueError(
                    "sub-datasets differ in tile_size, absent_modalities or "
                    f"patch_sizes ({settings}); set batch_per_sub_dataset=True"
                )
            sub_datasets, settings = [self.dataset], settings[:1]
        self._group_ends = np.cumsum([len(d) for d in sub_datasets])
        self._group_tile_sizes = [tile for tile, _, _ in settings]
        self._group_patch_sizes = [np.array(ps) for _, _, ps in settings]
        # Whether the group's samples carry a fixed-input (token_pixels) modality.
        self._group_has_fixed_input = [
            any(
                Modality.get(m).token_pixels is not None and m not in absent
                for m in (training_modalities or [])
            )
            for _, absent, _ in settings
        ]
        sizes = np.diff(self._group_ends, prepend=0)
        unweighted = [int(n) // self.global_batch_size for n in sizes]
        if self.sampling_group_fractions is None:
            self._group_num_batches = unweighted
        else:
            self._group_num_batches = self._weighted_num_batches(
                sizes, sampling_groups, sum(unweighted)
            )
        self._group_rates = [
            compute_bandset_rates(
                training_modalities,
                self.tokenization_config,
                exclude_modalities=self.budget_exclude_modalities | absent,
            )
            if training_modalities is not None
            else (0, 0, 0, 0)
            for _, absent, _ in settings
        ]
        self._groups_ready = True

    def _weighted_num_batches(
        self, sizes: np.ndarray, sampling_groups: list[str | None], total: int
    ) -> list[int]:
        """Batches per sub-dataset under sampling_group_fractions (largest remainder)."""
        fractions = self.sampling_group_fractions
        assert fractions is not None
        unknown = {g for g in sampling_groups if g not in fractions}
        if unknown:
            raise ValueError(
                f"sub-datasets in sampling groups {unknown} have no entry in "
                f"sampling_group_fractions {fractions}"
            )
        names = [str(g) for g in sampling_groups]
        group_size: dict[str, int] = {}
        for g, n in zip(names, sizes, strict=True):
            group_size[g] = group_size.get(g, 0) + int(n)
        norm = float(sum(fractions[g] for g in group_size))
        shares = np.array(
            [
                fractions[g] / norm * int(n) / group_size[g]
                for g, n in zip(names, sizes, strict=True)
            ]
        )
        exact = shares * total
        counts = np.floor(exact).astype(int)
        order = np.argsort(-(exact - counts), kind="stable")
        counts[order[: total - int(counts.sum())]] += 1
        return [int(c) for c in counts]

    def _group_of(self, idx: int) -> int:
        """Index of the sub-dataset group holding dataset index idx."""
        self._init_sub_dataset_groups()
        if not self.batch_per_sub_dataset:
            return 0
        return int(np.searchsorted(self._group_ends, idx, side="right"))

    @property
    def total_unique_batches(self) -> int:
        """The total number of unique batches in an epoch."""
        if self.batch_per_sub_dataset:
            self._init_sub_dataset_groups()
            return int(sum(self._group_num_batches))
        return len(self.dataset) // (self.global_batch_size)

    @property
    def total_unique_size(self) -> int:
        """The total number of unique instances in an epoch."""
        return self.total_unique_batches * self.global_batch_size

    @property
    def total_batches(self) -> int:
        """The total number of batches in an epoch."""
        return self.total_unique_batches * self.num_dataset_repeats_per_epoch

    @property
    def total_size(self) -> int:
        """The total number of instances in an epoch."""
        return self.total_batches * self.global_batch_size

    @property
    def _global_indices_file(self) -> UPath:
        """Global indices file."""
        global_indices_fname = self._format_fname_from_fields(
            "global_indices",
            seed=self.seed if self.shuffle else None,
            epoch=self.epoch if self.shuffle else None,  # type: ignore
            size=self.total_size,
            fractions=(
                "-".join(
                    f"{k}{v:g}"
                    for k, v in sorted(self.sampling_group_fractions.items())
                )
                if self.sampling_group_fractions
                else None
            ),
        )
        return (
            Path(self.work_dir)
            / f"dataset-{self.dataset.fingerprint}"
            / f"{global_indices_fname}.npy"
        )

    def _build_global_indices(self) -> np.ndarray:
        """Build global indices."""
        assert len(self.dataset) < np.iinfo(np.uint32).max

        rng: np.random.Generator | None = None
        if self.shuffle:
            # Deterministically shuffle based on epoch and seed
            rng = get_rng(self.seed + self.epoch)  # type: ignore
        indices_list = []
        if self.batch_per_sub_dataset:
            self._init_sub_dataset_groups()
            for _ in range(self.num_dataset_repeats_per_epoch):
                batches = []
                for start, end, num_batches in zip(
                    [0, *self._group_ends[:-1]],
                    self._group_ends,
                    self._group_num_batches,
                    strict=True,
                ):
                    needed = num_batches * self.global_batch_size
                    perms = []
                    for _ in range(max(1, -(-needed // max(1, end - start)))):
                        group = np.arange(start, end, dtype=np.uint32)
                        if rng is not None:
                            rng.shuffle(group)
                        perms.append(group)
                    group = np.concatenate(perms)
                    batches.extend(
                        group[: num_batches * self.global_batch_size].reshape(
                            num_batches, self.global_batch_size
                        )
                    )
                order = (
                    rng.permutation(len(batches))
                    if rng is not None
                    else np.arange(len(batches))
                )
                indices_list.append(np.concatenate([batches[i] for i in order]))
            return np.concatenate(indices_list)
        for _ in range(self.num_dataset_repeats_per_epoch):
            indices = np.arange(len(self.dataset), dtype=np.uint32)
            if rng is not None:
                rng.shuffle(indices)
            # Remove tail of data to make it evenly divisible
            cropped_indices = indices[: self.total_unique_size]
            indices_list.append(cropped_indices)
        indices = np.concatenate(indices_list)
        return indices

    def build_and_save_global_indices(self, in_memory: bool = False) -> None:
        """Build and save global indices."""
        if in_memory:
            self._global_indices = self._build_global_indices()
        else:
            self._global_indices = None
            if self.fs_local_rank == 0:
                # Either load from file or build and save to file
                if self._global_indices_file.is_file():
                    logger.info(
                        f"Using existing global indices file for seed {self.seed} and epoch {self.epoch}"  # type: ignore
                        f"at:\n'{self._global_indices_file}'"
                    )
                else:
                    global_indices = self._build_global_indices()
                    assert (
                        len(global_indices) < np.iinfo(np.int32).max
                    )  # Note: OLMo uses uint32
                    with memmap_to_write(
                        self._global_indices_file,
                        shape=global_indices.shape,
                        dtype=np.int32,
                    ) as global_indices_mmap:
                        global_indices_mmap[:] = global_indices
                    logger.info(
                        f"Global data order indices saved to:\n'{self._global_indices_file}'"
                    )
        barrier()

    def reshuffle(self, epoch: int | None = None, in_memory: bool = False) -> None:
        """Reshuffle the data."""
        if epoch is None:
            epoch = 1 if self._epoch is None else self._epoch + 1  # type: ignore
        if epoch <= 0:
            raise ValueError(f"'epoch' must be at least 1, got {epoch}")
        self._epoch = epoch
        # Since epoch has been updated, we need to create new global indices
        self.build_and_save_global_indices(in_memory=in_memory)

    def get_global_indices(self) -> np.ndarray:
        """Get global indices."""
        # Either load from memory or file
        if self._global_indices is not None:
            return self._global_indices
        if not self._global_indices_file.is_file():
            raise RuntimeError(
                f"Missing global indices file {self._global_indices_file}, did you forget to call 'reshuffle()'?"
            )
        return np.memmap(self._global_indices_file, mode="r", dtype=np.uint32)

    def _iter_batches(self) -> Iterable[OlmoEarthSample]:
        """Iterate over the dataset in batches."""
        return torch.utils.data.DataLoader(
            _IterableDatasetWrapper(self),
            batch_size=None,
            num_workers=self.num_workers,
            pin_memory=self.target_device_type == "cuda" and self.num_workers > 0,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=(
                self.persistent_workers if self.num_workers > 0 else False
            ),
            multiprocessing_context=(
                self.multiprocessing_context if self.num_workers > 0 else None
            ),
            worker_init_fn=_worker_ignore_sigterm if self.num_workers > 0 else None,
            timeout=0,
        )

    @property
    def worker_info(self):  # type: ignore
        """Get worker info."""
        return torch.utils.data.get_worker_info()

    def _get_local_instance_indices(self, indices: np.ndarray) -> Iterable[int]:
        """Get local instance indices."""
        # NOTE:'indices' are global instance indices.
        instances_per_batch = self.global_batch_size
        indices = indices.reshape(-1, instances_per_batch)

        if self.batches_processed > 0:  # type: ignore
            indices = indices[self.batches_processed :]  # type: ignore

        # Slice batches by data loader worker rank to avoid duplicates.
        if (worker_info := self.worker_info) is not None:
            indices = indices[worker_info.id :: worker_info.num_workers]

        # Finally step batches into micro batches for the local DP rank.
        indices = indices[:, self.dp_rank :: self.dp_world_size].reshape((-1,))
        return indices

    def _get_dataset_item(
        self,
        idx: int,
        patch_size: int,
        sampled_hw_p: int,
        target_t: int | None = None,
        num_kept_modalities: int | None = None,
        fine_factor: int = 1,
    ) -> tuple[int, OlmoEarthSample]:
        """Get a dataset item."""
        # With an encoder token budget or a kept-modality count the sampler's
        # (grid, target_t) already encodes the budget; an unlimited all-token budget keeps
        # the crop but stops the dataset from re-capping t by its own all-modality count.
        token_budget = (
            self.token_budget
            if self.encoder_token_budget is None and num_kept_modalities is None
            else _UNLIMITED_TOKEN_BUDGET
        )
        args = GetItemArgs(
            idx=idx,
            patch_size=patch_size,
            sampled_hw_p=sampled_hw_p,
            token_budget=token_budget,
            tokenization_config=self.tokenization_config,
            target_t=target_t,
            budget_exclude_modalities=self.budget_exclude_modalities,
            num_kept_modalities=num_kept_modalities,
            fine_factor=fine_factor,
        )
        item = self.dataset[args]
        return item

    def state_dict(self) -> dict[str, Any]:
        """Get the state dict."""
        return {
            "dataset_fingerprint_version": self.dataset.fingerprint_version,
            "dataset_fingerprint": self.dataset.fingerprint,
            "batches_processed": self.batches_processed,  # type: ignore
            "seed": self.seed,
            "epoch": self._epoch,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load the state dict."""
        if (
            state_dict["dataset_fingerprint_version"]
            != self.dataset.fingerprint_version
        ):
            logger.warning(
                "Dataset fingerprint version does not match the version in the checkpoint, "
                "this could mean the data has changed"
            )
        elif state_dict["dataset_fingerprint"] != self.dataset.fingerprint:
            logger.warning(
                "Restoring state from a different dataset! If this is not expected, please check the dataset fingerprint(fingerprint doesn't match)"
                f"old fingerprint: {state_dict['dataset_fingerprint']}, new fingerprint: {self.dataset.fingerprint}"
            )

        if state_dict["seed"] != self.seed:
            logger.warning(
                "Restoring data loading state with a different data seed, "
                "will use data seed from state dict for data order consistency."
            )
            self.seed = state_dict["seed"]

        self.batches_processed = state_dict["batches_processed"]
        self._epoch = state_dict["epoch"] or self._epoch  # type: ignore

    def _format_fname_from_fields(self, prefix: str, **fields: Any) -> str:
        parts = [prefix]
        for key in sorted(fields):
            value = fields[key]
            if value is not None:
                parts.append(f"{key}{value}")
        return "_".join(parts)

    def _get_mock_sample(self, rng: np.random.Generator) -> OlmoEarthSample:
        output_dict = {}
        standard_hw = 64
        if Modality.SENTINEL2_L2A.name in self.dataset.training_modalities:
            mock_sentinel2_l2a = rng.random(
                (standard_hw, standard_hw, 12, 12), dtype=np.float32
            )
            output_dict[Modality.SENTINEL2_L2A.name] = mock_sentinel2_l2a
        if Modality.NAIP_10.name in self.dataset.training_modalities:
            mock_naip_10 = rng.random(
                (standard_hw * 4, standard_hw * 4, 1, 4), dtype=np.float32
            )
            output_dict[Modality.NAIP_10.name] = mock_naip_10
        if Modality.SENTINEL1.name in self.dataset.training_modalities:
            mock_sentinel1 = rng.random(
                (standard_hw, standard_hw, 12, 2), dtype=np.float32
            )
            output_dict[Modality.SENTINEL1.name] = mock_sentinel1
        for nisar in (Modality.NISAR_ASC, Modality.NISAR_DESC):
            if nisar.name in self.dataset.training_modalities:
                output_dict[nisar.name] = rng.random(
                    (standard_hw, standard_hw, 12, nisar.num_bands), dtype=np.float32
                )
        if Modality.WORLDCOVER.name in self.dataset.training_modalities:
            mock_worldcover = rng.random(
                (standard_hw, standard_hw, 1, 1), dtype=np.float32
            )
            output_dict[Modality.WORLDCOVER.name] = mock_worldcover
        if Modality.WORLDCOVER_ONEHOT.name in self.dataset.training_modalities:
            num_classes = Modality.WORLDCOVER_ONEHOT.num_bands
            class_ids = rng.integers(0, num_classes, size=(standard_hw, standard_hw, 1))
            mock_worldcover_onehot = np.eye(num_classes, dtype=np.float32)[class_ids]
            output_dict[Modality.WORLDCOVER_ONEHOT.name] = mock_worldcover_onehot
        if Modality.LATLON.name in self.dataset.training_modalities:
            mock_latlon = rng.random((2,), dtype=np.float32)
            output_dict[Modality.LATLON.name] = mock_latlon
        if Modality.OPENSTREETMAP_RASTER.name in self.dataset.training_modalities:
            mock_openstreetmap_raster = rng.random(
                (standard_hw, standard_hw, 1, 30), dtype=np.float32
            )
            output_dict[Modality.OPENSTREETMAP_RASTER.name] = mock_openstreetmap_raster
        if Modality.SRTM.name in self.dataset.training_modalities:
            mock_srtm = rng.random((standard_hw, standard_hw, 1, 1), dtype=np.float32)
            output_dict["srtm"] = mock_srtm
        if Modality.LANDSAT.name in self.dataset.training_modalities:
            mock_landsat = rng.random(
                (standard_hw, standard_hw, 12, Modality.LANDSAT.num_bands),
                dtype=np.float32,
            )
            output_dict[Modality.LANDSAT.name] = mock_landsat
        if Modality.GSE.name in self.dataset.training_modalities:
            mock_gse = rng.random(
                (standard_hw, standard_hw, 1, Modality.GSE.num_bands), dtype=np.float32
            )
            output_dict[Modality.GSE.name] = mock_gse
        if Modality.TESSERA_V2.name in self.dataset.training_modalities:
            mock_tessera_v2 = rng.random(
                (standard_hw, standard_hw, 1, Modality.TESSERA_V2.num_bands),
                dtype=np.float32,
            )
            output_dict[Modality.TESSERA_V2.name] = mock_tessera_v2
        if Modality.CDL.name in self.dataset.training_modalities:
            mock_cdl = rng.random(
                (standard_hw, standard_hw, 1, Modality.CDL.num_bands), dtype=np.float32
            )
            output_dict[Modality.CDL.name] = mock_cdl
        if Modality.WORLDPOP.name in self.dataset.training_modalities:
            mock_worldpop = rng.random(
                (standard_hw, standard_hw, 1, Modality.WORLDPOP.num_bands),
                dtype=np.float32,
            )
            output_dict[Modality.WORLDPOP.name] = mock_worldpop
        if Modality.WRI_CANOPY_HEIGHT_MAP.name in self.dataset.training_modalities:
            mock_wri_canopy_height_map = rng.random(
                (standard_hw, standard_hw, 1, Modality.WRI_CANOPY_HEIGHT_MAP.num_bands),
                dtype=np.float32,
            )
            output_dict[Modality.WRI_CANOPY_HEIGHT_MAP.name] = (
                mock_wri_canopy_height_map
            )
        if Modality.ERA5_10.name in self.dataset.training_modalities:
            mock_era5_10 = rng.random(
                (12, Modality.ERA5_10.num_bands), dtype=np.float32
            )
            output_dict[Modality.ERA5_10.name] = mock_era5_10
        if Modality.EUROCROPS.name in self.dataset.training_modalities:
            mock_eurocrops = rng.random(
                (standard_hw, standard_hw, 1, Modality.EUROCROPS.num_bands),
                dtype=np.float32,
            )
            output_dict[Modality.EUROCROPS.name] = mock_eurocrops

        days = rng.integers(0, 25, (12, 1))
        months = rng.integers(0, 12, (12, 1))
        years = rng.integers(2018, 2020, (12, 1))
        timestamps = np.concatenate([days, months, years], axis=1)  # shape: (12, 3)

        output_dict["timestamps"] = timestamps
        return OlmoEarthSample(**output_dict)

    def get_mock_batch(self) -> Any:
        """Get a mock batch, for dry-run of forward and backward pass.

        Returns the appropriate batch format based on num_masked_views:
        - 1: (patch_size, MaskedOlmoEarthSample, location_query_patch_size) - single masked view
        - 2: (patch_size, MaskedOlmoEarthSample, MaskedOlmoEarthSample,
          location_query_patch_size) - double masked

        ``location_query_patch_size`` is None: at the mock batch's patch size 1 a token is a
        pixel, so there is nothing to choose.
        """
        logger.info("Getting mock batch NOT FROM DATASET")
        logger.info(f"Training modalities: {self.dataset.training_modalities}")
        logger.info(f"num_masked_views: {self.num_masked_views}")
        rng = get_rng(42)
        batch_size = self.global_batch_size // self.dp_world_size
        patch_size = 1

        # Generate mock samples
        mock_samples = [
            subset_sample_default(
                self._get_mock_sample(rng),
                patch_size=patch_size,
                max_tokens_per_instance=1500,
                sampled_hw_p=6,
                current_length=12,
            )
            for _ in range(batch_size)
        ]
        # Fixed-input modalities are added after subsetting, at token_pixels per token.
        for name in self.dataset.training_modalities:
            spec = Modality.get(name)
            if spec.token_pixels is None:
                continue
            size = 6 * spec.token_pixels
            mock_samples = [
                sample._replace(
                    **{
                        name: rng.random(
                            (size, size, sample.time, spec.num_bands), dtype=np.float32
                        )
                    }
                )
                for sample in mock_samples
            ]

        # Pass raw samples to the collator - the batched collators handle
        # transform + masking internally when num_masked_views > 0
        collated_sample = self.collator(
            [(patch_size, sample) for sample in mock_samples]
        )

        return (*collated_sample, None)

    def fast_forward(self, global_step: int) -> np.ndarray:
        """Fast forward the data loader to a specific global step and return the batch_indices."""
        logger.warning(
            "Fast forward does not yet support returning to indices for multiple GPUs"
        )
        if get_world_size() > 1:
            raise NotImplementedError("Fast forward is not supported in DDP")
        # If the model was trained with multiple GPUS, this logic must be updated so that we grab from where all the ranks started
        self.batches_processed = global_step
        epoch = math.ceil(global_step / self.total_batches)
        step_in_epoch = global_step % self.total_batches
        logger.info(f"epoch: {epoch}, step in epoch: {step_in_epoch}")
        self.reshuffle(epoch=epoch)
        batch_start = int(self.get_global_indices()[step_in_epoch])
        batch_end = batch_start + self.global_batch_size
        sample_indices = np.arange(batch_start, batch_end)
        return sample_indices


def iter_batched(
    iterable: Iterable[tuple[int, OlmoEarthSample]],
    batch_size: int,
    drop_last: bool = True,
) -> Iterable[tuple[tuple[int, OlmoEarthSample], ...]]:
    """Iterate over the dataset in batches.

    This is a modified version of olmo_core.data.data_loader.iter_batched that creates batches
    of size local_batch_size for the local rank from an iterator of items.


    Args:
        iterable: The iterator of items to batch.
        batch_size: The size of the batches to create for the local rank.
        drop_last: Whether to drop the last batch if it's not full.

    Returns:
        An iterator of batches of items.
    """
    assert batch_size > 0
    batch: list[tuple[int, OlmoEarthSample]] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield tuple(batch)
            batch.clear()

    # If there's a partial batch left over, yield it if `drop_last` is False
    if not drop_last and batch:
        yield tuple(batch)


class _IterableDatasetWrapper(torch.utils.data.IterableDataset[OlmoEarthSample]):
    """Iterable dataset wrapper.

    This is a modified version of olmo_core.data.data_loader._IterableDatasetWrapper
    """

    def __init__(self, data_loader: OlmoEarthDataLoader):
        """Initialize the IterableDatasetWrapper."""
        self.data_loader = data_loader
        workers = data_loader.num_workers or 1
        # Worker i yields batches i, i + workers, ... on every rank, so dropping the
        # dp rank from the seed gives every rank the same shape sequence.
        rank_offset = (
            0 if data_loader.sync_shapes_across_ranks else data_loader.dp_rank * workers
        )
        self.rngs = [
            get_rng(data_loader.seed + data_loader.epoch + rank_offset + i)
            for i in range(workers)
        ]
        # Dataloader-side masking configuration
        self.transform = data_loader.transform
        self.masking_strategy = data_loader.masking_strategy
        self.masking_strategy_b = data_loader.masking_strategy_b
        self.num_masked_views = data_loader.num_masked_views

    def _get_batch_item_params_iterator(
        self,
        indices: np.ndarray,
        patch_size_list: list[int],
        hw_p_to_sample: list[int],
        rank_batch_size: int,
    ) -> Iterator[tuple[int, int, int, int, int | None, int | None, int | None, int]]:
        """Yield ``(idx, patch_size, sampled_hw_p, target_t, location_query_patch_size, num_visible, num_kept, fine_factor)`` per instance.

        ``num_visible`` is the rank batch's visible band-set count when the loader has an
        ``encoder_token_budget`` (see __init__), else None. ``num_kept`` is the rank batch's
        kept-modality count ``k`` when it has ``num_kept_modalities_choices``, else None.
        ``fine_factor`` is the rank batch's fine factor ``m`` (1 without
        ``fine_factor_choices`` or for a sub-dataset without fixed-input modalities).

        See the OlmoEarthDataLoader.__init__ docstring for a description
        of the subsetting behaviour.
        """
        dl = self.data_loader
        patch_size_array = np.array(patch_size_list)
        hw_p_to_sample_array = np.array(hw_p_to_sample)
        instances_processed = 0

        budget = dl.token_budget
        max_t_data = dl.max_timesteps
        # Token rates and tile size of the current batch's sub-dataset group (the
        # closures below read these when called).
        dl._init_sub_dataset_groups()
        space_time_bandsets, space_only_bandsets, static_bs, time_bs = dl._group_rates[
            0
        ]
        tile_size = dl._group_tile_sizes[0]
        time_priority_prob = dl.time_priority_prob
        temporal_bias = dl.temporal_bias
        min_tokens = dl.min_tokens_per_instance
        max_location_queries = dl.max_location_queries
        encoder_budget = dl.encoder_token_budget
        min_encoder_tokens = dl.min_encoder_tokens
        max_num_visible = dl.max_num_visible
        encoder_budget_half_t = dl.encoder_budget_half_t
        num_kept_choices = dl.num_kept_modalities_choices
        num_kept: int | None = None
        fine_factor = 1

        def rates() -> tuple[int, int, int, int]:
            """(space-time, space-only, static, time-only) band sets charged to the budget.

            With a kept-modality count ``k``: ``k`` space-time band sets (every budgeted
            modality has one band set; a kept space-only one is charged as space-time,
            which only over-counts).
            """
            if num_kept is not None:
                return num_kept, 0, 0, 0
            return space_time_bandsets, space_only_bandsets, static_bs, time_bs

        def max_t_for(hw: int) -> int:
            """Largest number of timesteps that fits the budget for this grid."""
            if budget is None:
                return max_t_data
            space_time_bandsets, space_only_bandsets, static_bs, time_bs = rates()
            fixed = space_only_bandsets * hw * hw + static_bs
            per_t = space_time_bandsets * hw * hw + time_bs
            if per_t <= 0:  # no time-varying modalities
                return max_t_data if fixed <= budget else 0
            remaining = budget - fixed
            if remaining < per_t:
                return 0
            return int(min(max_t_data, remaining // per_t))

        def min_t_for(hw: int) -> int:
            """Fewest timesteps whose (grid, t) shape clears the token floor."""
            if min_tokens <= 0:
                return 1
            space_time_bandsets, space_only_bandsets, static_bs, time_bs = rates()
            fixed = space_only_bandsets * hw * hw + static_bs
            per_t = space_time_bandsets * hw * hw + time_bs
            if fixed >= min_tokens:  # floor already met by the fixed spatial tokens
                return 1
            if per_t <= 0:  # no time-varying modalities and floor unmet
                return max_t_data + 1  # unsatisfiable -> grid dropped below
            return int(max(1, -(-(min_tokens - fixed) // per_t)))  # ceil division

        def encoder_window(hw: int, num_visible: int) -> tuple[int, int]:
            """(min_t, max_t) with num_visible * hw^2 * ceil(t / 2) within the encoder budget/floor."""
            assert encoder_budget is not None
            per_half_t = num_visible * hw * hw  # encoder tokens per ceil(t / 2)
            if encoder_budget_half_t:
                # num_visible * hw^2 * t <= 2 * budget, >= 2 * floor.
                hi = min(max_t_data, 2 * encoder_budget // per_half_t)
                lo = max(1, -(-2 * min_encoder_tokens // per_half_t))
                return lo, hi
            hi = min(max_t_data, 2 * (encoder_budget // per_half_t))
            if min_encoder_tokens <= 0:
                lo = 1
            else:
                lo = max(1, 2 * (-(-min_encoder_tokens // per_half_t)) - 1)
            return lo, hi

        def sample_t(lo: int, hi: int) -> int:
            """Sample a timestep in [lo, hi], biased toward hi by temporal_bias."""
            if hi <= lo:
                return lo
            ts = np.arange(lo, hi + 1)
            if temporal_bias == 0:
                return int(rng.choice(ts))
            weights = ts.astype(np.float64) ** temporal_bias
            weights /= weights.sum()
            return int(rng.choice(ts, p=weights))

        def sample_location_query_patch_size(patch_size: int, hw: int) -> int | None:
            """Uniform over the location-query patch sizes that fit max_location_queries (see __init__).

            None without a budget, and then no draw is taken from ``rng``.
            """
            if max_location_queries is None:
                return None
            allowed = [
                s
                for s in range(1, patch_size + 1)
                if patch_size % s == 0
                and (
                    s == patch_size
                    or (hw * patch_size // s) ** 2 <= max_location_queries
                )
            ]
            return int(rng.choice(allowed))

        # TODO: We need to maintain state and reproducibility here
        worker_id = self.worker_info.id if self.worker_info is not None else 0
        rng = self.rngs[worker_id]

        num_visible: int | None = None
        for idx in indices:
            if instances_processed % rank_batch_size == 0:
                group = dl._group_of(int(idx))
                space_time_bandsets, space_only_bandsets, static_bs, time_bs = (
                    dl._group_rates[group]
                )
                tile_size = dl._group_tile_sizes[group]
                patch_size = int(
                    rng.choice(
                        dl._group_patch_sizes[group]
                        if dl.batch_per_sub_dataset
                        else patch_size_array
                    )
                )
                if encoder_budget is not None:
                    assert max_num_visible is not None
                    num_visible = int(rng.integers(1, max_num_visible + 1))
                if num_kept_choices is not None:
                    num_kept = int(rng.choice(num_kept_choices))
                # Bound the grid so sampled_hw_p * patch_size fits the tile extent.
                grid_cap = tile_size // patch_size
                grids = hw_p_to_sample_array[
                    (hw_p_to_sample_array > 0) & (hw_p_to_sample_array <= grid_cap)
                ]
                fine_factor = 1
                if (
                    dl.fine_factor_choices is not None
                    and dl._group_has_fixed_input[group]
                ):
                    fine_factor = int(
                        rng.choice(dl.fine_factor_choices, p=dl.fine_factor_probs)
                    )
                    if dl.max_fine_grid is not None:
                        fine_grids = grids[grids * fine_factor <= dl.max_fine_grid]
                        if len(fine_grids) == 0:
                            fine_factor = 1
                        else:
                            grids = fine_grids
                # A grid is a candidate only if some timestep count satisfies both
                # the budget ceiling and the token floor: min_t_for <= max_t_for.
                if num_visible is not None:
                    windows = {
                        int(h): encoder_window(int(h), num_visible) for h in grids
                    }
                else:
                    windows = {
                        int(h): (min_t_for(int(h)), max_t_for(int(h))) for h in grids
                    }
                candidates = np.array(
                    [h for h in grids if windows[int(h)][0] <= windows[int(h)][1]],
                    dtype=grids.dtype,
                )
                if len(candidates) == 0:
                    raise ValueError(
                        f"No feasible sampled_hw_p for patch_size={patch_size}, "
                        f"token_budget={budget}, min_tokens={min_tokens}, "
                        f"tile_size={tile_size}. Check sampled_hw_p_list, "
                        f"token_budget and min_tokens_per_instance."
                    )

                if rng.random() < time_priority_prob:
                    # Time-first: draw t (biased to the full sequence) among the
                    # timesteps some candidate grid supports, then a grid for it.
                    achievable = [
                        t
                        for t in range(1, max_t_data + 1)
                        if any(lo <= t <= hi for lo, hi in windows.values())
                    ]
                    target_t = sample_t(achievable[0], achievable[-1])
                    while not any(
                        windows[int(h)][0] <= target_t <= windows[int(h)][1]
                        for h in candidates
                    ):
                        # target_t landed in a gap between per-grid windows; redraw.
                        target_t = int(rng.choice(achievable))
                    feasible = np.array(
                        [
                            h
                            for h in candidates
                            if windows[int(h)][0] <= target_t <= windows[int(h)][1]
                        ],
                        dtype=candidates.dtype,
                    )
                    sampled_hw_p = int(rng.choice(feasible))
                else:
                    # Space-first: pick a (possibly large) grid, then t within its
                    # feasible [min_t, max_t] window.
                    sampled_hw_p = int(rng.choice(candidates))
                    lo, hi = windows[sampled_hw_p]
                    target_t = sample_t(lo, hi)
                location_query_patch_size = sample_location_query_patch_size(
                    int(patch_size), sampled_hw_p
                )
            yield (
                idx,
                int(patch_size),
                int(sampled_hw_p),
                int(target_t),
                location_query_patch_size,
                num_visible,
                num_kept,
                fine_factor,
            )
            instances_processed += 1

    @property
    def dataset(self) -> OlmoEarthDataset:
        """Get the dataset."""
        return self.data_loader.dataset

    @property
    def worker_info(self):  # type: ignore
        """Get worker info."""
        return torch.utils.data.get_worker_info()

    def __iter__(self) -> Iterator[Any]:
        """Iterate over the dataset.

        Yields batches in one of two formats depending on num_masked_views:
        - 1: (patch_size, MaskedOlmoEarthSample, location_query_patch_size) - single masked view
        - 2: (patch_size, MaskedOlmoEarthSample, MaskedOlmoEarthSample,
          location_query_patch_size) - double masked views

        ``location_query_patch_size`` is drawn per rank batch alongside ``patch_size`` when the
        loader has a ``max_location_queries`` budget, and is None otherwise.

        Transform and masking are applied in the batched collator for better vectorization.
        """
        global_indices = self.data_loader.get_global_indices()
        indices = self.data_loader._get_local_instance_indices(global_indices)

        # Create iterator that fetches samples from the dataset, each carrying the
        # location-query patch size and visible band-set count of its rank batch.
        instance_iterator = (
            (
                self.data_loader._get_dataset_item(
                    int(idx), patch_size, sampled_hw_p, target_t, num_kept, fine_factor
                ),
                location_query_patch_size,
                num_visible,
            )
            for (
                idx,
                patch_size,
                sampled_hw_p,
                target_t,
                location_query_patch_size,
                num_visible,
                num_kept,
                fine_factor,
            ) in (
                self._get_batch_item_params_iterator(
                    indices,
                    self.data_loader.patch_sizes,
                    self.data_loader.sampled_hw_p_list,
                    self.data_loader.rank_batch_size,
                )
            )
        )

        def collate(batch: list) -> tuple:
            items = [item for item, _, _ in batch]
            num_visible = batch[0][2]
            if num_visible is None:
                return self.data_loader.collator(items)
            return self.data_loader.collator(items, num_visible=num_visible)

        return (
            (
                *collate(batch),
                batch[0][1],
            )
            for batch in iter_batched(
                instance_iterator,  # type: ignore[arg-type]
                self.data_loader.rank_batch_size,
                self.data_loader.drop_last,
            )
        )


@dataclass
class OlmoEarthDataLoaderConfig(Config):
    """Configuration for the OlmoEarthDataLoader."""

    work_dir: str
    global_batch_size: int
    min_patch_size: int
    max_patch_size: int
    sampled_hw_p_list: list[int]
    seed: int
    token_budget: int | None = None  # No subsetting if None
    time_priority_prob: float = 0.0
    temporal_bias: float = 0.0
    min_tokens_per_instance: int = 0
    max_timesteps: int = 12
    tile_size: int = 128
    shuffle: bool = True
    num_workers: int = 0
    prefetch_factor: int | None = None
    target_device_type: str | None = None
    drop_last: bool = True
    num_dataset_repeats_per_epoch: int = 1
    # New fields for dataloader-side masking
    transform_config: TransformConfig | None = None
    masking_config: MaskingConfig | None = None
    masking_config_b: MaskingConfig | None = None
    num_masked_views: int = 1  # 1 = single, 2 = double
    tokenization_config: TokenizationConfig | None = None
    # Per-sample location-query budget: if set, each rank batch draws a
    # location_query_patch_size (pixels per location query along each side) that fits it.
    max_location_queries: int | None = None
    # Budget the online-encoder tokens instead (see OlmoEarthDataLoader.__init__).
    encoder_token_budget: int | None = None
    min_encoder_tokens: int = 0
    max_num_visible: int | None = None
    encoder_budget_half_t: bool = False
    sync_shapes_across_ranks: bool = False
    # Keep at most k ~ choices modalities per sample, crops sized for k (see __init__).
    num_kept_modalities_choices: list[int] | None = None
    # Draw each global batch from one sub-dataset (see OlmoEarthDataLoader).
    batch_per_sub_dataset: bool = False
    # Batch share per sampling group (see OlmoEarthDataLoader).
    sampling_group_fractions: dict[str, float] | None = None
    # Fine tokens of fixed-input modalities (see OlmoEarthDataLoader).
    fine_factor_choices: list[int] | None = None
    fine_factor_probs: list[float] | None = None
    max_fine_grid: int | None = None

    def validate(self) -> None:
        """Validate the configuration."""
        if self.work_dir is None:
            raise ValueError("Work directory is not set")
        if self.min_patch_size > self.max_patch_size:
            raise ValueError("min_patch_size must be less than max_patch_size")
        if self.masking_config is None:
            raise ValueError("masking_config must be provided")
        if self.num_masked_views not in (1, 2):
            raise ValueError(
                f"num_masked_views must be 1 or 2, got {self.num_masked_views}"
            )

    @property
    def work_dir_upath(self) -> UPath:
        """Get the work directory."""
        return UPath(self.work_dir)

    def build(
        self,
        dataset: OlmoEarthDataset,
        dp_process_group: dist.ProcessGroup | None = None,
    ) -> "OlmoEarthDataLoader":
        """Build the OlmoEarthDataLoader."""
        self.validate()
        dataset.prepare()

        # Build transform and masking strategies
        transform = (
            self.transform_config.build() if self.transform_config is not None else None
        )
        # masking_config is required (validated above)
        assert self.masking_config is not None
        masking_strategy = self.masking_config.build()
        masking_strategy_b = (
            self.masking_config_b.build() if self.masking_config_b is not None else None
        )

        # Select appropriate collator based on num_masked_views
        # Use batched collators that apply transform + masking to the entire batch
        # at once for better vectorization
        collator: Callable
        if self.num_masked_views == 1:
            collator = functools.partial(
                collate_single_masked_batched,
                transform=transform,
                masking_strategy=masking_strategy,
            )
        else:  # num_masked_views == 2
            collator = functools.partial(
                collate_double_masked_batched,
                transform=transform,
                masking_strategy=masking_strategy,
                masking_strategy_b=masking_strategy_b,
            )

        return OlmoEarthDataLoader(
            dataset=dataset,
            work_dir=self.work_dir_upath,
            global_batch_size=self.global_batch_size,
            dp_world_size=get_world_size(dp_process_group),
            dp_rank=get_rank(dp_process_group),
            fs_local_rank=get_fs_local_rank(),
            seed=self.seed,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            target_device_type=self.target_device_type or get_default_device().type,
            collator=collator,
            drop_last=self.drop_last,
            min_patch_size=self.min_patch_size,
            max_patch_size=self.max_patch_size,
            sampled_hw_p_list=self.sampled_hw_p_list,
            token_budget=self.token_budget,
            time_priority_prob=self.time_priority_prob,
            temporal_bias=self.temporal_bias,
            min_tokens_per_instance=self.min_tokens_per_instance,
            max_timesteps=self.max_timesteps,
            tile_size=self.tile_size,
            max_location_queries=self.max_location_queries,
            encoder_token_budget=self.encoder_token_budget,
            min_encoder_tokens=self.min_encoder_tokens,
            max_num_visible=self.max_num_visible,
            encoder_budget_half_t=self.encoder_budget_half_t,
            sync_shapes_across_ranks=self.sync_shapes_across_ranks,
            num_kept_modalities_choices=self.num_kept_modalities_choices,
            batch_per_sub_dataset=self.batch_per_sub_dataset,
            sampling_group_fractions=self.sampling_group_fractions,
            fine_factor_choices=self.fine_factor_choices,
            fine_factor_probs=self.fine_factor_probs,
            max_fine_grid=self.max_fine_grid,
            num_dataset_repeats_per_epoch=self.num_dataset_repeats_per_epoch,
            transform=transform,
            masking_strategy=masking_strategy,
            masking_strategy_b=masking_strategy_b,
            num_masked_views=self.num_masked_views,
            tokenization_config=self.tokenization_config,
        )


HeliosDataLoader = _deprecated_class_alias(
    OlmoEarthDataLoader, "helios.data.dataloader.HeliosDataLoader"
)
HeliosDataLoaderConfig = _deprecated_class_alias(
    OlmoEarthDataLoaderConfig, "helios.data.dataloader.HeliosDataLoaderConfig"
)
