"""OlmoEarth Pretrain DataLoader."""

import copy
import ctypes
import functools
import logging
import math
import multiprocessing as mp
import os
import signal
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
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


def _worker_ignore_sigterm(worker_id: int) -> None:
    """Make dataloader workers ignore SIGTERM.

    On preemption, torchrun delivers SIGTERM to each rank's whole process group,
    including dataloader workers. If the workers die, PyTorch's SIGCHLD watchdog
    raises a RuntimeError in the middle of the training step, which crashes ranks
    asymmetrically mid-NCCL-collective and prevents olmo-core's graceful cancel
    from running (stuck ranks then get SIGKILLed, which can leave GPUs in a bad
    state). Workers must instead stay alive until the parent shuts them down.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


# prctl option: the signal the kernel sends a process when its parent dies.
_PR_SET_PDEATHSIG = 1


def _worker_own_process_group(worker_id: int, rank_pid: int | None = None) -> None:
    """Put a dataloader worker in a process group of its own.

    On preemption, torchrun delivers SIGTERM to each rank's whole process group,
    which a rank's dataloader workers would otherwise be part of. If the workers
    die, PyTorch's SIGCHLD watchdog raises a RuntimeError in the middle of the
    training step (see :func:`_worker_ignore_sigterm`). In its own group a worker
    is not signalled, so it stays alive until the parent shuts it down.

    Unlike a worker that ignores SIGTERM, it still honours the SIGTERM that
    multiprocessing sends its live children at interpreter exit. So a process
    that ends with workers alive -- always the case for the loader reused across
    epochs, and for any run that stops mid-epoch -- exits without having to stop
    them first.

    Out of the rank's group it is not reached by torchrun's SIGKILL either. So on
    Linux the kernel kills it when its parent, the rank process ``rank_pid``,
    dies, however the rank dies; otherwise a worker whose rank was killed would
    outlive it. ``rank_pid`` is None under forkserver (the parent is the
    forkserver process, which a preemption's SIGTERM stops), and macOS has no
    such signal, so there an orphan is still possible. The signal follows the
    thread that started the worker, not the whole rank: the trainer iterates the
    loader from the rank's main thread, but workers first started from a
    short-lived thread would be killed when that thread ends.
    """
    if hasattr(os, "setpgid"):  # not on Windows
        os.setpgid(0, 0)
    if rank_pid is not None and sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != rank_pid:  # the rank died before prctl took effect
            os._exit(1)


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
        shared_batch_shapes: bool = True,
        prefetch_across_epochs: bool = False,
        independent_shape_seeds: bool = False,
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
            max_location_queries: Per-sample location-query budget. If set, every rank batch
                also draws a ``location_query_patch_size`` next to its patch size: uniform
                among the divisors ``s`` of the patch size whose query count
                ``(sampled_hw_p * patch_size / s) ** 2`` fits the budget (``s ==
                patch_size``, one location query per token, is always allowed). None leaves
                it None (one location query per token).
            shared_batch_shapes: If True, every data-parallel rank draws the same
                ``(patch_size, sampled_hw_p, target_t, location_query_patch_size)`` for
                a given global batch, so ranks do equal work and none waits at the
                gradient all-reduce for a rank that drew a much larger shape. Each
                rank's marginal shape distribution is unchanged (rank 0 draws exactly
                the shapes it drew before); only the cross-rank independence goes
                away, which changes training. If False, each rank draws its own shapes
                from a rank-seeded generator. Defaults to True.
            prefetch_across_epochs: With persistent workers, keep the workers going from
                one epoch into the next instead of stopping them at the end of an epoch:
                each worker computes the next epoch's order itself and starts on its
                batches while the trainer finishes the epoch, so an epoch does not start
                with an empty prefetch queue. The batches and their order are the same
                as without it. Defaults to False.
            independent_shape_seeds: Seed each worker's shape generator from (seed,
                epoch, rank offset, worker) instead of their sum. With the sum, worker
                ``i`` in epoch ``e`` draws the shapes worker ``i + 1`` drew in epoch
                ``e - 1``, so each epoch repeats the previous epoch's shape sequences
                one batch earlier. Changes the shapes drawn (not their distribution).
                Defaults to False.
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
        if max_location_queries is not None and max_location_queries < 1:
            raise ValueError(
                f"max_location_queries must be positive, got {max_location_queries}"
            )
        self.max_location_queries = max_location_queries
        self.shared_batch_shapes = shared_batch_shapes
        self.prefetch_across_epochs = prefetch_across_epochs
        self.independent_shape_seeds = independent_shape_seeds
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
        # One torch DataLoader reused across epochs when workers are persistent (see
        # _iter_batches), plus the (epoch, batches_processed) its workers will start
        # their next epoch from, or None when that is not known.
        self._persistent_loader: torch.utils.data.DataLoader | None = None
        self._persistent_workers_at: tuple[int, int] | None = None
        # With prefetch_across_epochs: the reused loader's one iterator, which runs
        # across epochs, and the batches it delivered ahead of their turn, by
        # (epoch, batch index in the epoch).
        self._continuous_iterator: Iterator[tuple[int, int, Any]] | None = None
        self._continuous_buffer: dict[tuple[int, int], Any] = {}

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

    @property
    def total_unique_batches(self) -> int:
        """The total number of unique batches in an epoch."""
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

    def _uses_persistent_loader(self) -> bool:
        """Whether to reuse one torch DataLoader (and its workers) across epochs.

        In-memory global indices live only in the main process, so a worker that
        outlives an epoch could not see the next epoch's order; fall back to
        building a fresh loader each epoch then.
        """
        return (
            self.num_workers > 0
            and self.persistent_workers
            and self._global_indices is None
        )

    def _iter_batches(self) -> Iterable[OlmoEarthSample]:
        """Iterate over the dataset in batches.

        With persistent workers, one torch DataLoader is built on the first epoch
        and reused for every later one, so the workers (spawned processes that
        re-import torch and this package, then refill the prefetch queue -- ~105 s
        per epoch on 8xH100) are started once per run instead of once per epoch.
        Each worker holds its own copy of this loader and moves that copy on to
        the next epoch when it has yielded an epoch's last batch (see
        :meth:`_IterableDatasetWrapper._start_next_epoch`).

        The batch order and the per-batch shapes are the same as with a fresh
        loader per epoch. Crops, transforms and masks are not: a reused worker's
        global RNGs carry on from the previous epoch instead of being reseeded.
        """
        if not self._uses_persistent_loader():
            # Stop the reused loader's workers, if any: its live iterator cannot be
            # pickled into the new loader's workers along with this loader.
            self._drop_persistent_loader()
            return self._build_torch_loader(_IterableDatasetWrapper(self))
        if self.prefetch_across_epochs:
            return self._iter_continuous_loader()
        return self._iter_persistent_loader()

    def _drop_persistent_loader(self) -> None:
        """Forget the reused loader, which stops its workers."""
        self._persistent_loader = None
        self._continuous_iterator = None
        self._continuous_buffer = {}

    def _iter_persistent_loader(self) -> Iterator[OlmoEarthSample]:
        """Iterate one epoch on the torch DataLoader reused across epochs.

        The workers are only where this loader is if the previous epoch was read
        to its end and this one is the next epoch from its first batch, which is
        how the trainer drives the loader. Otherwise (the first epoch, an epoch
        abandoned part-way and iterated again, a jump to another epoch) new workers
        are started from this loader's current state.
        """
        epoch = self.epoch
        if self._persistent_loader is None or self._persistent_workers_at != (
            epoch,
            self.batches_processed,
        ):
            self._drop_persistent_loader()
            self._persistent_loader = self._build_torch_loader(
                _IterableDatasetWrapper(self)
            )
        self._persistent_workers_at = None
        yield from self._persistent_loader
        self._persistent_workers_at = (epoch + 1, 0)

    def _iter_continuous_loader(self) -> Iterator[OlmoEarthSample]:
        """Iterate one epoch on a reused torch DataLoader that runs across epochs.

        The workers never stop at the end of an epoch (see
        :meth:`_IterableDatasetWrapper.__iter__`): they go straight on to the next
        epoch's batches, which then wait in the prefetch queue while the trainer
        finishes this epoch. Each batch comes tagged with its epoch and its index in
        the epoch. The DataLoader hands them out worker by worker, so at an epoch
        boundary a worker with fewer batches in the epoch delivers its first batch of
        the next epoch before the others' last ones: those are held here until their
        turn, and every epoch yields exactly its own batches in order.

        As with :meth:`_iter_persistent_loader`, the workers are reused only if the
        previous epoch was read to its end and this one follows it; otherwise new
        workers are started from this loader's current state.
        """
        epoch = self.epoch
        start = self.batches_processed
        if self._continuous_iterator is None or self._persistent_workers_at != (
            epoch,
            start,
        ):
            self._drop_persistent_loader()
            self._persistent_loader = self._build_torch_loader(
                _IterableDatasetWrapper(self, continuous=True)
            )
            self._continuous_iterator = iter(self._persistent_loader)
        self._persistent_workers_at = None
        iterator, buffer = self._continuous_iterator, self._continuous_buffer
        assert iterator is not None
        for index in range(start, self.total_batches):
            while (epoch, index) not in buffer:
                item_epoch, item_index, batch = next(iterator)
                buffer[(item_epoch, item_index)] = batch
            yield buffer.pop((epoch, index))
        self._persistent_workers_at = (epoch + 1, 0)

    def _build_torch_loader(
        self, dataset: "_IterableDatasetWrapper"
    ) -> torch.utils.data.DataLoader:
        """Build the torch DataLoader over the given dataset wrapper."""
        return torch.utils.data.DataLoader(
            dataset,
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
            worker_init_fn=(
                functools.partial(
                    _worker_own_process_group,
                    # Under spawn the workers are children of this process.
                    rank_pid=(
                        os.getpid() if self.multiprocessing_context == "spawn" else None
                    ),
                )
                if self.num_workers > 0
                else None
            ),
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
        self, idx: int, patch_size: int, sampled_hw_p: int, target_t: int | None = None
    ) -> tuple[int, OlmoEarthSample]:
        """Get a dataset item."""
        args = GetItemArgs(
            idx=idx,
            patch_size=patch_size,
            sampled_hw_p=sampled_hw_p,
            token_budget=self.token_budget,
            tokenization_config=self.tokenization_config,
            target_t=target_t,
            budget_exclude_modalities=self.budget_exclude_modalities,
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
            mock_naip_10 = rng.random((1024, 1024, 1, 4), dtype=np.float32)
            output_dict[Modality.NAIP_10.name] = mock_naip_10
        if Modality.SENTINEL1.name in self.dataset.training_modalities:
            mock_sentinel1 = rng.random(
                (standard_hw, standard_hw, 12, 2), dtype=np.float32
            )
            output_dict[Modality.SENTINEL1.name] = mock_sentinel1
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
        if Modality.BLUETOPO.name in self.dataset.training_modalities:
            mock_bluetopo = rng.random(
                (standard_hw, standard_hw, 1, 1), dtype=np.float32
            )
            output_dict[Modality.BLUETOPO.name] = mock_bluetopo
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
        if Modality.WORLDCEREAL.name in self.dataset.training_modalities:
            mock_worldcereal = rng.random(
                (standard_hw, standard_hw, 1, Modality.WORLDCEREAL.num_bands),
                dtype=np.float32,
            )
            output_dict[Modality.WORLDCEREAL.name] = mock_worldcereal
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

    def get_mock_batch(
        self,
        patch_size: int = 1,
        num_timesteps: int = 12,
        location_query_patch_size: int | None = None,
        sampled_hw_p: int = 6,
    ) -> Any:
        """Get a mock batch, for dry-run of forward and backward pass.

        Returns the appropriate batch format based on num_masked_views:
        - 1: (patch_size, MaskedOlmoEarthSample, location_query_patch_size) - single masked view
        - 2: (patch_size, MaskedOlmoEarthSample, MaskedOlmoEarthSample,
          location_query_patch_size) - double masked

        ``location_query_patch_size`` is the one given (default ``patch_size``) with a
        ``max_location_queries`` budget and None without. The defaults (patch size 1, 12
        timesteps, location query patch size 1) are the trainer's dry-run batch.
        ``sampled_hw_p`` is the grid size in tokens. ``num_timesteps`` is a cap: each
        mock sample keeps at most 1,500 tokens, so with many modalities it gets fewer
        timesteps (5 of 12 for the v1.3 RC modalities on the 6x6 grid).
        """
        logger.info("Getting mock batch NOT FROM DATASET")
        logger.info(f"Training modalities: {self.dataset.training_modalities}")
        logger.info(f"num_masked_views: {self.num_masked_views}")
        rng = get_rng(42)
        batch_size = self.global_batch_size // self.dp_world_size

        # Generate mock samples
        mock_samples = [
            subset_sample_default(
                self._get_mock_sample(rng),
                patch_size=patch_size,
                max_tokens_per_instance=1500,
                sampled_hw_p=sampled_hw_p,
                current_length=12,
                target_t=num_timesteps,
            )
            for _ in range(batch_size)
        ]

        # Pass raw samples to the collator - the batched collators handle
        # transform + masking internally when num_masked_views > 0
        collated_sample = self.collator(
            [(patch_size, sample) for sample in mock_samples]
        )

        if self.max_location_queries is None:
            location_query_patch_size = None
        elif location_query_patch_size is None:
            location_query_patch_size = patch_size
        return (*collated_sample, location_query_patch_size)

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

    def __init__(self, data_loader: OlmoEarthDataLoader, continuous: bool = False):
        """Initialize the IterableDatasetWrapper.

        Args:
            data_loader: The loader whose batches to build.
            continuous: Run from epoch to epoch without stopping, each batch tagged
                with its epoch and index (see
                :meth:`OlmoEarthDataLoader._iter_continuous_loader`).
        """
        self.data_loader = data_loader
        self.continuous = continuous
        # The collator's masking strategy can count the batches it has masked
        # (RandomIncreasingMaskingStrategy), so a reused worker restarts each epoch
        # from this unused copy, as a freshly spawned worker would.
        self._initial_collator = copy.deepcopy(data_loader.collator)
        self.rngs = self._build_shape_rngs()
        # Dataloader-side masking configuration
        self.transform = data_loader.transform
        self.masking_strategy = data_loader.masking_strategy
        self.masking_strategy_b = data_loader.masking_strategy_b
        self.num_masked_views = data_loader.num_masked_views

    def _build_shape_rngs(self) -> list[np.random.Generator]:
        """One shape generator per worker, seeded from the loader's current epoch.

        These generators drive only the per-rank-batch shape draws, which never
        depend on the sampled data. Worker i on every rank iterates the same global
        batches in the same order, so seeding without the rank keeps every rank's
        draws identical (shared_batch_shapes); the rank-0 seed is the same either way.
        """
        dl = self.data_loader
        workers = dl.num_workers or 1
        rank_offset = 0 if dl.shared_batch_shapes else dl.dp_rank
        if dl.independent_shape_seeds:
            return [
                np.random.default_rng([dl.seed, dl.epoch, rank_offset, i])
                for i in range(workers)
            ]
        return [
            get_rng(dl.seed + dl.epoch + rank_offset * workers + i)
            for i in range(workers)
        ]

    def _start_next_epoch(self) -> None:
        """In a worker, move its copy of the loader on to the next epoch.

        A persistent worker holds the copy of the loader it was spawned with and
        hears nothing from the main process between epochs. So once it has yielded
        an epoch's last batch it does to its copy what the trainer does to the main
        process's loader: the next epoch number and no resume offset. It also
        rebuilds the shape generators exactly as a fresh wrapper would and takes an
        unused collator. The worker's global RNGs (used by crops, masking and
        transforms) are left running.
        """
        if self.worker_info is None:
            # The loader is the caller's own, not a copy; the caller moves it on.
            return
        self.data_loader._epoch = self.data_loader.epoch + 1
        self.data_loader.batches_processed = 0
        self.data_loader.collator = copy.deepcopy(self._initial_collator)
        self.rngs = self._build_shape_rngs()

    def _get_batch_item_params_iterator(
        self,
        indices: np.ndarray,
        patch_size_list: list[int],
        hw_p_to_sample: list[int],
        rank_batch_size: int,
    ) -> Iterator[tuple[int, int, int, int, int | None]]:
        """Yield ``(idx, patch_size, sampled_hw_p, target_t, location_query_patch_size)`` per instance.

        See the OlmoEarthDataLoader.__init__ docstring for a description
        of the subsetting behaviour.
        """
        dl = self.data_loader
        patch_size_array = np.array(patch_size_list)
        hw_p_to_sample_array = np.array(hw_p_to_sample)
        instances_processed = 0

        budget = dl.token_budget
        max_t_data = dl.max_timesteps
        space_time_bandsets = dl._space_time_bandsets
        space_only_bandsets = dl._space_only_bandsets
        static_bs = dl._static_bandsets
        time_bs = dl._time_bandsets
        time_priority_prob = dl.time_priority_prob
        temporal_bias = dl.temporal_bias
        min_tokens = dl.min_tokens_per_instance
        max_location_queries = dl.max_location_queries

        def max_t_for(hw: int) -> int:
            """Largest number of timesteps that fits the budget for this grid."""
            if budget is None:
                return max_t_data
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
            fixed = space_only_bandsets * hw * hw + static_bs
            per_t = space_time_bandsets * hw * hw + time_bs
            if fixed >= min_tokens:  # floor already met by the fixed spatial tokens
                return 1
            if per_t <= 0:  # no time-varying modalities and floor unmet
                return max_t_data + 1  # unsatisfiable -> grid dropped below
            return int(max(1, -(-(min_tokens - fixed) // per_t)))  # ceil division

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

        for idx in indices:
            if instances_processed % rank_batch_size == 0:
                patch_size = int(rng.choice(patch_size_array))
                # Bound the grid so sampled_hw_p * patch_size fits the tile extent.
                grid_cap = dl.tile_size // patch_size
                grids = hw_p_to_sample_array[
                    (hw_p_to_sample_array > 0) & (hw_p_to_sample_array <= grid_cap)
                ]
                # A grid is a candidate only if some timestep count satisfies both
                # the budget ceiling and the token floor: min_t_for <= max_t_for.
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
                        f"tile_size={dl.tile_size}. Check sampled_hw_p_list, "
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

        With ``continuous`` the iterator does not end: after an epoch's last batch it
        starts the next epoch, and every batch is yielded as ``(epoch, index in the
        epoch, batch)``.
        """
        if not self.continuous:
            yield from self._iter_epoch()
            # Reached only when the epoch was yielded to its end.
            self._start_next_epoch()
            return
        while True:
            dl = self.data_loader
            epoch, first = dl.epoch, dl.batches_processed
            worker_id = self.worker_info.id if self.worker_info is not None else 0
            workers = (
                self.worker_info.num_workers if self.worker_info is not None else 1
            )
            for j, batch in enumerate(self._iter_epoch()):
                yield (epoch, first + worker_id + j * workers, batch)
            self._start_next_epoch()

    def _iter_epoch(self) -> Iterator[Any]:
        """This worker's batches of the loader's current epoch."""
        if self.continuous:
            # The main process writes an epoch's order to a file only when the trainer
            # reaches that epoch, which can be after this worker starts on it; the
            # order is a pure function of the seed and epoch, so build it here.
            global_indices = self.data_loader._build_global_indices()
        else:
            global_indices = self.data_loader.get_global_indices()
        indices = self.data_loader._get_local_instance_indices(global_indices)

        # Create iterator that fetches samples from the dataset, each carrying the
        # location-query patch size of its rank batch.
        instance_iterator = (
            (
                self.data_loader._get_dataset_item(
                    int(idx), patch_size, sampled_hw_p, target_t
                ),
                location_query_patch_size,
            )
            for idx, patch_size, sampled_hw_p, target_t, location_query_patch_size in (
                self._get_batch_item_params_iterator(
                    indices,
                    self.data_loader.patch_sizes,
                    self.data_loader.sampled_hw_p_list,
                    self.data_loader.rank_batch_size,
                )
            )
        )

        yield from (
            (
                *self.data_loader.collator([item for item, _ in batch]),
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
    # An explicit no-op by default, so transform_config.transform_type can be overridden.
    transform_config: TransformConfig | None = field(default_factory=TransformConfig)
    masking_config: MaskingConfig | None = None
    masking_config_b: MaskingConfig | None = None
    num_masked_views: int = 1  # 1 = single, 2 = double
    tokenization_config: TokenizationConfig | None = None
    # Per-sample location-query budget: if set, each rank batch draws a
    # location_query_patch_size (pixels per location query along each side) that fits it.
    max_location_queries: int | None = None
    # Draw the same batch shape on every data-parallel rank so no rank waits at the
    # gradient all-reduce for one that drew a much larger shape. False gives each
    # rank its own shapes, which changes training; see OlmoEarthDataLoader.
    shared_batch_shapes: bool = True
    # See OlmoEarthDataLoader: keep persistent workers going across epoch boundaries
    # (same batches), and seed the shape generators independently per worker and epoch
    # (changes the shapes drawn).
    prefetch_across_epochs: bool = False
    independent_shape_seeds: bool = False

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
            shared_batch_shapes=self.shared_batch_shapes,
            prefetch_across_epochs=self.prefetch_across_epochs,
            independent_shape_seeds=self.independent_shape_seeds,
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
