"""OlmoEarth Pretrain DataLoader."""

import atexit
import copy
import functools
import logging
import math
import multiprocessing as mp
import os
import random
import signal
import weakref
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
    get_local_rank,
    get_local_world_size,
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
from olmoearth_pretrain.data.cpu_affinity import pin_main_thread, rank_cpu_split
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


def _init_worker(
    worker_id: int, cpus: tuple[int, ...] | None = None, nice: int = 0
) -> None:
    """Worker init: ignore SIGTERM, and pin to ``cpus`` if given (reserved cores)."""
    _worker_ignore_sigterm(worker_id)
    if cpus:
        os.sched_setaffinity(0, cpus)  # type: ignore[attr-defined]
    if nice:
        os.nice(nice)


def _shutdown_persistent_workers(
    loader_ref: "weakref.ref[OlmoEarthDataLoader]",
) -> None:
    """Exit handler: stop a loader's live workers before multiprocessing's cleanup.

    At interpreter exit, multiprocessing's own handler SIGTERMs live daemonic
    children and then joins them. Our workers ignore SIGTERM (see
    :func:`_worker_ignore_sigterm`), so if any are still alive the join blocks
    forever and the process never exits. That happens whenever training ends with
    a loader iterator still open -- always for the loader reused across epochs,
    and for any run that stops mid-epoch. Shutting the iterator down sends the
    workers torch's normal stop sentinel instead, which they do honor.
    """
    loader = loader_ref()
    if loader is not None:
        loader.shutdown_workers()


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
        shared_batch_shapes: bool = False,
        reserved_cores_per_rank: int = 0,
        pin_main_thread: bool = False,
        worker_nice: int = 0,
        in_order: bool = True,
        bench_worker_log: bool = False,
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
            reserved_cores_per_rank: Physical CPU cores per local rank that its
                dataloader workers may not use (0 = no affinity changes). Each rank
                gets a block of the node's cores; its workers are pinned to the rest
                of the block. See :mod:`olmoearth_pretrain.data.cpu_affinity`.
            worker_nice: Benchmark-only: nice increment for dataloader workers.
            in_order: Benchmark-only: torch DataLoader ``in_order``.
            bench_worker_log: Benchmark-only: log per-batch worker timings.
            pin_main_thread: With ``reserved_cores_per_rank``, also pin the training
                process's main thread to the reserved cores (other threads stay
                unpinned), from the first batch on.
            shared_batch_shapes: If True, every data-parallel rank draws the same
                ``(patch_size, sampled_hw_p, target_t, location_query_patch_size)`` for
                a given global batch, so ranks do equal work and none waits at the
                gradient all-reduce for a rank that drew a much larger shape. Each
                rank's marginal shape distribution is unchanged (rank 0 draws exactly
                the shapes it drew before); only the cross-rank independence goes
                away, which changes training. If False (default), each rank draws its
                own shapes from a rank-seeded generator.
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
        if pin_main_thread and reserved_cores_per_rank <= 0:
            raise ValueError("pin_main_thread requires reserved_cores_per_rank > 0")
        self.reserved_cores_per_rank = reserved_cores_per_rank
        self.pin_main_thread = pin_main_thread
        self.worker_nice = worker_nice
        self.in_order = in_order
        self.bench_worker_log = bench_worker_log
        self._cpu_split: tuple[set[int], set[int]] | None = None
        self._cpu_split_resolved = False
        self._main_thread_pinned = False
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
        # _iter_batches), plus the shared-memory epoch state its workers read.
        self._persistent_loader: torch.utils.data.DataLoader | None = None
        self._epoch_state: Any = None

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

    def __getstate__(self) -> dict[str, Any]:
        """Drop the persistent torch loader and its shared state when pickled.

        The loader is pickled into each spawned worker (via the dataset wrapper);
        workers must not carry the torch DataLoader (it owns the worker processes)
        and get the shared epoch state through the wrapper instead.
        """
        state = self.__dict__.copy()
        state["_persistent_loader"] = None
        state["_epoch_state"] = None
        return state

    def shutdown_workers(self) -> None:
        """Stop the workers of the loader reused across epochs, if any are running.

        Safe to call more than once; a later epoch starts fresh workers.
        """
        loader = self._persistent_loader
        iterator = getattr(loader, "_iterator", None) if loader is not None else None
        if iterator is not None:
            iterator._shutdown_workers()
            assert loader is not None
            loader._iterator = None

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
        Each epoch, the epoch number, the resume offset and the worker RNG base
        seed are written to shared memory, and the workers pick them up when the
        iteration restarts (see :meth:`_IterableDatasetWrapper._sync_epoch_state`).

        Every batch -- order, shapes and masks -- is identical to building a fresh
        loader per epoch: the base seed is drawn with the same call, from the same
        generator, at the same point in the run as a fresh iterator would draw it,
        and the workers reseed exactly as torch seeds new workers.
        """
        if not self._uses_persistent_loader():
            return self._maybe_pin_main_thread(
                self._build_torch_loader(_IterableDatasetWrapper(self))
            )

        if self._persistent_loader is None:
            ctx = torch.multiprocessing.get_context(self.multiprocessing_context)
            # [epoch, batches_processed, worker base seed or -1 to keep the seed
            # torch assigned when it started the workers].
            self._epoch_state = ctx.RawArray("q", 3)
            self._persistent_loader = self._build_torch_loader(
                _IterableDatasetWrapper(self, epoch_state=self._epoch_state)
            )
            # Registered after multiprocessing's own exit handler, so it runs first.
            atexit.register(_shutdown_persistent_workers, weakref.ref(self))
            # The first iterator draws its own base seed and seeds the new workers.
            base_seed = -1
        else:
            # What torch's _BaseDataLoaderIter.__init__ draws for a fresh iterator
            # (the loader has no generator, so this is the default CPU generator).
            base_seed = int(torch.empty((), dtype=torch.int64).random_().item())

        self._epoch_state[0] = self.epoch
        self._epoch_state[1] = self.batches_processed
        self._epoch_state[2] = base_seed
        return self._maybe_pin_main_thread(self._persistent_loader)

    def _resolve_cpu_split(self) -> tuple[set[int], set[int]] | None:
        """This rank's (reserved, worker) CPUs, computed once in the main process."""
        if self.reserved_cores_per_rank <= 0 or self.num_workers == 0:
            return None
        if self._cpu_split is None and not self._cpu_split_resolved:
            self._cpu_split_resolved = True
            self._cpu_split = rank_cpu_split(
                get_local_rank(),
                get_local_world_size(),
                self.reserved_cores_per_rank,
            )
            if self._cpu_split is not None:
                reserved, workers = self._cpu_split
                logger.info(
                    "Reserved CPUs %s for the training process; workers on %s",
                    sorted(reserved),
                    sorted(workers),
                )
        return self._cpu_split

    def _maybe_pin_main_thread(
        self, batches: Iterable[OlmoEarthSample]
    ) -> Iterable[OlmoEarthSample]:
        """Pin the main thread once the first batch arrives (helper threads exist)."""
        if not self.pin_main_thread or self._main_thread_pinned:
            return batches
        split = self._resolve_cpu_split()
        if split is None:
            return batches
        reserved = split[0]

        def pin_after_first() -> Iterator[OlmoEarthSample]:
            iterator = iter(batches)
            for batch in iterator:
                if not self._main_thread_pinned:
                    pin_main_thread(reserved)
                    self._main_thread_pinned = True
                    logger.info("Pinned the main thread to CPUs %s", sorted(reserved))
                yield batch

        return pin_after_first()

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
            in_order=getattr(self, "in_order", True),
            persistent_workers=(
                self.persistent_workers if self.num_workers > 0 else False
            ),
            multiprocessing_context=(
                self.multiprocessing_context if self.num_workers > 0 else None
            ),
            worker_init_fn=self._worker_init_fn() if self.num_workers > 0 else None,
            timeout=0,
        )

    def _worker_init_fn(self) -> Callable[[int], None]:
        split = self._resolve_cpu_split()
        cpus = None if split is None else tuple(sorted(split[1]))
        nice = getattr(self, "worker_nice", 0)
        return functools.partial(_init_worker, cpus=cpus, nice=nice)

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

    def __init__(self, data_loader: OlmoEarthDataLoader, epoch_state: Any = None):
        """Initialize the IterableDatasetWrapper.

        Args:
            data_loader: The loader whose data this wraps.
            epoch_state: Shared-memory ``[epoch, batches_processed, base_seed]``
                written by the main process each epoch when one torch DataLoader is
                reused across epochs; None when a fresh wrapper is built per epoch.
        """
        self.data_loader = data_loader
        self._epoch_state = epoch_state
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
        return [
            get_rng(dl.seed + dl.epoch + rank_offset * workers + i)
            for i in range(workers)
        ]

    def _sync_epoch_state(self) -> None:
        """In a reused worker, adopt the epoch the main process just started.

        A persistent worker holds the copy of the loader it was spawned with, so
        the epoch, resume offset and per-epoch generators would otherwise be stale.
        Rebuilds the shape generators exactly as a fresh wrapper would, and reseeds
        the worker's global RNGs (used by masking and transforms) exactly as torch
        seeds a freshly started worker from a new iterator's base seed.
        """
        if self._epoch_state is None:
            return
        epoch, batches_processed, base_seed = (int(v) for v in self._epoch_state[:])
        self.data_loader._epoch = epoch
        self.data_loader.batches_processed = batches_processed
        self.data_loader.collator = copy.deepcopy(self._initial_collator)
        self.rngs = self._build_shape_rngs()
        worker_info = self.worker_info
        if base_seed >= 0 and worker_info is not None:
            from torch.utils.data._utils.worker import _generate_state

            seed = base_seed + worker_info.id
            random.seed(seed)
            torch.manual_seed(seed)
            np.random.seed(_generate_state(base_seed, worker_info.id))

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
        """
        self._sync_epoch_state()
        global_indices = self.data_loader.get_global_indices()
        indices = self.data_loader._get_local_instance_indices(global_indices)
        if getattr(self.data_loader, "bench_worker_log", False):
            return _bench_timed_batches(self, indices)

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

        return (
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


def _bench_timed_batches(
    self: "_IterableDatasetWrapper", indices: Any
) -> Iterator[Any]:
    """Benchmark-only twin of ``__iter__``'s batching, logging per-batch build times."""
    import json
    import time

    dl = self.data_loader
    info = self.worker_info
    wid = info.id if info is not None else 0
    out_dir = Path(str(dl.work_dir)) / "bench" / "workers"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = open(out_dir / f"rank{dl.dp_rank}_w{wid}.jsonl", "a")
    ds = dl.dataset
    # [total read s, max single read s, cache misses]; shared across epochs.
    read_acc = getattr(ds, "_bench_read_acc", None)
    if read_acc is None:
        read_acc = ds._bench_read_acc = [0.0, 0.0, 0]
        orig_read = ds.read_h5_file  # type: ignore[union-attr]
        cache_dir = getattr(ds, "cache_dir", None)

        def timed_read(path: Any) -> Any:
            if cache_dir is not None and not (cache_dir / path.name).exists():
                read_acc[2] += 1
            t = time.perf_counter()
            r = orig_read(path)
            d = time.perf_counter() - t
            read_acc[0] += d
            read_acc[1] = max(read_acc[1], d)
            return r

        ds.read_h5_file = timed_read  # type: ignore[method-assign,union-attr]
    read_acc[0] = read_acc[1] = 0.0
    read_acc[2] = 0
    params = self._get_batch_item_params_iterator(
        indices,
        dl.patch_sizes,  # type: ignore[arg-type]
        dl.sampled_hw_p_list,
        dl.rank_batch_size,
    )
    batch: list = []
    k = 0
    t0 = time.perf_counter()
    item_max = 0.0
    for idx, patch_size, sampled_hw_p, target_t, lqps in params:
        ti = time.perf_counter()
        batch.append(dl._get_dataset_item(int(idx), patch_size, sampled_hw_p, target_t))
        item_max = max(item_max, time.perf_counter() - ti)
        if len(batch) == dl.rank_batch_size:
            t1 = time.perf_counter()
            out = dl.collator(batch)
            t2 = time.perf_counter()
            f.write(
                json.dumps(
                    {
                        "w": wid,
                        "epoch": dl.epoch,
                        "k": k,
                        "ps": patch_size,
                        "hw": sampled_hw_p,
                        "t": target_t,
                        "lq": lqps,
                        "items": t1 - t0,
                        "item_max": item_max,
                        "read": read_acc[0],
                        "read_max": read_acc[1],
                        "miss": read_acc[2],
                        "collate": t2 - t1,
                        "cpu": time.process_time(),
                        "done": time.time(),
                    }
                )
                + "\n"
            )
            if k % 8 == 0:
                f.flush()
            yield (*out, lqps)
            batch = []
            k += 1
            item_max = 0.0
            read_acc[0] = read_acc[1] = 0.0
            read_acc[2] = 0
            t0 = time.perf_counter()
    f.flush()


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
    # gradient all-reduce for one that drew a much larger shape. Changes training
    # (cross-rank shape independence); see OlmoEarthDataLoader.
    shared_batch_shapes: bool = False
    # Physical CPU cores per local rank kept free of dataloader workers, so the
    # training process does not compete with them (see data/cpu_affinity.py). Same
    # batches either way; only where processes run changes.
    reserved_cores_per_rank: int = 0
    # Also pin the training process's main thread to its reserved cores.
    pin_main_thread: bool = False
    # Benchmark-only: raise dataloader workers' nice value by this much.
    worker_nice: int = 0
    # Benchmark-only: torch DataLoader in_order (False = deliver batches as ready).
    in_order: bool = True
    # Benchmark-only: per-batch worker timings to <work_dir>/bench/workers/.
    bench_worker_log: bool = False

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
            reserved_cores_per_rank=self.reserved_cores_per_rank,
            pin_main_thread=self.pin_main_thread,
            worker_nice=self.worker_nice,
            in_order=self.in_order,
            bench_worker_log=self.bench_worker_log,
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
