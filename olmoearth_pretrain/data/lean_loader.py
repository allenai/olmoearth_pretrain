"""Data loader for the lean 1-GPU training path: raw compact crops, fixed shape buckets.

The source is a compact crop set (one fixed ``crop_px`` x ``crop_px`` window per sample,
stored uncompressed, one ``.npy`` per modality plus small per-row index arrays; format
written by the fr-data branch's ``build_compact_crops.py``). This module only reads it.

Per step the loader draws one :class:`~olmoearth_pretrain.train.lean.buckets.LeanBucket`
(with the bucket weights, or with progress-dependent probabilities from an opt-in
:class:`~olmoearth_pretrain.train.lean.curriculum.BucketCurriculum`) and
``global_batch_size`` rows (the bucket's own ``batch_size``, if set, of the step's rows;
from the bucket's ``source`` when it names one of the loader's extra sets, e.g. a set of
64x64 crops for grids larger than the main set's 32 px),
then on the CPU only chooses each sample's crop window and
timestep window from the index arrays, with the same rules as
``CompactCropDataset.__getitem__`` (and so ``OlmoEarthDataset``): the cropped timeline
between the first and last timestep any masked modality has data, a uniform crop
position, a uniform start among the valid window starts, missing slots marked. It reads
the crop's rows in their storage dtypes into pinned buffers (from RAM, or with ``pread``
from the files) in background threads. Normalization, the column crop, the timestep
gather, missing-value fill and masking all happen on the GPU in the train module
(:mod:`olmoearth_pretrain.train.lean.gpu_batch`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
from olmo_core.data.data_loader import DataLoaderBase
from olmo_core.distributed.utils import get_rank, get_world_size
from upath import UPath

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MAX_SEQUENCE_LENGTH, Modality
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig
from olmoearth_pretrain.train.lean.buckets import (
    BUCKET_PRESETS,
    LeanBucket,
    cap_location_queries,
)
from olmoearth_pretrain.train.lean.curriculum import (
    BucketCurriculum,
    BucketSchedule,
    get_curriculum,
    patch_size_group,
)
from olmoearth_pretrain.train.masking import MaskingStrategy
from olmoearth_pretrain.train.time_budget import time_budget_progress

logger = logging.getLogger(__name__)

_TORCH_DTYPES = {
    "uint16": torch.int16,  # shipped as int16 bits, widened on the GPU
    "int16": torch.int16,
    "float16": torch.float16,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "float32": torch.float32,
    "int32": torch.int32,
}


def _npy_layout(path: str) -> tuple[int, tuple[int, ...], np.dtype]:
    """Byte offset of the data in a .npy file, its shape and dtype."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f"{path}: unsupported .npy version {version}")
        if fortran:
            raise ValueError(f"{path}: expected a C-order array")
        return f.tell(), tuple(shape), np.dtype(dtype)


@dataclass
class CompactSourceConfig(Config):
    """A compact crop set read by the lean loader.

    Args:
        compact_dir: Directory of the set (``meta.json``, ``index/``, ``<modality>.npy``).
        training_modalities: Modalities to load; each must be stored in the set.
        num_samples: Use only the first ``num_samples`` rows (a uniform random subset:
            rows are stored in a seeded random order). None uses every row.
        in_memory: Read the used rows of every modality into RAM at startup (else
            ``pread`` each sample's crop rows from the files every step).
    """

    compact_dir: str
    training_modalities: list[str]
    num_samples: int | None = None
    in_memory: bool = False

    def build(self) -> CompactSource:
        """Open the set."""
        return CompactSource(
            self.compact_dir,
            self.training_modalities,
            num_samples=self.num_samples,
            in_memory=self.in_memory,
        )


class CompactSource:
    """Index arrays, per-row timelines and raw row readers of a compact crop set."""

    INDEX_ARRAYS = (
        "present",
        "timestamps",
        "num_timestamps",
        "has_mask",
        "masks",
        "filled",
        "valid",
    )

    def __init__(
        self,
        compact_dir: str,
        training_modalities: list[str],
        num_samples: int | None = None,
        in_memory: bool = False,
    ) -> None:
        """Open the set's metadata (rows are chosen and read in :meth:`prepare`)."""
        self.compact_dir = str(compact_dir)
        with open(os.path.join(self.compact_dir, "meta.json")) as f:
            self.meta: dict[str, Any] = json.load(f)
        self.crop_px = int(self.meta["crop_px"])
        self.num_rows = int(self.meta["num_rows"])
        self.training_modalities = list(training_modalities)
        self.num_samples = num_samples
        self.in_memory = in_memory
        stored = {m["name"]: m for m in self.meta["modalities"]}
        self.stored_order = [m["name"] for m in self.meta["modalities"]]
        self.stored_multitemporal = list(self.meta["multitemporal_modalities"])
        for name in self.training_modalities:
            if name not in stored:
                raise ValueError(f"{name} is not stored in {self.compact_dir}")
        self.storage_dtype = {
            name: str(stored[name]["storage_dtype"])
            for name in self.training_modalities
        }
        self.multitemporal = [
            m for m in self.training_modalities if m in self.stored_multitemporal
        ]
        self.static = [
            m for m in self.training_modalities if m not in self.multitemporal
        ]
        self.unsigned16 = [
            m for m in self.training_modalities if self.storage_dtype[m] == "uint16"
        ]
        self._layout: dict[str, tuple[int, tuple[int, ...], np.dtype]] = {}
        for name in self.training_modalities:
            path = os.path.join(self.compact_dir, f"{name}.npy")
            offset, shape, dtype = _npy_layout(path)
            if shape[0] != self.num_rows or shape[1] != self.crop_px:
                raise ValueError(f"{path}: shape {shape} does not match meta.json")
            self._layout[name] = (offset, shape, dtype)
        self.sample_indices: np.ndarray | None = None
        self._fds: dict[str, int] = {}
        self._ram: dict[str, np.ndarray] = {}

    # ---------------------------------------------------------------- shapes

    def row_shape(self, name: str) -> tuple[int, int, int, int]:
        """Stored ``(crop_px, crop_px, T_stored, C)`` of a modality."""
        shape = self._layout[name][1]
        return (shape[1], shape[2], shape[3], shape[4])

    def line_bytes(self, name: str) -> int:
        """Bytes of one stored crop row (``crop_px * T * C`` values)."""
        _, shape, dtype = self._layout[name]
        return shape[2] * shape[3] * shape[4] * dtype.itemsize

    # ---------------------------------------------------------------- dataset API

    @property
    def fingerprint_version(self) -> str:
        """Version of :attr:`fingerprint`."""
        return "lean-compact-v1"

    @property
    def fingerprint(self) -> str:
        """Identifies the set and the rows in use."""
        h = hashlib.sha256()
        h.update(
            f"{os.path.normpath(self.compact_dir)},{self.meta.get('build_id')},"
            f"{sorted(self.training_modalities)},{self.num_samples}".encode()
        )
        return h.hexdigest()

    def __len__(self) -> int:
        """Rows in use."""
        if self.sample_indices is None:
            raise ValueError("CompactSource is not prepared")
        return len(self.sample_indices)

    def prepare(self) -> None:
        """Choose the rows, precompute their timelines, optionally load them to RAM."""
        if self.sample_indices is not None:
            return
        idx_dir = os.path.join(self.compact_dir, "index")
        num_rows = self.num_rows if self.num_samples is None else self.num_samples
        if num_rows > self.num_rows:
            raise ValueError(f"num_samples {num_rows} > {self.num_rows} rows")
        index = {
            name: np.asarray(
                np.load(os.path.join(idx_dir, f"{name}.npy"), mmap_mode="r")[:num_rows]
            )
            for name in self.INDEX_ARRAYS
        }
        col = {name: i for i, name in enumerate(self.stored_order)}
        mt_col = {name: i for i, name in enumerate(self.stored_multitemporal)}
        keep = index["valid"].copy()
        spacetime = [
            col[m]
            for m in self.training_modalities
            if Modality.get(m).is_spacetime_varying
        ]
        if spacetime:
            keep &= index["present"][:, spacetime].any(axis=1)
        rows = np.flatnonzero(keep)
        self.sample_indices = rows
        self.present = index["present"][rows][
            :, [col[m] for m in self.training_modalities]
        ]  # [R, M] in training-modality order
        mt_cols = [mt_col[m] for m in self.multitemporal]
        nt = index["num_timestamps"][rows].astype(np.int64)
        in_timeline = np.arange(MAX_SEQUENCE_LENGTH)[None, :] < nt[:, None]
        self.has_mask = index["has_mask"][rows][:, mt_cols]  # [R, M_mt]
        masks = index["masks"][rows][:, mt_cols] & in_timeline[:, None]
        self.filled = index["filled"][rows][:, mt_cols]  # [R, M_mt, 12]
        union = (masks & self.has_mask[..., None]).any(axis=1)  # [R, 12]
        any_mask = self.has_mask.any(axis=1)
        has_valid = union.any(axis=1)
        first = np.where(any_mask & has_valid, union.argmax(axis=1), 0)
        last = np.where(
            any_mask & has_valid,
            MAX_SEQUENCE_LENGTH - 1 - union[:, ::-1].argmax(axis=1),
            nt - 1,
        )
        # Masked modalities with no data at all: OlmoEarthDataset would fail on such a
        # row; here every multitemporal modality of it is treated as missing.
        self.no_data = any_mask & ~has_valid
        self.first = first
        self.last = last
        self.current_length = last - first + 1
        self.any_mask = any_mask
        # Union mask re-indexed from the cropped timeline's start.
        shift_idx = np.minimum(first[:, None] + np.arange(MAX_SEQUENCE_LENGTH), 11)
        self.union_from_first = np.take_along_axis(union, shift_idx, axis=1) & (
            np.arange(MAX_SEQUENCE_LENGTH)[None, :] < self.current_length[:, None]
        )
        self.shifts = np.where(self.has_mask, first[:, None], 0)  # [R, M_mt]
        self.timestamps = index["timestamps"][rows]  # [R, 12, 3]
        logger.info(
            f"CompactSource: {len(rows)} of {num_rows} rows ({self.num_rows} in the set); "
            f"{int(self.no_data.sum())} with no multitemporal data"
        )
        if self.in_memory:
            self._load_to_ram(num_rows)

    def _load_to_ram(
        self, num_rows: int, threads: int = 32, chunk_rows: int = 256
    ) -> None:
        """Read rows ``[0, num_rows)`` of every modality into RAM, in parallel chunks.

        One sequential stream from Weka reads ~0.1-0.2 GB/s; many concurrent
        ``preadv`` calls of a few MB each read several GB/s.
        """
        start = time.monotonic()
        tasks = []
        for name in self.training_modalities:
            offset, shape, dtype = self._layout[name]
            arr = np.empty((num_rows, *shape[1:]), dtype=dtype)
            self._ram[name] = arr
            row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
            path = os.path.join(self.compact_dir, f"{name}.npy")
            for a in range(0, num_rows, chunk_rows):
                b = min(num_rows, a + chunk_rows)
                tasks.append((path, arr, a, b, offset + a * row_bytes))

        def read(task: tuple[str, np.ndarray, int, int, int]) -> int:
            path, arr, a, b, position = task
            view = memoryview(arr[a:b]).cast("B")
            fd = os.open(path, os.O_RDONLY)
            try:
                done = 0
                while done < view.nbytes:
                    got = os.preadv(fd, [view[done:]], position + done)
                    if got <= 0:
                        raise OSError(f"short read of {path} rows {a}:{b}")
                    done += got
            finally:
                os.close(fd)
            return done

        with ThreadPoolExecutor(max_workers=threads) as pool:
            total = sum(pool.map(read, tasks))
        seconds = time.monotonic() - start
        logger.info(
            f"CompactSource: loaded {total / 2**30:.1f} GiB of {num_rows} rows into RAM in "
            f"{seconds:.0f}s ({total / 2**30 / max(seconds, 1e-6):.2f} GiB/s)"
        )

    # ---------------------------------------------------------------- reads

    def read_lines(self, name: str, row: int, start_h: int, out: np.ndarray) -> None:
        """Write rows ``start_h : start_h + len(out)`` of stored row ``row`` into ``out``."""
        if self._ram:
            out[...] = self._ram[name][row, start_h : start_h + out.shape[0]].view(
                out.dtype
            )
            return
        fd = self._fds.get(name)
        if fd is None:
            fd = os.open(os.path.join(self.compact_dir, f"{name}.npy"), os.O_RDONLY)
            self._fds[name] = fd
        offset, shape, _ = self._layout[name]
        line = self.line_bytes(name)
        position = offset + row * shape[1] * line + start_h * line
        view = memoryview(out).cast("B")
        got = os.preadv(fd, [view], position)
        if got != view.nbytes:
            raise OSError(f"short read of {name} row {row}")


def _check_compatible(main: CompactSource, extra: CompactSource, name: str) -> None:
    """An extra source must ship the main source's modalities in the same layout."""
    if extra.training_modalities != main.training_modalities:
        raise ValueError(
            f"extra source {name!r} has training modalities {extra.training_modalities}, "
            f"the main source {main.training_modalities}"
        )
    for modality in main.training_modalities:
        if extra.storage_dtype[modality] != main.storage_dtype[modality] or (
            extra.row_shape(modality)[2:] != main.row_shape(modality)[2:]
        ):
            raise ValueError(
                f"extra source {name!r} stores {modality} as "
                f"{extra.storage_dtype[modality]} {extra.row_shape(modality)}, the main "
                f"source as {main.storage_dtype[modality]} {main.row_shape(modality)}"
            )


@dataclass
class LeanRawBatch:
    """One lean step's batch: pinned raw crops and the per-sample windows.

    See :meth:`olmoearth_pretrain.train.lean.gpu_batch.GpuBatchAssembler.assemble`
    for the tensor layouts.
    """

    bucket_index: int
    bucket: LeanBucket
    raw: dict[str, torch.Tensor]
    col0: torch.Tensor
    slots: torch.Tensor
    valid_mt: torch.Tensor
    present: torch.Tensor
    timestamps: torch.Tensor
    rows: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # The training progress the loader's curriculum drew the bucket at (None: no
    # curriculum).
    curriculum_progress: float | None = None

    @property
    def batch_size(self) -> int:
        """Samples in the batch."""
        return int(self.col0.shape[0])

    def tensors(self) -> dict[str, torch.Tensor]:
        """Every tensor, keyed as the train module's static inputs."""
        out = {f"raw/{k}": v for k, v in self.raw.items()}
        out.update(
            col0=self.col0,
            slots=self.slots,
            valid_mt=self.valid_mt,
            present=self.present,
            timestamps=self.timestamps,
        )
        return out


class LeanBatch(NamedTuple):
    """What the lean loader yields: ``(patch_size, raw batch, location_query_patch_size)``.

    Shaped like the v1.3 loader's ``(patch_size, sample, location_query_patch_size)``
    so callbacks that read ``batch[1].batch_size`` keep working.
    """

    patch_size: int
    data: LeanRawBatch
    location_query_patch_size: int


class LeanDataLoader(DataLoaderBase):
    """Yields :class:`LeanBatch` es from a :class:`CompactSource`, one bucket per step.

    With ``curriculum`` (default None: fixed probabilities = the bucket weights), each
    step's bucket probabilities are ``curriculum``'s at the training progress when the
    step's batch is built: ``progress_fn()`` (default: the wall-clock progress that
    :class:`~olmoearth_pretrain.train.time_budget.TimeBudgetCallback` publishes; batches
    are built up to ``prefetch_batches`` steps ahead, a lag of under a second), or
    ``global step / curriculum_steps`` when ``curriculum_steps`` is set (then the bucket
    sequence depends only on the seed). Either way the draw is one ``rng.choice`` with
    the step's seeded generator, as without a curriculum: the same seed and progress
    give the same bucket and windows, and progress values that give the same
    probabilities give exactly the batches the fixed-weight loader gives.

    ``extra_sources`` (default none) are further compact crop sets, by name, with the
    same modalities and storage dtypes as ``source``; a bucket whose ``source`` names
    one reads its rows from it (e.g. 64x64 crops for 48-64 px buckets). The epoch is
    ``source``'s; an extra set's rows for step ``s`` are the next rows of a per-epoch
    permutation of that set from position ``s * global_batch_size`` (wrapping), so each
    step's rows depend only on the seed, epoch and step, as for the main set.
    """

    def __init__(
        self,
        source: CompactSource,
        work_dir: UPath,
        global_batch_size: int,
        buckets: list[LeanBucket],
        seed: int,
        masking_strategy: MaskingStrategy,
        min_patch_size: int,
        max_patch_size: int,
        token_budget: int | None = None,
        num_io_threads: int = 16,
        prefetch_batches: int = 8,
        dp_world_size: int = 1,
        dp_rank: int = 0,
        fs_local_rank: int = 0,
        curriculum: BucketCurriculum | None = None,
        curriculum_steps: int | None = None,
        progress_fn: Callable[[], float] | None = None,
        extra_sources: dict[str, CompactSource] | None = None,
    ) -> None:
        """Create the loader; see :class:`LeanDataLoaderConfig`."""
        super().__init__(
            work_dir=work_dir,
            global_batch_size=global_batch_size,
            dp_world_size=dp_world_size,
            dp_rank=dp_rank,
            fs_local_rank=fs_local_rank,
        )
        if dp_world_size != 1:
            raise ValueError("the lean loader is single-GPU (dp_world_size must be 1)")
        if not buckets:
            raise ValueError("the lean loader needs at least one bucket")
        self.dataset = source
        self.extra_sources: dict[str, CompactSource] = dict(extra_sources or {})
        for name, extra in self.extra_sources.items():
            _check_compatible(source, extra, name)
            extra.prepare()  # no-op when prepared
        self.buckets = list(buckets)
        for bucket in self.buckets:
            bucket_source = self.source_of(bucket)
            bucket.validate(
                crop_px=bucket_source.crop_px, max_patch_size=max_patch_size
            )
            if bucket.timesteps > MAX_SEQUENCE_LENGTH:
                raise ValueError(f"bucket {bucket} has more than 12 timesteps")
            # At most the global batch, and at most the rows of an extra source.
            rows = bucket.resolved_batch_size(global_batch_size)
            if bucket.source is not None and rows > len(bucket_source):
                raise ValueError(
                    f"bucket {bucket} takes {rows} rows per step, source "
                    f"{bucket.source!r} has {len(bucket_source)}"
                )
        weights = np.array([b.weight for b in self.buckets], dtype=np.float64)
        self.bucket_probs = weights / weights.sum()
        if curriculum_steps is not None and curriculum_steps < 1:
            raise ValueError(f"curriculum_steps must be >= 1, got {curriculum_steps}")
        self.schedule: BucketSchedule | None = (
            curriculum.bind(self.buckets) if curriculum is not None else None
        )
        self.curriculum_steps = curriculum_steps
        self.progress_fn = progress_fn or time_budget_progress
        self._logged_decile = -1
        if self.schedule is not None:
            logger.info(
                f"lean loader: bucket curriculum {self.schedule.name!r} over "
                f"{len(self.buckets)} buckets, progress from "
                + (
                    f"global step / {curriculum_steps}"
                    if curriculum_steps
                    else "the wall-clock time budget"
                )
                + "; step shares by patch-size group at progress 0 / 0.5 / 1: "
                + " / ".join(
                    self.describe_mixture(self.schedule.probs(p)) for p in (0, 0.5, 1)
                )
            )
        self.seed = seed
        self.masking_strategy = masking_strategy
        self.min_patch_size = min_patch_size
        self.max_patch_size = max_patch_size
        self.token_budget = token_budget
        self.max_timesteps = max(b.timesteps for b in self.buckets)
        self.num_io_threads = num_io_threads
        self.prefetch_batches = prefetch_batches
        self._pool: ThreadPoolExecutor | None = None
        self._perm: np.ndarray | None = None
        self._extra_perms: dict[str, np.ndarray] = {}
        self._mock_cache: dict[int, LeanBatch] = {}
        for name, extra in self.extra_sources.items():
            used = [str(b) for b in self.buckets if b.source == name]
            logger.info(
                f"lean loader: extra source {name!r} ({extra.compact_dir}, "
                f"{extra.crop_px} px, {len(extra)} rows, "
                f"{'in RAM' if extra.in_memory else 'pread'}) for {used}"
            )

    # ------------------------------------------------------------ DataLoaderBase

    @property
    def total_batches(self) -> int:
        """Batches per epoch."""
        return len(self.dataset) // self.global_batch_size

    def state_dict(self) -> dict[str, Any]:
        """Position in the data order."""
        return {
            "dataset_fingerprint_version": self.dataset.fingerprint_version,
            "dataset_fingerprint": self.dataset.fingerprint,
            "batches_processed": self.batches_processed,
            "seed": self.seed,
            # None before the first reshuffle (the Trainer saves a step-0 checkpoint).
            "epoch": getattr(self, "_epoch", None),
            **(
                {
                    "extra_source_fingerprints": {
                        name: extra.fingerprint
                        for name, extra in self.extra_sources.items()
                    }
                }
                if self.extra_sources
                else {}
            ),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Resume from :meth:`state_dict`."""
        if state_dict.get("dataset_fingerprint") != self.dataset.fingerprint:
            logger.warning("Restoring lean loader state from a different data source")
        extra = {name: src.fingerprint for name, src in self.extra_sources.items()}
        if state_dict.get("extra_source_fingerprints", {}) != extra:
            logger.warning("Restoring lean loader state with different extra sources")
        self.seed = state_dict["seed"]
        self.batches_processed = state_dict["batches_processed"]
        if state_dict["epoch"] is not None:
            self._epoch = int(state_dict["epoch"])

    def reshuffle(self, epoch: int | None = None, **kwargs: Any) -> None:
        """Fix the epoch's row order."""
        del kwargs
        if epoch is None:
            epoch = 1 if self._epoch is None else self._epoch + 1
        self._epoch = epoch
        self._perm = np.random.default_rng([self.seed, epoch]).permutation(
            len(self.dataset)
        )
        self._extra_perms = {
            name: np.random.default_rng(
                [self.seed, epoch, 2, zlib.crc32(name.encode())]
            ).permutation(len(extra))
            for name, extra in self.extra_sources.items()
        }

    def get_mock_batch(self, bucket_index: int = 0) -> LeanBatch:
        """A synthetic batch of one bucket: every modality and timestep present."""
        if bucket_index not in self._mock_cache:
            self._mock_cache[bucket_index] = self._synthetic_batch(bucket_index)
        return self._mock_cache[bucket_index]

    def _iter_batches(self) -> Iterator[LeanBatch]:
        if self._perm is None:
            raise RuntimeError("call reshuffle() before iterating")
        start = self.batches_processed
        stop_event = threading.Event()
        q: queue.Queue = queue.Queue(maxsize=self.prefetch_batches)

        def produce() -> None:
            try:
                for step in range(start, self.total_batches):
                    if stop_event.is_set():
                        return
                    batch = self._make_batch(step)
                    while not stop_event.is_set():
                        try:
                            q.put(batch, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                q.put(None)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
                q.put(exc)

        thread = threading.Thread(target=produce, name="lean-loader", daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_event.set()
            thread.join(timeout=30)

    # ------------------------------------------------------------ batch building

    def _executor(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self.num_io_threads, thread_name_prefix="lean-io"
            )
        return self._pool

    def source_of(self, bucket: LeanBucket) -> CompactSource:
        """The compact crop set a bucket reads."""
        if bucket.source is None:
            return self.dataset
        extra = self.extra_sources.get(bucket.source)
        if extra is None:
            raise ValueError(
                f"bucket {bucket} reads source {bucket.source!r}, which the loader does "
                f"not have (extra sources: {sorted(self.extra_sources)}); set "
                "LeanDataLoaderConfig.extra_sources (recipes: FR_LEAN_COMPACT_DIR_WIDE)"
            )
        return extra

    def step_rows(self, bucket: LeanBucket, step: int) -> np.ndarray:
        """A step's rows (indices into its bucket's source's prepared rows).

        Main source: the first ``batch`` of the step's ``global_batch_size`` slot of the
        epoch order. Extra source: ``batch`` rows of its epoch permutation from position
        ``step * global_batch_size``, wrapping around.
        """
        assert self._perm is not None
        b = bucket.resolved_batch_size(self.global_batch_size)
        start = step * self.global_batch_size
        if bucket.source is None:
            return self._perm[start : start + b]
        perm = self._extra_perms[bucket.source]
        return perm[(start + np.arange(b)) % len(perm)]

    def step_rng(self, step: int) -> np.random.Generator:
        """The generator of a step's bucket and windows (resumable, order-free)."""
        return np.random.default_rng([self.seed, self.epoch, step, 1])

    def describe_mixture(self, probs: np.ndarray) -> str:
        """Step shares by patch-size group, e.g. ``fine 25% mid 12% coarse 63%``."""
        shares: dict[str, float] = {}
        for bucket, p in zip(self.buckets, probs):
            group = patch_size_group(bucket)
            shares[group] = shares.get(group, 0.0) + float(p)
        return " ".join(
            f"{g} {shares[g]:.0%}" for g in ("fine", "mid", "coarse") if g in shares
        )

    def progress(self, step: int) -> float:
        """The training progress the curriculum reads for epoch-step ``step``."""
        if self.curriculum_steps is not None:
            epoch = self._epoch if self._epoch is not None else 1
            global_step = (epoch - 1) * self.total_batches + step
            return min(global_step / self.curriculum_steps, 1.0)
        return float(self.progress_fn())

    def draw_bucket(
        self, step: int, rng: np.random.Generator
    ) -> tuple[int, float | None]:
        """The step's bucket index (and the curriculum progress it was drawn at)."""
        if self.schedule is None:
            return int(rng.choice(len(self.buckets), p=self.bucket_probs)), None
        progress = self.progress(step)
        probs = self.schedule.probs(progress)
        decile = int(min(max(progress, 0.0), 1.0) * 10)
        if decile > self._logged_decile:
            self._logged_decile = decile
            logger.info(
                f"lean loader: curriculum {self.schedule.name!r} at progress "
                f"{progress:.2f}: {self.describe_mixture(probs)}"
            )
        return int(rng.choice(len(self.buckets), p=probs)), progress

    def plan(
        self, bucket: LeanBucket, rows: np.ndarray, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        """Crop and timestep windows of a batch (``rows`` index the prepared rows).

        Same rules as ``CompactCropDataset`` (and ``OlmoEarthDataset``): crop rows and
        columns uniform in the stored crop; the timestep window starts uniformly among
        the valid starts (``get_valid_start_ts``) of the cropped timeline; a slot of a
        modality with a missing-timestep mask is valid only if it is in range and
        holds data; an absent modality is missing everywhere.
        """
        src = self.source_of(bucket)
        b = len(rows)
        t = bucket.timesteps
        span = src.crop_px - bucket.pixels + 1
        start_h = rng.integers(0, span, size=b)
        start_w = rng.integers(0, span, size=b)
        cl = src.current_length[rows]
        v = np.arange(MAX_SEQUENCE_LENGTH)[None, :]
        long_timeline = cl > t
        candidates = (v <= (cl - t)[:, None]) & np.where(
            src.any_mask[rows][:, None], src.union_from_first[rows], True
        )
        candidates = np.where(long_timeline[:, None], candidates, v == 0)
        keys = np.where(candidates, rng.random((b, MAX_SEQUENCE_LENGTH)), np.inf)
        start_t = keys.argmin(axis=1)
        steps = start_t[:, None] + np.arange(t)[None, :]  # [B, T] cropped positions
        first = src.first[rows]
        ts_index = np.minimum(first[:, None] + steps, src.last[rows][:, None])
        timestamps = np.take_along_axis(
            src.timestamps[rows], ts_index[..., None], axis=1
        ).astype(np.int32)
        slots = src.shifts[rows][:, :, None] + steps[:, None, :]  # [B, M_mt, T]
        in_range = slots < MAX_SEQUENCE_LENGTH
        slots = np.minimum(slots, MAX_SEQUENCE_LENGTH - 1)
        filled = np.take_along_axis(src.filled[rows], slots, axis=2)
        mt_present = src.present[rows][
            :, [src.training_modalities.index(m) for m in src.multitemporal]
        ]
        valid_mt = np.where(src.has_mask[rows][..., None], in_range & filled, True)
        valid_mt &= mt_present[..., None] & ~src.no_data[rows][:, None, None]
        present = src.present[rows][
            :, [src.training_modalities.index(m) for m in src.static]
        ]
        return {
            "start_h": start_h,
            "start_w": start_w,
            "start_t": start_t,
            "slots": slots.astype(np.int64),
            "valid_mt": valid_mt,
            "present": present,
            "timestamps": timestamps,
            "mt_present": mt_present,
        }

    def _alloc_raw(self, bucket: LeanBucket, batch: int) -> dict[str, torch.Tensor]:
        src = self.source_of(bucket)
        pin = torch.cuda.is_available()
        raw = {}
        for name in src.training_modalities:
            _, s, t_stored, c = src.row_shape(name)
            raw[name] = torch.empty(
                (batch, bucket.pixels, s, t_stored, c),
                dtype=_TORCH_DTYPES[src.storage_dtype[name]],
                pin_memory=pin,
            )
        return raw

    def _to_batch(
        self,
        bucket_index: int,
        raw: dict[str, torch.Tensor],
        plan: dict[str, np.ndarray],
        rows: np.ndarray,
        curriculum_progress: float | None = None,
    ) -> LeanBatch:
        pin = torch.cuda.is_available()

        def pinned(a: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
            out = torch.empty(a.shape, dtype=dtype, pin_memory=pin)
            out.copy_(torch.from_numpy(np.ascontiguousarray(a)))
            return out

        bucket = self.buckets[bucket_index]
        data = LeanRawBatch(
            bucket_index=bucket_index,
            bucket=bucket,
            raw=raw,
            col0=pinned(plan["start_w"].astype(np.int64), torch.int64),
            slots=pinned(plan["slots"], torch.int64),
            valid_mt=pinned(plan["valid_mt"], torch.bool),
            present=pinned(plan["present"], torch.bool),
            timestamps=pinned(plan["timestamps"], torch.int32),
            rows=rows,
            curriculum_progress=curriculum_progress,
        )
        return LeanBatch(bucket.patch_size, data, bucket.query_patch_size)

    def _make_batch(self, step: int) -> LeanBatch:
        assert self._perm is not None
        rng = self.step_rng(step)
        bucket_index, progress = self.draw_bucket(step, rng)
        bucket = self.buckets[bucket_index]
        # A bucket with its own (smaller) batch size takes the first rows of the step's
        # global_batch_size rows, so every step keeps its place in the epoch's order.
        rows = self.step_rows(bucket, step)
        b = len(rows)
        plan = self.plan(bucket, rows, rng)
        raw = self._alloc_raw(bucket, b)
        src = self.source_of(bucket)
        assert src.sample_indices is not None
        stored_rows = src.sample_indices[rows]
        mt_index = {m: i for i, m in enumerate(src.multitemporal)}
        st_index = {m: i for i, m in enumerate(src.static)}
        arrays = {name: raw[name].numpy() for name in raw}

        def fill(i: int) -> None:
            for name in src.training_modalities:
                if name in mt_index:
                    present = plan["mt_present"][i, mt_index[name]]
                else:
                    present = plan["present"][i, st_index[name]]
                if not present:
                    # Never used (missing on the GPU); zeroed so batches are
                    # deterministic.
                    arrays[name][i].fill(0)
                    continue
                src.read_lines(
                    name, int(stored_rows[i]), int(plan["start_h"][i]), arrays[name][i]
                )

        list(self._executor().map(fill, range(b)))
        return self._to_batch(bucket_index, raw, plan, stored_rows, progress)

    def _synthetic_batch(self, bucket_index: int) -> LeanBatch:
        """Random raw values, every modality and timestep present."""
        bucket = self.buckets[bucket_index]
        src = self.source_of(bucket)
        b = bucket.resolved_batch_size(self.global_batch_size)
        rng = np.random.default_rng([self.seed, 7, bucket_index])
        raw = self._alloc_raw(bucket, b)
        for name, tensor in raw.items():
            arr = tensor.numpy()
            if tensor.dtype == torch.float16:
                arr[...] = rng.normal(-12, 5, size=arr.shape).astype(np.float16)
            elif tensor.dtype in (torch.uint8, torch.int8):
                arr[...] = rng.integers(0, 2, size=arr.shape)
            else:
                arr[...] = rng.integers(0, 3000, size=arr.shape)
        t = bucket.timesteps
        span = src.crop_px - bucket.pixels + 1
        plan = {
            "start_h": np.zeros(b, dtype=np.int64),
            "start_w": rng.integers(0, span, size=b),
            "slots": np.broadcast_to(
                np.arange(t)[None, None, :], (b, len(src.multitemporal), t)
            ).astype(np.int64),
            "valid_mt": np.ones((b, len(src.multitemporal), t), dtype=bool),
            "present": np.ones((b, len(src.static)), dtype=bool),
            "timestamps": np.stack(
                [
                    np.ones(t, dtype=np.int32),
                    np.arange(t, dtype=np.int32) % 12,
                    np.full(t, 2021, dtype=np.int32),
                ],
                axis=-1,
            )[None].repeat(b, axis=0),
        }
        return self._to_batch(bucket_index, raw, plan, np.zeros(b, dtype=np.int64))


@dataclass
class LeanDataLoaderConfig(OlmoEarthDataLoaderConfig):
    """Config of :class:`LeanDataLoader` (a drop-in for the v1.3 data loader config).

    The inherited shape-sampler fields (``sampled_hw_p_list``, ``token_budget``, ...)
    are ignored except ``min_patch_size``/``max_patch_size`` (checked against the
    model) and ``token_budget`` (read by the speed monitor). ``masking_config`` supplies
    the decode-only modalities the train module checks; the masking itself runs on the
    GPU with the train module's masking config.

    Args:
        buckets: The step shapes. None uses ``bucket_preset``.
        bucket_preset: A name in ``BUCKET_PRESETS`` when ``buckets`` is None.
        num_io_threads: Threads reading crops.
        prefetch_batches: Batches built ahead of the trainer.
        bucket_max_location_queries: Training speed-up that changes what is trained:
            buckets with more location queries per sample than this get coarser
            location-query patch sizes (``buckets.cap_location_queries``). None keeps
            the buckets as they are.
        curriculum: Name of a bucket curriculum (``lean.curriculum.CURRICULA``, e.g.
            ``coarse_to_fine``, ``fine_late``): progress-dependent bucket probabilities.
            None (default) or ``"none"``: fixed probabilities = the bucket weights.
        curriculum_steps: Drive the curriculum by ``global step / curriculum_steps``
            instead of the wall-clock time-budget progress (seed-only bucket sequence).
        extra_sources: Further compact crop sets by name, for buckets whose ``source``
            names them (e.g. ``{"wide": <64 px set>}`` for the ``v13_like_wide`` preset).
            Same modalities as the main set. None: the main set only.
    """

    buckets: list[LeanBucket] | None = None
    bucket_preset: str = "v13_like"
    num_io_threads: int = 16
    prefetch_batches: int = 8
    bucket_max_location_queries: int | None = None
    curriculum: str | None = None
    curriculum_steps: int | None = None
    extra_sources: dict[str, CompactSourceConfig] | None = None

    def resolved_buckets(self) -> list[LeanBucket]:
        """The bucket list in use, with ``bucket_max_location_queries`` applied."""
        buckets = (
            list(self.buckets)
            if self.buckets is not None
            else list(BUCKET_PRESETS[self.bucket_preset])
        )
        return cap_location_queries(buckets, self.bucket_max_location_queries)

    def build(  # type: ignore[override]
        self,
        dataset: CompactSource,
        dp_process_group: dist.ProcessGroup | None = None,
    ) -> LeanDataLoader:
        """Build the loader over a prepared :class:`CompactSource`."""
        self.validate()
        dataset.prepare()
        assert self.masking_config is not None
        extra_sources = {}
        for name, config in (self.extra_sources or {}).items():
            extra_sources[name] = config.build()
            extra_sources[name].prepare()
        return LeanDataLoader(
            source=dataset,
            work_dir=self.work_dir_upath,
            global_batch_size=self.global_batch_size,
            buckets=self.resolved_buckets(),
            seed=self.seed,
            masking_strategy=self.masking_config.build(),
            min_patch_size=self.min_patch_size,
            max_patch_size=self.max_patch_size,
            token_budget=self.token_budget,
            num_io_threads=self.num_io_threads,
            prefetch_batches=self.prefetch_batches,
            dp_world_size=get_world_size(dp_process_group),
            dp_rank=get_rank(dp_process_group),
            curriculum=get_curriculum(self.curriculum),
            curriculum_steps=self.curriculum_steps,
            extra_sources=extra_sources,
        )
