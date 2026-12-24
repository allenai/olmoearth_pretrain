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

The epoch's row order is a seeded uniform permutation of the main set's rows, or, with
opt-in per-row sampling weights (``LeanDataLoaderConfig.row_weights``,
:mod:`olmoearth_pretrain.data.row_weights`), an order that draws cropland rows more
often, from the set's precomputed per-row map statistics.

The RAM copy can load in the background (``CompactSourceConfig.background_load``) while
the model is built, compiled and captured, with ``O_DIRECT`` reads; a row a batch needs
before the load reaches it is loaded on first use. Batches are the same either way.

Gradient accumulation (``grad_accum_steps = k``, default 1): ``global_batch_size`` stays
the samples per optimizer step; a step's batch holds ``k`` microbatches of one bucket,
``k`` times the bucket's microbatch rows (its batch size under ``global_batch_size /
k``), drawn, planned and read exactly as one batch of that many rows. The train module
replays the bucket's step once per microbatch (row slices,
:meth:`LeanRawBatch.microbatches`). So the same seed, ``global_batch_size`` and step
give the same rows and windows for every ``k`` (for buckets without their own batch
size).
"""

from __future__ import annotations

import collections
import errno
import hashlib
import json
import logging
import mmap
import os
import queue
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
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
from olmoearth_pretrain.data.row_weights import (
    DEFAULT_CROP_THRESHOLD,
    RowSampler,
    default_row_stats_path,
    load_crop_frac,
    parse_row_weights,
)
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
from olmoearth_pretrain.train.time_budget import (
    seconds_since_job_start,
    time_budget_progress,
)

logger = logging.getLogger(__name__)


def _since_job_start() -> str:
    """`` (N s after job start)`` when the job start is known, else empty."""
    seconds = seconds_since_job_start()
    return "" if seconds is None else f" ({seconds:.0f} s after job start)"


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


def _read_exact(fd: int, view: memoryview, position: int, what: str) -> int:
    """``preadv`` all of ``view`` from byte ``position`` (continuing short reads)."""
    done = 0
    while done < view.nbytes:
        got = os.preadv(fd, [view[done:]], position + done)
        if got <= 0:
            raise OSError(f"short read of {what} at byte {position + done}")
        done += got
    return done


def _bytes_of(arr: np.ndarray) -> np.ndarray:
    """A writable flat uint8 view of a C-contiguous array."""
    return arr.reshape(-1).view(np.uint8)


def _read_npy_prefix(path: str, num_rows: int) -> np.ndarray:
    """``np.load(path, mmap_mode="r")[:num_rows]`` as an in-memory array, in one read.

    The same values; a memory map instead reads the file in page-fault-sized pieces,
    each a round trip to a (busy) network file system.
    """
    try:
        offset, shape, dtype = _npy_layout(path)
    except ValueError:
        return np.array(np.load(path, mmap_mode="r")[:num_rows])
    out = np.empty((min(num_rows, shape[0]), *shape[1:]), dtype=dtype)
    if out.nbytes:
        fd = os.open(path, os.O_RDONLY)
        try:
            _read_exact(fd, memoryview(_bytes_of(out)), offset, path)
        finally:
            os.close(fd)
    return out


def _ram_array(shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """An uninitialized array in private anonymous memory, without huge pages.

    numpy advises transparent huge pages for large arrays; on a busy host the first
    write to each 2 MiB page can then stall in memory compaction. Loading compact-set
    rows from Weka into such arrays ran at 0.2-0.5 GiB/s on a loaded node, into plain
    4 KiB pages at 2.3-4.2 GiB/s (same reads, same bytes).
    """
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if nbytes == 0:
        return np.empty(shape, dtype=dtype)
    buf = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if hasattr(mmap, "MADV_NOHUGEPAGE"):
        buf.madvise(mmap.MADV_NOHUGEPAGE)
    return np.frombuffer(buf, dtype=dtype).reshape(shape)


# O_DIRECT needs file offsets, lengths and buffer addresses aligned to the logical
# block size; 4 KiB covers every common one.
_DIRECT_ALIGN = 4096
# Load state of each (modality, row) of a RAM load.
_ABSENT, _LOADING, _READY = 0, 1, 2


class _RamLoad:
    """Reads rows ``[0, num_rows)`` of a :class:`CompactSource`'s modalities into its RAM.

    ``threads`` workers read chunks of consecutive rows (``chunk_bytes`` each; None: 256
    rows, the original loader's chunks), all modalities at the same pace. With
    ``direct_io`` the reads use ``O_DIRECT`` into page-aligned scratch buffers and are
    copied from there: the bytes are the file's either way, but the file system's page
    cache (which counts against a container's memory limit and would hold a second copy
    of every byte) is bypassed. Where ``O_DIRECT`` cannot be used, reads fall back to
    ``preadv``.

    Every (modality, row) is absent, loading (claimed by one thread) or ready; a state
    turns ready only after all of the row's bytes are written, and states change under
    a lock. :meth:`fetch_row` lets a reader load an absent row itself (the whole row, so
    no byte is read twice), so training never waits on the bulk load. Runs in the
    caller's thread (:meth:`run`), or in a background thread started by the source.
    """

    def __init__(
        self,
        source: CompactSource,
        num_rows: int,
        threads: int,
        chunk_bytes: int | None,
        direct_io: bool,
        log_every_s: float = 60.0,
    ) -> None:
        """Plan the chunk reads and open the files."""
        self.source = source
        self.num_rows = num_rows
        self.threads = max(1, threads)
        self.names = list(source.training_modalities)
        self.row_bytes = {name: source.row_bytes(name) for name in self.names}
        self.state = {name: np.zeros(num_rows, dtype=np.int8) for name in self.names}
        self.total_bytes = sum(self.row_bytes[n] * num_rows for n in self.names)
        self.bytes_ready = 0
        self.rows_fetched = 0  # (modality, row)s loaded by readers on first use
        self.rows_bypassed = 0  # reads served from the file while a row was loading
        self.errors: list[str] = []
        self.seconds: float | None = None
        self.log_every_s = log_every_s
        self._stop = False
        self._lock = threading.Lock()
        self._local = threading.local()
        self._started = time.monotonic()
        tasks = []
        for order, name in enumerate(self.names):
            step = (
                256
                if chunk_bytes is None
                else max(1, chunk_bytes // self.row_bytes[name])
            )
            for a in range(0, num_rows, step):
                key = (a / max(num_rows, 1), order)
                tasks.append((key, (name, a, min(num_rows, a + step))))
        # Every modality fills at the same pace (in fractions of the rows).
        tasks.sort(key=lambda t: t[0])
        self._tasks: collections.deque = collections.deque(t for _, t in tasks)
        self._fds: dict[str, int] = {}
        self._direct_fds: dict[str, int] = {}
        for name in self.names:
            path = source.path_of(name)
            self._fds[name] = os.open(path, os.O_RDONLY)
            if direct_io:
                try:
                    self._direct_fds[name] = os.open(path, os.O_RDONLY | os.O_DIRECT)
                except OSError as exc:
                    logger.warning(f"CompactSource: no O_DIRECT for {path} ({exc})")
        self._open_fds = [*self._fds.values(), *self._direct_fds.values()]
        self.direct_io = bool(self._direct_fds)

    # ------------------------------------------------------------ reading

    def _scratch(self, nbytes: int) -> mmap.mmap:
        """This thread's page-aligned buffer of at least ``nbytes``."""
        buf = getattr(self._local, "buf", None)
        if buf is None or len(buf) < nbytes:
            if buf is not None:
                buf.close()
            buf = mmap.mmap(
                -1,
                max(nbytes, _DIRECT_ALIGN),
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            )
            self._local.buf = buf
        return buf

    def _read_into_ram(self, name: str, a: int, b: int) -> None:
        """Read stored rows ``[a, b)`` of a modality into the RAM array."""
        offset = self.source._layout[name][0]
        dest = _bytes_of(self.source._ram[name][a:b])
        position = offset + a * self.row_bytes[name]
        fd = self._direct_fds.get(name)
        if fd is not None:
            try:
                self._read_direct(fd, dest, position, name)
                return
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
                # E.g. an unaligned short read: buffered reads for this modality.
                if self._direct_fds.pop(name, None) is not None:
                    logger.warning(
                        f"CompactSource: O_DIRECT read of {name} failed ({exc}); "
                        "buffered reads from now on"
                    )
        _read_exact(self._fds[name], memoryview(dest), position, name)

    def _read_direct(self, fd: int, dest: np.ndarray, position: int, name: str) -> None:
        """``O_DIRECT`` read of the aligned span around the bytes, then a copy."""
        n = dest.nbytes
        lo = position - position % _DIRECT_ALIGN
        hi = -(-(position + n) // _DIRECT_ALIGN) * _DIRECT_ALIGN
        view = memoryview(self._scratch(hi - lo))[: hi - lo]
        need = position + n - lo
        done = 0
        while done < need:
            # At the end of the file the read is short; the bytes needed are there.
            got = os.preadv(fd, [view[done:]], lo + done)
            if got <= 0:
                raise OSError(f"short read of {name} at byte {lo + done}")
            done += got
        dest[:] = np.frombuffer(view, dtype=np.uint8, count=n, offset=position - lo)

    def _load_chunk(self, name: str, a: int, b: int) -> None:
        """Claim the absent rows of ``[a, b)``, read them in runs, mark them ready."""
        state = self.state[name][a:b]
        with self._lock:
            claimed = state == _ABSENT
            state[claimed] = _LOADING
        index = np.flatnonzero(claimed)
        if not len(index):
            return
        try:
            for run in np.split(index, np.flatnonzero(np.diff(index) != 1) + 1):
                self._read_into_ram(name, a + int(run[0]), a + int(run[-1]) + 1)
        except BaseException:
            with self._lock:
                state[claimed] = _ABSENT
            raise
        with self._lock:
            state[claimed] = _READY
            self.bytes_ready += len(index) * self.row_bytes[name]

    def fetch_row(self, name: str, row: int) -> bool:
        """Make ``row`` of ``name`` ready; False if another thread is loading it."""
        state = self.state[name]
        if state[row] == _READY:
            return True
        with self._lock:
            if state[row] == _READY:
                return True
            if state[row] == _LOADING:
                self.rows_bypassed += 1
                return False
            state[row] = _LOADING
        try:
            self._read_into_ram(name, row, row + 1)
        except BaseException:
            with self._lock:
                state[row] = _ABSENT
            raise
        with self._lock:
            state[row] = _READY
            self.bytes_ready += self.row_bytes[name]
            self.rows_fetched += 1
        return True

    def try_fetch(self, name: str, row: int) -> bool:
        """:meth:`fetch_row` for readers: False also when the read fails."""
        try:
            return self.fetch_row(name, row)
        except OSError as exc:
            logger.warning(f"CompactSource: loading {name} row {row} failed: {exc}")
            return False

    # ------------------------------------------------------------ running

    def stop(self) -> None:
        """Drop the queued reads (reads in flight finish)."""
        with self._lock:
            self._stop = True
            self._tasks.clear()

    def _work(self) -> None:
        while True:
            with self._lock:
                if self._stop or not self._tasks:
                    return
                task = self._tasks.popleft()
            try:
                self._load_chunk(*task)
            except Exception as exc:  # noqa: BLE001 - reported; the rows stay readable
                with self._lock:
                    self.errors.append(f"{task}: {exc!r}")

    @property
    def fraction(self) -> float:
        """Share of the bytes in RAM."""
        return self.bytes_ready / max(self.total_bytes, 1)

    @property
    def complete(self) -> bool:
        """Every row of every modality is in RAM."""
        return all(bool((s == _READY).all()) for s in self.state.values())

    def describe(self) -> str:
        """Bytes, time, rate and how the rows got there."""
        seconds = self.seconds or (time.monotonic() - self._started)
        gib = self.bytes_ready / 2**30
        text = (
            f"{gib:.1f} of {self.total_bytes / 2**30:.1f} GiB of {self.num_rows} rows "
            f"in {seconds:.0f}s ({gib / max(seconds, 1e-6):.2f} GiB/s, "
            f"{self.threads} threads, {'O_DIRECT' if self.direct_io else 'buffered'})"
        )
        if self.rows_fetched or self.rows_bypassed:
            text += (
                f"; {self.rows_fetched} rows loaded on first use, "
                f"{self.rows_bypassed} reads from the file while a row was loading"
            )
        return text

    def run(self) -> None:
        """Run the workers until every chunk is read (or :meth:`stop`); log progress."""
        self._started = time.monotonic()
        next_log = self._started + self.log_every_s
        workers = [
            threading.Thread(target=self._work, name=f"lean-ram-{i}", daemon=True)
            for i in range(self.threads)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            while worker.is_alive():
                worker.join(timeout=max(0.05, next_log - time.monotonic()))
                if time.monotonic() >= next_log:
                    next_log += self.log_every_s
                    logger.info(
                        f"CompactSource: RAM load {self.fraction:.0%}: {self.describe()}"
                    )
        self.seconds = time.monotonic() - self._started
        if self.complete:
            # Nothing reads through this load any more (every row is ready).
            self.close()

    def close(self) -> None:
        """Stop and close the files (only once nothing reads through this load)."""
        self.stop()
        fds, self._open_fds = self._open_fds, []
        for fd in fds:
            os.close(fd)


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
        background_load: With ``in_memory``: return from ``prepare`` at once and load
            the rows in background threads, so model building, compiling and graph
            capture overlap the load. Until a row is in RAM, a read of it loads the
            whole row into RAM first (or, while another thread is loading that row,
            reads the crop from the file). Every read returns the file's bytes, so the
            batches are identical to those of a load that finishes first. False: load
            before returning.
        direct_io: Load the rows with ``O_DIRECT`` (falls back to ordinary reads where
            unsupported): the same bytes, without a second copy in the page cache,
            which counts against a container's memory limit.
        load_threads: Concurrent reads of the RAM load.
        load_chunk_mib: MiB per read of the RAM load's sequential phase. None: 256 rows
            per read.
    """

    compact_dir: str
    training_modalities: list[str]
    num_samples: int | None = None
    in_memory: bool = False
    background_load: bool = False
    direct_io: bool = False
    load_threads: int = 32
    load_chunk_mib: float | None = None

    def build(self) -> CompactSource:
        """Open the set."""
        return CompactSource(
            self.compact_dir,
            self.training_modalities,
            num_samples=self.num_samples,
            in_memory=self.in_memory,
            background_load=self.background_load,
            direct_io=self.direct_io,
            load_threads=self.load_threads,
            load_chunk_mib=self.load_chunk_mib,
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
        background_load: bool = False,
        direct_io: bool = False,
        load_threads: int = 32,
        load_chunk_mib: float | None = None,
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
        self.background_load = background_load
        self.direct_io = direct_io
        self.load_threads = load_threads
        self.load_chunk_mib = load_chunk_mib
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
        paths = [self.path_of(name) for name in self.training_modalities]
        # In parallel: the first open of each (huge) file on a node can take ~0.5 s
        # on Weka; one after the other they took ~5 s of every job's startup.
        with ThreadPoolExecutor(max_workers=max(1, len(paths))) as pool:
            layouts = list(pool.map(_npy_layout, paths))
        for name, path, (offset, shape, dtype) in zip(
            self.training_modalities, paths, layouts
        ):
            if shape[0] != self.num_rows or shape[1] != self.crop_px:
                raise ValueError(f"{path}: shape {shape} does not match meta.json")
            self._layout[name] = (offset, shape, dtype)
        self.sample_indices: np.ndarray | None = None
        self._fds: dict[str, int] = {}
        self._fd_lock = threading.Lock()
        self._ram: dict[str, np.ndarray] = {}
        # The RAM load while rows are still missing (None once every row is in RAM).
        self._load: _RamLoad | None = None
        self._load_thread: threading.Thread | None = None

    # ---------------------------------------------------------------- shapes

    def path_of(self, name: str) -> str:
        """The ``.npy`` file of a modality."""
        return os.path.join(self.compact_dir, f"{name}.npy")

    def row_shape(self, name: str) -> tuple[int, int, int, int]:
        """Stored ``(crop_px, crop_px, T_stored, C)`` of a modality."""
        shape = self._layout[name][1]
        return (shape[1], shape[2], shape[3], shape[4])

    def line_bytes(self, name: str) -> int:
        """Bytes of one stored crop row (``crop_px * T * C`` values)."""
        _, shape, dtype = self._layout[name]
        return shape[2] * shape[3] * shape[4] * dtype.itemsize

    def row_bytes(self, name: str) -> int:
        """Bytes of one stored sample (``crop_px`` crop rows)."""
        return self._layout[name][1][1] * self.line_bytes(name)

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
        start = time.monotonic()
        idx_dir = os.path.join(self.compact_dir, "index")
        num_rows = self.num_rows if self.num_samples is None else self.num_samples
        if num_rows > self.num_rows:
            raise ValueError(f"num_samples {num_rows} > {self.num_rows} rows")
        with ThreadPoolExecutor(max_workers=len(self.INDEX_ARRAYS)) as pool:
            arrays = pool.map(
                lambda name: _read_npy_prefix(
                    os.path.join(idx_dir, f"{name}.npy"), num_rows
                ),
                self.INDEX_ARRAYS,
            )
            index = dict(zip(self.INDEX_ARRAYS, arrays))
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
            f"{int(self.no_data.sum())} with no multitemporal data; index read in "
            f"{time.monotonic() - start:.1f}s"
        )
        if self.in_memory:
            self._load_to_ram(num_rows)

    def _load_to_ram(self, num_rows: int) -> None:
        """Read rows ``[0, num_rows)`` of every modality into RAM, in parallel reads.

        One sequential stream from Weka reads ~0.1-0.2 GB/s; many concurrent
        ``preadv`` calls of a few MB each read several GB/s. With ``background_load``
        this returns at once and :class:`_RamLoad` runs in a daemon thread.
        """
        for name in self.training_modalities:
            _, shape, dtype = self._layout[name]
            self._ram[name] = _ram_array((num_rows, *shape[1:]), dtype)
        load = _RamLoad(
            self,
            num_rows,
            threads=self.load_threads,
            chunk_bytes=(
                None
                if self.load_chunk_mib is None
                else max(1, int(self.load_chunk_mib * 2**20))
            ),
            direct_io=self.direct_io,
        )
        if not self.background_load:
            load.run()
            load.close()
            if load.errors:
                raise OSError(f"CompactSource: RAM load failed: {load.errors[0]}")
            logger.info(f"CompactSource: loaded {load.describe()} into RAM")
            return
        self._load = load

        def run() -> None:
            load.run()
            if load.complete:
                self._load = None
                logger.info(
                    f"CompactSource: background RAM load done: {load.describe()}"
                    + _since_job_start()
                )
            else:
                logger.warning(
                    f"CompactSource: background RAM load stopped with rows missing "
                    f"(they are read from the files on first use): {load.describe()}; "
                    f"{len(load.errors)} errors, first: {load.errors[:1]}"
                )

        self._load_thread = threading.Thread(
            target=run, name="lean-ram-load", daemon=True
        )
        self._load_thread.start()
        logger.info(
            f"CompactSource: loading {load.total_bytes / 2**30:.1f} GiB of {num_rows} "
            f"rows into RAM in the background ({load.threads} threads, "
            f"{'O_DIRECT' if load.direct_io else 'buffered'})"
        )

    # ---------------------------------------------------------------- RAM load

    @property
    def loading(self) -> bool:
        """A background RAM load is still filling rows."""
        return self._load is not None

    def ram_fraction(self) -> float:
        """Share of the RAM load's bytes in RAM (1 when done; 0 without RAM)."""
        if not self._ram:
            return 0.0
        load = self._load
        return 1.0 if load is None else load.fraction

    def wait_loaded(self, timeout: float | None = None) -> bool:
        """Wait for a background RAM load; True if every row is in RAM."""
        if self._load_thread is not None:
            self._load_thread.join(timeout)
        return bool(self._ram) and self._load is None

    def close(self) -> None:
        """Stop a background RAM load and close the files (reads must have ended)."""
        load = self._load
        if load is not None:
            load.stop()
        if self._load_thread is not None:
            self._load_thread.join()
        if load is not None:
            load.close()
        with self._fd_lock:
            for fd in self._fds.values():
                os.close(fd)
            self._fds.clear()

    # ---------------------------------------------------------------- reads

    def read_lines(self, name: str, row: int, start_h: int, out: np.ndarray) -> None:
        """Write rows ``start_h : start_h + len(out)`` of stored row ``row`` into ``out``."""
        if self._ram:
            load = self._load
            # While loading: a row not in RAM yet is loaded whole first, unless another
            # thread is loading it, then this read goes to the file (the same bytes).
            if load is None or load.try_fetch(name, row):
                out[...] = self._ram[name][row, start_h : start_h + out.shape[0]].view(
                    out.dtype
                )
                return
        fd = self._fds.get(name)
        if fd is None:
            with self._fd_lock:
                fd = self._fds.get(name)
                if fd is None:
                    fd = os.open(self.path_of(name), os.O_RDONLY)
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
    # With row weights (statistics loaded): mean cropland pixel fraction of the rows,
    # and the share of rows at or above the cropland threshold (None: not known).
    crop_frac: float | None = None
    crop_rows: float | None = None
    # Gradient accumulation: equal consecutive row blocks, one per microbatch.
    num_microbatches: int = 1

    @property
    def batch_size(self) -> int:
        """Samples in the batch (all its microbatches)."""
        return int(self.col0.shape[0])

    def microbatches(self) -> list[dict[str, torch.Tensor]]:
        """Each microbatch's tensors, keyed as :meth:`tensors` (row slices, no copy)."""
        k = self.num_microbatches
        if self.batch_size % k:
            raise ValueError(
                f"{self.batch_size} rows do not split into {k} microbatches"
            )
        rows = self.batch_size // k
        tensors = self.tensors()
        return [
            {key: t[i * rows : (i + 1) * rows] for key, t in tensors.items()}
            for i in range(k)
        ]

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

    ``row_weights`` (default None: the uniform permutation of the main set's rows, the
    loader's original order) names a per-row sampling scheme of
    :mod:`olmoearth_pretrain.data.row_weights` (``uniform``, ``crop<k>``,
    ``cropmix[<pct>]``) over the main set's rows, from the set's per-row cropland
    fractions (``row_stats_path``, default ``<compact_dir>/stats/row_stats.npz``; a row
    is cropland at ``crop_frac >= crop_threshold``). The scheme sets each epoch's row
    order (a function of seed and epoch, so resumable); each step then records its
    rows' cropland fraction. Buckets that read an extra source are not reweighted.

    ``grad_accum_steps`` (default 1): microbatches per step (see the module docstring);
    ``global_batch_size`` must be a multiple of it.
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
        row_weights: str | None = None,
        row_stats_path: str | None = None,
        crop_threshold: float = DEFAULT_CROP_THRESHOLD,
        grad_accum_steps: int = 1,
        fast_mock_batches: bool = False,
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
        if grad_accum_steps < 1 or global_batch_size % grad_accum_steps:
            raise ValueError(
                f"grad_accum_steps ({grad_accum_steps}) must be >= 1 and divide "
                f"global_batch_size ({global_batch_size})"
            )
        self.grad_accum_steps = grad_accum_steps
        # Samples per microbatch (one replay of a bucket's step); buckets' own batch
        # sizes apply to it.
        self.microbatch_size = global_batch_size // grad_accum_steps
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
            rows = self.step_batch_size(bucket)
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
        self.fast_mock_batches = fast_mock_batches
        self._pool: ThreadPoolExecutor | None = None
        self._perm: np.ndarray | None = None
        self._extra_perms: dict[str, np.ndarray] = {}
        self.row_sampler: RowSampler | None = None
        scheme = parse_row_weights(row_weights)
        if scheme is not None:
            source.prepare()  # no-op when prepared
            assert source.sample_indices is not None
            stats_path = row_stats_path or default_row_stats_path(source.compact_dir)
            crop_frac = load_crop_frac(
                stats_path, source.num_rows, source.meta.get("build_id")
            )
            self.row_sampler = RowSampler(
                scheme,
                crop_frac[source.sample_indices],
                threshold=crop_threshold,
                batch_size=global_batch_size,
            )
            logger.info(
                f"lean loader: {self.row_sampler.describe()} (statistics: {stats_path})"
            )
        self._mock_cache: dict[int, LeanBatch] = {}
        self._mock_futures: dict[int, Future[LeanBatch]] = {}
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
        if self.row_sampler is not None:
            return self.row_sampler.epoch_rows // self.global_batch_size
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
            **(
                {
                    "row_weights": self.row_sampler.scheme.name,
                    "crop_threshold": self.row_sampler.threshold,
                }
                if self.row_sampler is not None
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
        sampler = self.row_sampler
        if state_dict.get("row_weights") != (sampler and sampler.scheme.name) or (
            sampler is not None
            and state_dict.get("crop_threshold") != sampler.threshold
        ):
            logger.warning(
                "Restoring lean loader state with different row weights: saved "
                f"{state_dict.get('row_weights')!r} (threshold "
                f"{state_dict.get('crop_threshold')}), now "
                f"{sampler and sampler.scheme.name!r}"
            )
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
        if self.row_sampler is not None:
            self._perm = self.row_sampler.epoch_order(self.seed, epoch)
        else:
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
        """A synthetic batch of one bucket: every modality and timestep present.

        One microbatch (the shape of the bucket's CUDA graph inputs).
        """
        if bucket_index not in self._mock_cache:
            future = self._mock_futures.pop(bucket_index, None)
            self._mock_cache[bucket_index] = (
                future.result()
                if future is not None
                else self._synthetic_batch(bucket_index)
            )
        return self._mock_cache[bucket_index]

    def prefetch_mock_batches(
        self, bucket_indices: list[int], threads: int = 4
    ) -> None:
        """Start building these buckets' mock batches in background threads.

        :meth:`get_mock_batch` then returns them (waiting if needed). Each bucket's
        values come from its own seeded generator, so they are the ones
        :meth:`get_mock_batch` builds by itself; numpy fills arrays without the GIL, so
        this overlaps whatever the caller does meanwhile (e.g. compiling).
        """
        todo = [
            i
            for i in bucket_indices
            if i not in self._mock_cache and i not in self._mock_futures
        ]
        if not todo:
            return
        pool = ThreadPoolExecutor(
            max_workers=min(threads, len(todo)), thread_name_prefix="lean-mock"
        )
        for i in todo:
            self._mock_futures[i] = pool.submit(self._synthetic_batch, i)
        pool.shutdown(wait=False)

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

    def microbatch_rows(self, bucket: LeanBucket) -> int:
        """Samples per microbatch of a bucket: its CUDA graph's static batch."""
        return bucket.resolved_batch_size(self.microbatch_size)

    def step_batch_size(self, bucket: LeanBucket) -> int:
        """Samples per step of a bucket: ``grad_accum_steps`` microbatches."""
        return self.grad_accum_steps * self.microbatch_rows(bucket)

    def step_rows(self, bucket: LeanBucket, step: int) -> np.ndarray:
        """A step's rows (indices into its bucket's source's prepared rows).

        Main source: the first ``batch`` (:meth:`step_batch_size`) of the step's
        ``global_batch_size`` slot of the epoch order. Extra source: ``batch`` rows of
        its epoch permutation from position ``step * global_batch_size``, wrapping
        around.
        """
        assert self._perm is not None
        b = self.step_batch_size(bucket)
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
        num_microbatches: int = 1,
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
            num_microbatches=num_microbatches,
        )
        return LeanBatch(bucket.patch_size, data, bucket.query_patch_size)

    def _make_batch(self, step: int) -> LeanBatch:
        assert self._perm is not None
        rng = self.step_rng(step)
        bucket_index, progress = self.draw_bucket(step, rng)
        bucket = self.buckets[bucket_index]
        # A bucket with its own (smaller) batch size takes the first rows of the step's
        # global_batch_size rows, so every step keeps its place in the epoch's order.
        # With gradient accumulation the batch holds every microbatch's rows.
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
        batch = self._to_batch(
            bucket_index, raw, plan, stored_rows, progress, self.grad_accum_steps
        )
        if self.row_sampler is not None and bucket.source is None:
            batch.data.crop_frac, batch.data.crop_rows = self.row_sampler.batch_stats(
                rows
            )
        return batch

    def _synthetic_batch(self, bucket_index: int) -> LeanBatch:
        """Random raw values, every modality and timestep present; one microbatch."""
        bucket = self.buckets[bucket_index]
        src = self.source_of(bucket)
        b = self.microbatch_rows(bucket)
        rng = np.random.default_rng([self.seed, 7, bucket_index])
        raw = self._alloc_raw(bucket, b)
        for name, tensor in raw.items():
            arr = tensor.numpy()
            # fast_mock_batches: a small block of the same draws, tiled (the values
            # only feed the warm-up and capture steps, which train nothing).
            size = min(arr.size, 1 << 16) if self.fast_mock_batches else arr.shape
            if tensor.dtype == torch.float16:
                values = rng.normal(-12, 5, size=size).astype(np.float16)
            elif tensor.dtype in (torch.uint8, torch.int8):
                values = rng.integers(0, 2, size=size)
            else:
                values = rng.integers(0, 3000, size=size)
            if self.fast_mock_batches:
                arr.reshape(-1)[...] = np.resize(values, arr.size)
            else:
                arr[...] = values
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
        row_weights: Per-row sampling scheme over the main set's rows
            (``olmoearth_pretrain.data.row_weights``): ``uniform`` (original order, logs
            the cropland fraction), ``crop<k>`` (cropland rows k times as often, e.g.
            ``crop2``), ``cropmix`` / ``cropmix<pct>`` (half / pct% of each step from
            cropland rows). None (default) or ``"none"``: the original uniform order,
            no statistics read.
        row_stats_path: The set's per-row statistics
            (``scripts/fast_recipe/compact_row_stats.py``). None:
            ``<compact_dir>/stats/row_stats.npz``.
        crop_threshold: A row with ``crop_frac >= crop_threshold`` is a cropland row.
        grad_accum_steps: Gradient accumulation: microbatches per optimizer step
            (recipes: ``FR_LEAN_ACCUM``). ``global_batch_size`` stays the samples per
            step and must be a multiple; each microbatch is ``global_batch_size /
            grad_accum_steps`` samples (a bucket's own batch size applies to the
            microbatch), one replay of the bucket's CUDA graph. 1 (default): one
            microbatch per step, the loader as before the option existed.
        fast_mock_batches: Build the synthetic batches the train module warms up and
            captures each bucket with from a small block of random values, tiled,
            instead of drawing every value: they train nothing (the warm-up steps take
            no optimizer step and their random draws do not depend on the values), and
            drawing all of them took minutes of the start-up with many buckets.
    """

    buckets: list[LeanBucket] | None = None
    bucket_preset: str = "v13_like"
    num_io_threads: int = 16
    prefetch_batches: int = 8
    bucket_max_location_queries: int | None = None
    curriculum: str | None = None
    curriculum_steps: int | None = None
    extra_sources: dict[str, CompactSourceConfig] | None = None
    row_weights: str | None = None
    row_stats_path: str | None = None
    crop_threshold: float = DEFAULT_CROP_THRESHOLD
    grad_accum_steps: int = 1
    fast_mock_batches: bool = False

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
            row_weights=self.row_weights,
            row_stats_path=self.row_stats_path,
            crop_threshold=self.crop_threshold,
            grad_accum_steps=self.grad_accum_steps,
            fast_mock_batches=self.fast_mock_batches,
        )
