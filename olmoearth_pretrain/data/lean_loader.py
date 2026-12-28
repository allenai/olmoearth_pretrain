"""Data loader for the lean training path: raw compact crops, fixed shape buckets.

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
:mod:`olmoearth_pretrain.data.row_weights`), an order that draws cropland rows (or rows
with rare fine crop classes) more often, from the set's precomputed per-row map
statistics.

The RAM copy can load in the background (``CompactSourceConfig.background_load``) while
the model is built, compiled and captured, with ``O_DIRECT`` reads; a row a batch needs
before the load reaches it is loaded on first use. Batches are the same either way.

A set read by ``pread`` can instead be copied to a local disk in the background
(``CompactSourceConfig.local_cache_dir``, :class:`_LocalCopy`): a read goes to the copy
once every chunk it touches is copied, and to the set's files until then. Batches are
the same either way.

Opt-in side layers (``CompactSourceConfig.side_layers``, default none): extra per-row
arrays built for a set in their own directories (e.g. the OSM land-use bit flags of
``scripts/fast_recipe/build_osm_landuse.py``), row-aligned with the set and stored like
its static maps (``(rows, crop_px, crop_px, 1, C)``). They are not modalities: the
model never encodes or decodes them. Each is read with the maps' rules (the same rows,
RAM load, local copy or ``pread``) at the batch's crop rows, and ships in
``LeanRawBatch.side`` with each row's validity (``LeanRawBatch.side_valid``, the side
directory's ``valid.npy``) for training-only targets. Without side layers the loader is
exactly the one before the option existed.

Opt-in row layers (``CompactSourceConfig.row_layers``, default none): one small value
vector per row (e.g. the climate-context targets of
``scripts/fast_recipe/build_envctx.py``), ``(rows, D)`` in a side directory, held in RAM
for the source's rows and gathered by row index into ``LeanRawBatch.row`` (``[B, D]``),
with each row's validity (``LeanRawBatch.row_valid``: ``<name>_valid.npy`` if the
directory has one, else its ``valid.npy``). A step whose source (the bucket's, or its
extra-rows draw) lacks a layer gets zeros and invalid rows. Without row layers the
loader is exactly the one before the option existed.

Opt-in extra rows (``LeanDataLoaderConfig.extra_rows``, default none; recipes:
``FR_LEAN_EXTRA_ROWS``): after the step's bucket is drawn, with probability ``f`` the
step reads its rows from a named extra source instead of the bucket's own (an extra set
with the same crop width, e.g. EuroCrops rows next to the main set's 32 px crops). The
bucket, its shapes and so its CUDA graph are the same; only the rows (and their side
layers) differ, so each step stays single-source. The draw uses its own seeded
generator, so every other draw of the step is the one without the option; without extra
rows the loader is exactly the one before the option existed.

Gradient accumulation (``grad_accum_steps = k``, default 1): ``global_batch_size`` stays
the samples per optimizer step; a step's batch holds ``k`` microbatches of one bucket,
``k`` times the bucket's microbatch rows (its batch size under ``global_batch_size /
k``), drawn, planned and read exactly as one batch of that many rows. The train module
replays the bucket's step once per microbatch (row slices,
:meth:`LeanRawBatch.microbatches`). So the same seed, ``global_batch_size`` and step
give the same rows and windows for every ``k`` (for buckets without their own batch
size).

Data parallel (``dp_world_size = W > 1``): ``global_batch_size`` stays the samples per
optimizer step, over all ranks. Every rank draws the step's bucket, source, rows and
windows for all ``W`` ranks' rows with the same seeded generators, then keeps its own
contiguous slice (:meth:`LeanDataLoader.rank_slice`). So ``W`` ranks read exactly the
rows and windows one GPU reads at the same ``global_batch_size`` (for buckets without
their own batch size); only the masking draws, made on each rank's GPU, differ. Local
copies (``CompactSourceConfig.local_cache_dir``) are made once per node and shared by
its ranks (:class:`_LocalCopy`).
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
import shutil
import threading
import time
import uuid
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
from olmo_core.data.data_loader import DataLoaderBase
from olmo_core.distributed.utils import get_fs_local_rank, get_rank, get_world_size
from upath import UPath

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MAX_SEQUENCE_LENGTH, Modality
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig
from olmoearth_pretrain.data.row_weights import (
    DEFAULT_CROP_THRESHOLD,
    DEFAULT_RARE_SATURATION,
    RowSampler,
    default_rare_stats_path,
    default_row_stats_path,
    load_crop_frac,
    load_rare_stats,
    parse_row_weights,
    rare_repeats,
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

# Default of the loader's per-step ``source`` arguments: the bucket's own source.
BUCKET_SOURCE = object()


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


class _ChunkWorkers:
    """Threads that run a queue of chunk tasks, with periodic progress logs.

    The structure shared by a :class:`CompactSource`'s background reads: the RAM load
    (:class:`_RamLoad`) and the copy to a local disk (:class:`_LocalCopy`). Subclasses
    queue tasks in ``self._tasks`` and implement :meth:`_do`, :attr:`fraction`,
    :attr:`complete` and :meth:`describe`. :meth:`run` runs ``threads`` workers in the
    caller's thread until the queue is empty (or :meth:`stop`); a failed task is
    recorded in ``errors`` and the others go on.
    """

    label = "load"  # in progress log lines
    thread_prefix = "lean-bg"

    def __init__(self, threads: int, log_every_s: float) -> None:
        """No tasks yet; :meth:`run` starts the workers."""
        self.threads = max(1, threads)
        self.errors: list[str] = []
        self.seconds: float | None = None
        self.log_every_s = log_every_s
        self._stop = False
        self._lock = threading.Lock()
        self._local = threading.local()
        self._started = time.monotonic()
        self._tasks: collections.deque = collections.deque()

    def _do(self, task: Any) -> None:
        raise NotImplementedError

    @property
    def fraction(self) -> float:
        """Share of the work done (bytes)."""
        raise NotImplementedError

    @property
    def complete(self) -> bool:
        """Every task's bytes are done."""
        raise NotImplementedError

    def describe(self) -> str:
        """Bytes, time, rate and how."""
        raise NotImplementedError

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

    def stop(self) -> None:
        """Drop the queued tasks (tasks in flight finish)."""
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
                self._do(task)
            except Exception as exc:  # noqa: BLE001 - reported; the bytes stay readable
                with self._lock:
                    self.errors.append(f"{task}: {exc!r}")

    def run(self) -> None:
        """Run the workers until every task is done (or :meth:`stop`); log progress."""
        self._started = time.monotonic()
        next_log = self._started + self.log_every_s
        workers = [
            threading.Thread(
                target=self._work, name=f"{self.thread_prefix}-{i}", daemon=True
            )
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
                        f"CompactSource: {self.label} {self.fraction:.0%}: "
                        f"{self.describe()}"
                    )
        self.seconds = time.monotonic() - self._started


class _RamLoad(_ChunkWorkers):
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

    label = "RAM load"
    thread_prefix = "lean-ram"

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
        super().__init__(threads, log_every_s)
        self.source = source
        self.num_rows = num_rows
        self.names = list(source.read_names)
        self.row_bytes = {name: source.row_bytes(name) for name in self.names}
        self.state = {name: np.zeros(num_rows, dtype=np.int8) for name in self.names}
        self.total_bytes = sum(self.row_bytes[n] * num_rows for n in self.names)
        self.bytes_ready = 0
        self.rows_fetched = 0  # (modality, row)s loaded by readers on first use
        self.rows_bypassed = 0  # reads served from the file while a row was loading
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
        self._tasks.extend(t for _, t in tasks)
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

    def _do(self, task: tuple[str, int, int]) -> None:
        self._load_chunk(*task)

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
        super().run()
        if self.complete:
            # Nothing reads through this load any more (every row is ready).
            self.close()

    def close(self) -> None:
        """Stop and close the files (only once nothing reads through this load)."""
        self.stop()
        fds, self._open_fds = self._open_fds, []
        for fd in fds:
            os.close(fd)


# Share of its file system a local copy leaves free by default.
_LOCAL_RESERVE_SHARE = 0.10
# Serializes the free-space checks and allocations of a process's local copies (the
# main and extra sets copy concurrently), so each check sees the others' allocations.
_LOCAL_ALLOC_LOCK = threading.Lock()
# Attempts of a chunk's read from the set before the chunk is left to the set's reads.
_LOCAL_COPY_ATTEMPTS = 3
# Shared copies: how long the node's other ranks wait for local rank 0 to publish its
# copy (its manifest) before reading the set instead.
_FOLLOWER_WAIT_S = 3600.0


def _align_up(n: int) -> int:
    """``n`` rounded up to the ``O_DIRECT`` alignment."""
    return -(-n // _DIRECT_ALIGN) * _DIRECT_ALIGN


def _write_exact(fd: int, view: memoryview, position: int, what: str) -> None:
    """``pwritev`` all of ``view`` at byte ``position`` (continuing short writes)."""
    done = 0
    while done < view.nbytes:
        got = os.pwritev(fd, [view[done:]], position + done)
        if got <= 0:
            raise OSError(f"short write of {what} at byte {position + done}")
        done += got


@dataclass(eq=False)
class _CachedFile:
    """One modality file's local copy: bytes ``[0, nbytes)`` in chunks."""

    name: str
    src_path: str
    nbytes: int
    chunk_bytes: int
    # ready[k]: chunk k is in the local file. Set only after all of its bytes are
    # written; never cleared (a failed file is dropped whole with ``failed``).
    ready: np.ndarray = field(init=False)
    num_chunks: int = field(init=False)
    chunks_done: int = 0
    bytes_ready: int = 0
    complete: bool = False  # every chunk ready
    failed: str = ""  # why reads stopped using the copy (a local write or read failed)
    skipped: str = ""  # why the file is not copied (no space, ...)
    src_fd: int = -1
    src_direct_fd: int = -1
    rw_fd: int = -1  # buffered: allocation, buffered writes and reads
    write_fd: int = -1  # O_DIRECT where supported
    read_fd: int = -1  # O_DIRECT where supported
    direct_write: bool = False
    direct_read: bool = False
    # Shared copies: the node's status map (num_chunks ready bytes, then a failed byte),
    # which ``ready`` views.
    status: Any = None

    def __post_init__(self) -> None:
        self.num_chunks = -(-self.nbytes // self.chunk_bytes)
        self.ready = np.zeros(self.num_chunks, dtype=bool)

    def fds(self) -> list[int]:
        """The open file descriptors."""
        return [
            fd
            for fd in (
                self.src_fd,
                self.src_direct_fd,
                self.rw_fd,
                self.write_fd,
                self.read_fd,
            )
            if fd >= 0
        ]


class _LocalCopy(_ChunkWorkers):
    """Copies a :class:`CompactSource`'s modality files to a local disk, chunk by chunk.

    Each training modality's file, from byte 0 to the end of the rows in use, is copied
    in ``chunk_bytes`` pieces (every file at the same pace) by ``threads`` workers, with
    ``O_DIRECT`` reads from the set and ``O_DIRECT`` writes to the copy (buffered where
    unsupported), so neither side goes through the page cache. A chunk is marked ready
    only after all of its bytes are written, and :meth:`reader` hands out the copy for a
    byte range only when every chunk the range touches is ready: a read never sees a
    partly written region. Every other read goes to the set, as without the copy; the
    bytes are the same either way.

    The copies are unnamed: each file is created in ``cache_dir`` and unlinked at once,
    so it lives while this process holds it open. A job that ends in any way frees its
    space, and processes sharing a directory never see each other's files. Before a
    file is copied its blocks are allocated (``posix_fallocate``), only if at least
    ``reserve_bytes`` (None: 10% of the file system) stay free afterwards; files that do
    not fit (the largest are allocated first) are read from the set. A failed write
    ends the copy of that file and a failed local read sends that file's reads back to
    the set: neither stops training. :meth:`run` copies in the caller's thread (the
    source runs it in a background thread).

    ``shared=True`` (several ranks of one job on a node): the node holds one copy.
    The ``leader`` (local rank 0) copies into named files in :meth:`shared_dir` and
    keeps each file's chunk flags in a small shared status file (one byte per chunk,
    then a failed byte), published with a manifest once every file is allocated. The
    other ranks copy nothing: they open the leader's files and map its status files, so
    ``ready`` (and so :meth:`reader`) is the leader's, and a file the leader drops is
    dropped by all.
    """

    label = "local copy"
    thread_prefix = "lean-cache"

    def __init__(
        self,
        source: CompactSource,
        cache_dir: str,
        num_rows: int,
        threads: int,
        chunk_bytes: int,
        reserve_bytes: int | None = None,
        log_every_s: float = 60.0,
        shared: bool = False,
        leader: bool = True,
        follower_wait_s: float = 3600.0,
    ) -> None:
        """Plan the copy (files are created and allocated in :meth:`run`)."""
        super().__init__(threads, log_every_s)
        self.source = source
        self.cache_dir = cache_dir
        self.num_rows = num_rows
        self.shared = shared
        # Without sharing every process is its own leader.
        self.leader = leader or not shared
        self.follower_wait_s = follower_wait_s
        self.chunk_bytes = max(
            _DIRECT_ALIGN, chunk_bytes // _DIRECT_ALIGN * _DIRECT_ALIGN
        )
        self.reserve_bytes = reserve_bytes
        self.files: dict[str, _CachedFile] = {}
        for name in source.read_names:
            offset = source._layout[name][0]
            file_end = offset + source.num_rows * source.row_bytes(name)
            used_end = offset + num_rows * source.row_bytes(name)
            self.files[name] = _CachedFile(
                name,
                source.path_of(name),
                min(file_end, _align_up(used_end)),
                self.chunk_bytes,
            )
        self.total_bytes = sum(f.nbytes for f in self.files.values())
        self.bytes_ready = 0
        # Reads served by the copy and by the set (unlocked counters: approximate).
        self.local_reads = 0
        self.set_reads = 0
        # O_DIRECT source fds replaced by buffered reads, closed in close().
        self._spare_fds: list[int] = []

    # ------------------------------------------------------------ setup

    def shared_dir(self) -> str:
        """The node's shared copy of this set (``shared``): one folder per job and set."""
        key = hashlib.sha1(
            "|".join(
                [
                    os.path.realpath(self.source.compact_dir),
                    str(self.num_rows),
                    str(self.chunk_bytes),
                    ",".join(sorted(self.files)),
                    os.environ.get("BEAKER_JOB_ID", ""),
                    os.environ.get("TORCHELASTIC_RUN_ID", ""),
                ]
            ).encode(),
            usedforsecurity=False,
        ).hexdigest()[:12]
        base = os.path.basename(os.path.normpath(self.source.compact_dir))
        return os.path.join(self.cache_dir, f"shared-{base}-{key}")

    def _open(self) -> None:
        """Create, allocate and open the copies; queue their chunks."""
        os.makedirs(self.cache_dir, exist_ok=True)
        tag = (
            f"{os.path.basename(os.path.normpath(self.source.compact_dir))}-"
            f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        folder = self.shared_dir() if self.shared else self.cache_dir
        if self.shared:
            # Leftovers of an earlier attempt of this job in this container.
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)
        # Largest first: when space runs out, the most bytes are local.
        for f in sorted(self.files.values(), key=lambda f: -f.nbytes):
            path = (
                os.path.join(folder, f"{f.name}.npy")
                if self.shared
                else os.path.join(self.cache_dir, f".{tag}-{f.name}.npy")
            )
            try:
                self._create(f, path)
                if self.shared:
                    self._map_status(f, os.path.join(folder, f"{f.name}.status"), True)
            except OSError as exc:
                f.skipped = str(exc)
                self._close_file(f)
                logger.warning(
                    f"CompactSource: {f.name} of {self.source.compact_dir} is not "
                    f"copied to {self.cache_dir} (read from the set): {exc}"
                )
        if self.shared:
            self._write_manifest(folder)
        tasks = []
        for order, f in enumerate(self.files.values()):
            if f.skipped:
                continue
            for k in range(f.num_chunks):
                tasks.append(((k / f.num_chunks, order), (f.name, k)))
        tasks.sort(key=lambda t: t[0])
        self._tasks.extend(t for _, t in tasks)

    def _map_status(self, f: _CachedFile, path: str, create: bool) -> None:
        """Map a shared copy's status file; ``f.ready`` becomes a view of it."""
        n = f.num_chunks + 1
        if create:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.ftruncate(fd, n)
                status = mmap.mmap(
                    fd, n, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
                )
            finally:
                os.close(fd)
        else:
            fd = os.open(path, os.O_RDONLY)
            try:
                status = mmap.mmap(fd, n, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
            finally:
                os.close(fd)
        f.status = status
        f.ready = np.frombuffer(status, dtype=np.bool_, count=f.num_chunks)

    def _write_manifest(self, folder: str) -> None:
        """Publish the leader's files to the node's other ranks (atomically)."""
        record = {
            "chunk_bytes": self.chunk_bytes,
            "num_rows": self.num_rows,
            "files": {
                f.name: {
                    "nbytes": f.nbytes,
                    "num_chunks": f.num_chunks,
                    "skipped": f.skipped,
                }
                for f in self.files.values()
            },
        }
        tmp = os.path.join(folder, f".manifest.tmp{os.getpid()}")
        with open(tmp, "w") as out:
            json.dump(record, out)
        os.replace(tmp, os.path.join(folder, "manifest.json"))

    def _open_follower(self) -> None:
        """Open the leader's copies and status maps once its manifest is there."""
        folder = self.shared_dir()
        manifest_path = os.path.join(folder, "manifest.json")
        deadline = time.monotonic() + self.follower_wait_s
        while not os.path.exists(manifest_path):
            if self._stop or time.monotonic() > deadline:
                why = "the node's copying rank published no copy"
                for f in self.files.values():
                    f.skipped = why
                logger.warning(
                    f"CompactSource: {why} of {self.source.compact_dir} in {folder}; "
                    "this rank reads the set"
                )
                return
            time.sleep(0.5)
        with open(manifest_path) as src:
            manifest = json.load(src)
        for f in self.files.values():
            entry = manifest["files"].get(f.name)
            if (
                entry is None
                or manifest["chunk_bytes"] != self.chunk_bytes
                or entry["nbytes"] != f.nbytes
            ):
                f.skipped = "not in the node's copy"
                continue
            if entry["skipped"]:
                f.skipped = entry["skipped"]
                continue
            path = os.path.join(folder, f"{f.name}.npy")
            try:
                f.rw_fd = os.open(path, os.O_RDONLY)
                try:
                    f.read_fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                    f.direct_read = True
                except OSError:
                    f.read_fd = -1
                self._probe_direct_read(f)
                self._map_status(f, os.path.join(folder, f"{f.name}.status"), False)
            except OSError as exc:
                f.skipped = str(exc)
                self._close_file(f)
                logger.warning(
                    f"CompactSource: cannot read the node's copy of {f.name} of "
                    f"{self.source.compact_dir} ({exc}); read from the set"
                )

    def _probe_direct_read(self, f: _CachedFile) -> None:
        """Buffered reads if the file system rejects an ``O_DIRECT`` read of the copy."""
        if f.direct_read:
            probe = mmap.mmap(
                -1, _DIRECT_ALIGN, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            )
            try:
                os.preadv(f.read_fd, [probe], 0)
            except OSError:
                f.direct_read = False
            finally:
                probe.close()
        if not f.direct_read and hasattr(os, "posix_fadvise"):
            # Buffered reads of whole crops at random rows: no read-ahead.
            os.posix_fadvise(f.rw_fd, 0, 0, os.POSIX_FADV_RANDOM)

    def _create(self, f: _CachedFile, path: str) -> None:
        """Allocate and open one copy (unnamed once open, unless the copy is shared)."""
        f.src_fd = os.open(f.src_path, os.O_RDONLY)
        try:
            f.src_direct_fd = os.open(f.src_path, os.O_RDONLY | os.O_DIRECT)
        except OSError as exc:
            logger.warning(f"CompactSource: no O_DIRECT for {f.src_path} ({exc})")
        with _LOCAL_ALLOC_LOCK:
            st = os.statvfs(self.cache_dir)
            free = st.f_bavail * st.f_frsize
            reserve = (
                self.reserve_bytes
                if self.reserve_bytes is not None
                else int(_LOCAL_RESERVE_SHARE * st.f_blocks * st.f_frsize)
            )
            if free - f.nbytes < reserve:
                raise OSError(
                    errno.ENOSPC,
                    f"{free / 2**30:.0f} GiB free, the copy takes "
                    f"{f.nbytes / 2**30:.1f} GiB and {reserve / 2**30:.0f} GiB stay free",
                )
            f.rw_fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                try:
                    f.write_fd = os.open(path, os.O_WRONLY | os.O_DIRECT)
                    f.direct_write = True
                except OSError:
                    f.write_fd = -1
                try:
                    f.read_fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                    f.direct_read = True
                except OSError:
                    f.read_fd = -1
            finally:
                if not self.shared:
                    # Unnamed from here on: freed when this process closes it or exits.
                    os.unlink(path)
            os.posix_fallocate(f.rw_fd, 0, f.nbytes)
        self._probe_direct_read(f)

    def _close_file(self, f: _CachedFile) -> None:
        for fd in f.fds():
            os.close(fd)
        f.src_fd = f.src_direct_fd = f.rw_fd = f.write_fd = f.read_fd = -1

    # ------------------------------------------------------------ copying

    def _read_source(
        self, f: _CachedFile, view: memoryview, start: int, n: int
    ) -> None:
        """Bytes ``[start, start + n)`` of the set's file into ``view`` (aligned)."""
        fd = f.src_direct_fd
        if fd >= 0:
            done = 0
            try:
                while done < n:
                    # At the end of the file the read is short; the bytes needed are there.
                    got = os.preadv(fd, [view[done:]], start + done)
                    if got <= 0:
                        raise OSError(
                            f"short read of {f.src_path} at byte {start + done}"
                        )
                    done += got
                return
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
                # Buffered reads of this file from now on (the fd stays open until
                # close(): another worker may be using it).
                with self._lock:
                    dropped = f.src_direct_fd == fd
                    if dropped:
                        f.src_direct_fd = -1
                        self._spare_fds.append(fd)
                if dropped:
                    logger.warning(
                        f"CompactSource: O_DIRECT read of {f.src_path} failed ({exc}); "
                        "buffered reads from now on"
                    )
        _read_exact(f.src_fd, view[:n], start, f.src_path)

    def _write_local(
        self, f: _CachedFile, view: memoryview, start: int, n: int
    ) -> None:
        """``view[:n]`` to bytes ``[start, start + n)`` of the copy."""
        if f.direct_write and n % _DIRECT_ALIGN == 0:
            try:
                _write_exact(f.write_fd, view[:n], start, f.name)
                return
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
                f.direct_write = False
                logger.warning(
                    f"CompactSource: O_DIRECT write of the {f.name} copy failed ({exc}); "
                    "buffered writes from now on"
                )
        # The file's unaligned tail, or no O_DIRECT: through the page cache. O_DIRECT
        # reads of the range see these bytes (the kernel writes the range back first).
        _write_exact(f.rw_fd, view[:n], start, f.name)
        if hasattr(os, "posix_fadvise"):
            # Start writing back now and drop the pages once written.
            os.posix_fadvise(f.rw_fd, start, n, os.POSIX_FADV_DONTNEED)

    def _do(self, task: tuple[str, int]) -> None:
        name, k = task
        f = self.files[name]
        if f.failed:
            return
        start = k * self.chunk_bytes
        n = min(self.chunk_bytes, f.nbytes - start)
        view = memoryview(self._scratch(_align_up(n)))[: _align_up(n)]
        for attempt in range(_LOCAL_COPY_ATTEMPTS):
            try:
                self._read_source(f, view, start, n)
                break
            except OSError:
                if attempt == _LOCAL_COPY_ATTEMPTS - 1:
                    raise  # recorded; the chunk's reads stay with the set
                time.sleep(1.0 + attempt)
        try:
            self._write_local(f, view, start, n)
        except OSError as exc:
            self.fail(f, f"write failed: {exc!r}")
            raise
        with self._lock:
            if f.failed:
                return
            # After the write: readers may take the chunk from the copy from now on.
            f.ready[k] = True
            f.chunks_done += 1
            f.bytes_ready += n
            self.bytes_ready += n
            if f.chunks_done == f.num_chunks:
                f.complete = True

    # ------------------------------------------------------------ reading

    def reader(self, name: str, position: int, nbytes: int) -> _CachedFile | None:
        """The copy of ``name`` if bytes ``[position, position + nbytes)`` are in it."""
        f = self.files.get(name)
        if f is None or f.failed:
            return None
        if f.complete:
            return f
        if position + nbytes > f.nbytes:
            return None
        c = self.chunk_bytes
        a, b = position // c, (position + nbytes - 1) // c
        ready = f.ready
        if a == b:
            return f if ready[a] else None
        if b == a + 1:
            return f if ready[a] and ready[b] else None
        return f if bool(ready[a : b + 1].all()) else None

    def read(self, f: _CachedFile, out: np.ndarray, position: int) -> None:
        """Bytes ``[position, position + out.nbytes)`` of the copy into ``out``."""
        view = memoryview(out).cast("B")
        n = view.nbytes
        if not f.direct_read:
            got = os.preadv(f.rw_fd, [view], position)
            if got != n:
                raise OSError(f"short read of the {f.name} copy at byte {position}")
            return
        # O_DIRECT: the aligned span around the bytes into this thread's buffer.
        lo = position - position % _DIRECT_ALIGN
        span = _align_up(position + n) - lo
        buf = memoryview(self._scratch(span))[:span]
        need = position + n - lo
        done = 0
        while done < need:
            # At the end of the file the read is short; the bytes needed are there.
            got = os.preadv(f.read_fd, [buf[done:]], lo + done)
            if got <= 0:
                raise OSError(f"short read of the {f.name} copy at byte {lo + done}")
            done += got
        # numpy copies without the GIL.
        np.copyto(
            np.frombuffer(view, dtype=np.uint8),
            np.frombuffer(buf, dtype=np.uint8, count=n, offset=position - lo),
        )

    def fail(self, f: _CachedFile, why: str) -> None:
        """Stop using (and copying) a file's copy: its reads go to the set again."""
        with self._lock:
            if f.failed:
                return
            f.failed = why
            f.complete = False
            self.bytes_ready -= f.bytes_ready
            if self.shared and self.leader and f.status is not None:
                # The node's other ranks stop reading this copy too.
                f.status[f.num_chunks] = 1
        logger.warning(
            f"CompactSource: the local copy of {f.name} ({self.cache_dir}) {why}; "
            "its reads go to the set from now on"
        )

    # ------------------------------------------------------------ state

    @property
    def fraction(self) -> float:
        """Share of the used bytes that reads take from the copy."""
        return self.bytes_ready / max(self.total_bytes, 1)

    @property
    def complete(self) -> bool:
        """Every file is copied whole: every read goes to the copy."""
        return all(f.complete for f in self.files.values())

    def describe(self) -> str:
        """Bytes, time, rate, how, and what is not copied."""
        seconds = self.seconds or (time.monotonic() - self._started)
        gib = self.bytes_ready / 2**30
        files = [f for f in self.files.values() if f.rw_fd >= 0 or f.failed]
        reads = self.local_reads + self.set_reads
        where = self.cache_dir
        if self.shared:
            role = "this rank copies" if self.leader else "made by local rank 0"
            where = f"{self.shared_dir()} (the node's shared copy; {role})"
        text = (
            f"{gib:.1f} of {self.total_bytes / 2**30:.1f} GiB in {seconds:.0f}s "
            f"({gib / max(seconds, 1e-6):.2f} GiB/s, {self.threads} threads, "
            f"{self.chunk_bytes / 2**20:g} MiB chunks; O_DIRECT writes "
            f"{sum(f.direct_write for f in files)}/{len(files)} files, reads "
            f"{sum(f.direct_read for f in files)}/{len(files)}) to {where}; "
            f"{self.local_reads / max(reads, 1):.0%} of {reads} reads from the copy"
        )
        skipped = [f.name for f in self.files.values() if f.skipped]
        failed = [f"{f.name} ({f.failed})" for f in self.files.values() if f.failed]
        if skipped:
            text += f"; not copied: {skipped}"
        if failed:
            text += f"; dropped: {failed}"
        if self.errors:
            text += f"; {len(self.errors)} chunk errors, first: {self.errors[0]}"
        return text

    def run(self) -> None:
        """Create the copies and copy until done (or :meth:`stop`); log progress.

        A shared copy's follower copies nothing: it follows the leader's status maps.
        """
        if not self.leader:
            self._follow()
            return
        try:
            self._open()
            super().run()
        finally:
            # The copying side is done; readers keep the copies' read fds.
            for f in self.files.values():
                for fd in (f.write_fd, f.src_fd, f.src_direct_fd):
                    if fd >= 0:
                        os.close(fd)
                f.write_fd = f.src_fd = f.src_direct_fd = -1

    def _follow(self) -> None:
        """A follower: open the node's copy, then track its chunks until complete."""
        self._started = time.monotonic()
        self._open_follower()
        next_log = self._started + self.log_every_s
        while not self._stop:
            pending = False
            total = 0
            for f in self.files.values():
                if f.skipped or f.failed or f.status is None:
                    continue
                if f.status[f.num_chunks]:
                    self.fail(f, "was dropped by the node's copying rank")
                    continue
                if not f.complete:
                    done = int(np.count_nonzero(f.ready))
                    last = bool(f.ready[-1])
                    tail = f.nbytes - (f.num_chunks - 1) * self.chunk_bytes
                    f.chunks_done = done
                    f.bytes_ready = (done - last) * self.chunk_bytes + last * tail
                    if done == f.num_chunks:
                        f.complete = True
                    else:
                        pending = True
                total += f.bytes_ready
            with self._lock:
                self.bytes_ready = total
            if not pending:
                break
            now = time.monotonic()
            if now >= next_log:
                next_log = now + self.log_every_s
                logger.info(
                    f"CompactSource: {self.label} {self.fraction:.0%}: {self.describe()}"
                )
            time.sleep(1.0)
        self.seconds = time.monotonic() - self._started

    def close(self) -> None:
        """Stop and close every file (only once nothing reads through the copy)."""
        self.stop()
        for f in self.files.values():
            self._close_file(f)
        fds, self._spare_fds = self._spare_fds, []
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
        local_cache_dir: Without ``in_memory``: copy the used rows' files to this
            directory on a local disk in background threads (from ``prepare``), and
            read each chunk from the copy once it is there (:class:`_LocalCopy`):
            the same bytes, without the network file system's latency and load. None
            (default): every read goes to the set's files.
        local_cache_threads: Concurrent chunk copies of the local copy.
        local_cache_chunk_mib: MiB per chunk of the local copy (rounded down to 4 KiB).
        local_cache_reserve_gib: GiB the local copy leaves free on its file system
            (files that do not fit stay on the set). None: 10% of the file system.
        side_layers: Side layers to read with the set, by name: ``{name: side_dir}``,
            ``side_dir`` holding ``<name>.npy`` (``(num_rows, crop_px, crop_px, 1, C)``,
            row-aligned with the set), ``valid.npy`` (``(num_rows,)`` bool) and a
            ``meta.json`` whose ``parent_build_id``, ``num_rows`` and ``crop_px`` must
            be the set's (see the module docstring). None (default): none.
        row_layers: Row layers to read with the set, by name: ``{name: dir}``, ``dir``
            holding ``<name>.npy`` (``(num_rows, D)``, row-aligned with the set; held
            in RAM for the rows in use), ``<name>_valid.npy`` or ``valid.npy``
            (``(num_rows,)`` bool) and a ``meta.json`` checked as a side layer's. None
            (default): none.
    """

    compact_dir: str
    training_modalities: list[str]
    num_samples: int | None = None
    in_memory: bool = False
    background_load: bool = False
    direct_io: bool = False
    load_threads: int = 32
    load_chunk_mib: float | None = None
    local_cache_dir: str | None = None
    local_cache_threads: int = 32
    local_cache_chunk_mib: float = 16.0
    local_cache_reserve_gib: float | None = None
    side_layers: dict[str, str] | None = None
    row_layers: dict[str, str] | None = None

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
            local_cache_dir=self.local_cache_dir,
            local_cache_threads=self.local_cache_threads,
            local_cache_chunk_mib=self.local_cache_chunk_mib,
            local_cache_reserve_gib=self.local_cache_reserve_gib,
            side_layers=self.side_layers,
            row_layers=self.row_layers,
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
        local_cache_dir: str | None = None,
        local_cache_threads: int = 32,
        local_cache_chunk_mib: float = 16.0,
        local_cache_reserve_gib: float | None = None,
        side_layers: dict[str, str] | None = None,
        row_layers: dict[str, str] | None = None,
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
        self.local_cache_dir = local_cache_dir or None
        self.local_cache_threads = local_cache_threads
        self.local_cache_chunk_mib = local_cache_chunk_mib
        self.local_cache_reserve_gib = local_cache_reserve_gib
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
        # Side layers (by name: their directory and meta.json): read like the maps.
        self.side_dirs: dict[str, str] = dict(side_layers or {})
        self.side_meta: dict[str, dict[str, Any]] = {
            name: self._check_side_layer(name, side_dir)
            for name, side_dir in self.side_dirs.items()
        }
        # Every file the source reads per row: the modalities, then the side layers.
        self.read_names = [*self.training_modalities, *self.side_dirs]
        self._layout: dict[str, tuple[int, tuple[int, ...], np.dtype]] = {}
        paths = [self.path_of(name) for name in self.read_names]
        # In parallel: the first open of each (huge) file on a node can take ~0.5 s
        # on Weka; one after the other they took ~5 s of every job's startup.
        with ThreadPoolExecutor(max_workers=max(1, len(paths))) as pool:
            layouts = list(pool.map(_npy_layout, paths))
        for name, path, (offset, shape, dtype) in zip(self.read_names, paths, layouts):
            if shape[0] != self.num_rows or shape[1] != self.crop_px:
                raise ValueError(f"{path}: shape {shape} does not match meta.json")
            if name in self.side_dirs and (
                len(shape) != 5 or shape[2] != self.crop_px or shape[3] != 1
            ):
                raise ValueError(
                    f"{path}: side layer shape {shape}, expected (rows, "
                    f"{self.crop_px}, {self.crop_px}, 1, C)"
                )
            self._layout[name] = (offset, shape, dtype)
        # Per prepared row, each side layer's validity (set by prepare).
        self.side_valid: dict[str, np.ndarray] = {}
        # Row layers (by name: their directory and meta.json): a vector per row.
        self.row_dirs: dict[str, str] = dict(row_layers or {})
        self.row_meta: dict[str, dict[str, Any]] = {}
        self._row_layout: dict[str, tuple[int, tuple[int, ...], np.dtype]] = {}
        for name, row_dir in self.row_dirs.items():
            if name in self.side_dirs:
                raise ValueError(f"row layer {name!r} has a side layer's name")
            self.row_meta[name] = self._check_side_layer(name, row_dir)
            path = os.path.join(row_dir, f"{name}.npy")
            layout = _npy_layout(path)
            shape, dtype = layout[1], layout[2]
            if len(shape) != 2 or shape[0] != self.num_rows:
                raise ValueError(
                    f"{path}: row layer shape {shape}, expected ({self.num_rows}, D)"
                )
            if dtype.name not in _TORCH_DTYPES or dtype.name == "uint16":
                raise ValueError(f"{path}: unsupported row layer dtype {dtype}")
            self._row_layout[name] = layout
        # Per prepared row, each row layer's values and validity (set by prepare).
        self.row_values: dict[str, np.ndarray] = {}
        self.row_valid: dict[str, np.ndarray] = {}
        self.sample_indices: np.ndarray | None = None
        self._fds: dict[str, int] = {}
        self._fd_lock = threading.Lock()
        self._ram: dict[str, np.ndarray] = {}
        # The RAM load while rows are still missing (None once every row is in RAM).
        self._load: _RamLoad | None = None
        self._load_thread: threading.Thread | None = None
        # The copy to local_cache_dir (None without one).
        self._local: _LocalCopy | None = None
        self._local_thread: threading.Thread | None = None

    # ---------------------------------------------------------------- shapes

    def _check_side_layer(self, name: str, side_dir: str) -> dict[str, Any]:
        """A side layer's ``meta.json``, checked against the set's."""
        if name in self.stored_order:
            raise ValueError(f"side layer {name!r} has a modality's name")
        with open(os.path.join(side_dir, "meta.json")) as f:
            meta: dict[str, Any] = json.load(f)
        want = {
            "parent_build_id": self.meta.get("build_id"),
            "num_rows": self.num_rows,
            "crop_px": self.crop_px,
        }
        got = {key: meta.get(key) for key in want}
        if got != want:
            raise ValueError(
                f"side layer {name!r} ({side_dir}) was built for {got}, the set "
                f"{self.compact_dir} is {want}"
            )
        return meta

    def path_of(self, name: str) -> str:
        """The ``.npy`` file of a modality (or of a side layer)."""
        side_dir = self.side_dirs.get(name)
        if side_dir is not None:
            return os.path.join(side_dir, f"{name}.npy")
        return os.path.join(self.compact_dir, f"{name}.npy")

    def side_dtype(self, name: str) -> str:
        """Stored dtype of a side layer."""
        return self._layout[name][2].name

    def row_spec(self, name: str) -> tuple[str, int]:
        """Stored dtype and width ``D`` of a row layer."""
        _, shape, dtype = self._row_layout[name]
        return dtype.name, int(shape[1])

    def row_valid_path(self, name: str) -> str:
        """A row layer's validity file: ``<name>_valid.npy`` if present, else ``valid.npy``."""
        row_dir = self.row_dirs[name]
        own = os.path.join(row_dir, f"{name}_valid.npy")
        return own if os.path.exists(own) else os.path.join(row_dir, "valid.npy")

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
        """Identifies the set and the rows in use (and the side layers, if any)."""
        h = hashlib.sha256()
        h.update(
            f"{os.path.normpath(self.compact_dir)},{self.meta.get('build_id')},"
            f"{sorted(self.training_modalities)},{self.num_samples}".encode()
        )
        if self.side_dirs:
            h.update(
                str(
                    sorted(
                        (name, meta.get("build_id"))
                        for name, meta in self.side_meta.items()
                    )
                ).encode()
            )
        if self.row_dirs:
            h.update(
                str(
                    sorted(
                        ("row", name, meta.get("build_id"))
                        for name, meta in self.row_meta.items()
                    )
                ).encode()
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
        for name, side_dir in self.side_dirs.items():
            side_valid = _read_npy_prefix(os.path.join(side_dir, "valid.npy"), num_rows)
            if side_valid.shape != (num_rows,) or side_valid.dtype != bool:
                raise ValueError(
                    f"{side_dir}/valid.npy: {side_valid.dtype} {side_valid.shape}, "
                    f"expected bool ({num_rows},) rows"
                )
            self.side_valid[name] = side_valid[rows]
            logger.info(
                f"CompactSource: side layer {name!r} from {side_dir}: "
                f"{int(self.side_valid[name].sum())} of {len(rows)} rows valid"
            )
        for name, row_dir in self.row_dirs.items():
            values = _read_npy_prefix(os.path.join(row_dir, f"{name}.npy"), num_rows)
            row_valid = _read_npy_prefix(self.row_valid_path(name), num_rows)
            if row_valid.shape != (num_rows,) or row_valid.dtype != bool:
                raise ValueError(
                    f"{self.row_valid_path(name)}: {row_valid.dtype} {row_valid.shape}, "
                    f"expected bool ({num_rows},) rows"
                )
            self.row_values[name] = np.ascontiguousarray(values[rows])
            self.row_valid[name] = row_valid[rows]
            logger.info(
                f"CompactSource: row layer {name!r} {self.row_spec(name)} from "
                f"{row_dir}: {int(self.row_valid[name].sum())} of {len(rows)} rows valid"
            )
        logger.info(
            f"CompactSource: {len(rows)} of {num_rows} rows ({self.num_rows} in the set); "
            f"{int(self.no_data.sum())} with no multitemporal data; index read in "
            f"{time.monotonic() - start:.1f}s"
        )
        if self.in_memory:
            self._load_to_ram(num_rows)
            if self.local_cache_dir:
                logger.info(
                    f"CompactSource: rows of {self.compact_dir} in RAM, no local copy "
                    f"in {self.local_cache_dir}"
                )
        elif self.local_cache_dir:
            self._start_local_copy(num_rows)

    def _start_local_copy(self, num_rows: int) -> None:
        """Copy rows ``[0, num_rows)`` of every modality to the local disk.

        In background threads; reads switch to the copy chunk by chunk.
        """
        assert self.local_cache_dir is not None
        # Several ranks of this job on the node (torchrun): one copy, made by local
        # rank 0 and read by all.
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE") or 1)
        local_rank = int(os.environ.get("LOCAL_RANK") or 0)
        copy = _LocalCopy(
            self,
            self.local_cache_dir,
            num_rows,
            threads=self.local_cache_threads,
            chunk_bytes=max(1, int(self.local_cache_chunk_mib * 2**20)),
            reserve_bytes=(
                None
                if self.local_cache_reserve_gib is None
                else int(self.local_cache_reserve_gib * 2**30)
            ),
            shared=local_world > 1,
            leader=local_rank == 0,
            follower_wait_s=_FOLLOWER_WAIT_S,
        )
        self._local = copy

        def run() -> None:
            try:
                copy.run()
            except Exception as exc:  # noqa: BLE001 - the set's files stay readable
                logger.warning(
                    f"CompactSource: local copy of {self.compact_dir} to "
                    f"{copy.cache_dir} failed ({exc!r}); reads stay on the set"
                )
                return
            if copy.complete:
                logger.info(
                    f"CompactSource: local copy of {self.compact_dir} complete, every "
                    f"read from the copy now: {copy.describe()}" + _since_job_start()
                )
            else:
                logger.warning(
                    f"CompactSource: local copy of {self.compact_dir} ended with "
                    f"{copy.fraction:.0%} of the bytes local (the rest is read from "
                    f"the set): {copy.describe()}" + _since_job_start()
                )

        self._local_thread = threading.Thread(
            target=run, name="lean-local-copy", daemon=True
        )
        self._local_thread.start()
        logger.info(
            f"CompactSource: copying {copy.total_bytes / 2**30:.1f} GiB of {num_rows} "
            f"rows of {self.compact_dir} to {copy.cache_dir} in the background "
            f"({copy.threads} threads, {copy.chunk_bytes / 2**20:g} MiB chunks); reads "
            "switch to the copy chunk by chunk"
        )

    def _load_to_ram(self, num_rows: int) -> None:
        """Read rows ``[0, num_rows)`` of every modality into RAM, in parallel reads.

        One sequential stream from Weka reads ~0.1-0.2 GB/s; many concurrent
        ``preadv`` calls of a few MB each read several GB/s. With ``background_load``
        this returns at once and :class:`_RamLoad` runs in a daemon thread.
        """
        for name in self.read_names:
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

    # ---------------------------------------------------------------- local copy

    @property
    def local_cache(self) -> bool:
        """Reads switch to a copy on a local disk as it fills."""
        return self._local is not None

    def local_cache_bytes(self) -> tuple[int, int]:
        """Bytes reads take from the local copy, and bytes in use (0, 0 without one)."""
        copy = self._local
        if copy is None:
            return 0, 0
        return copy.bytes_ready, copy.total_bytes

    def local_cache_fraction(self) -> float:
        """Share of the bytes in use that reads take from the local copy."""
        copy = self._local
        return 0.0 if copy is None else copy.fraction

    @property
    def local_cache_complete(self) -> bool:
        """Every read goes to the local copy."""
        copy = self._local
        return copy is not None and copy.complete

    def wait_local_cache(self, timeout: float | None = None) -> bool:
        """Wait for the local copy to end; True if every read goes to it."""
        if self._local_thread is not None:
            self._local_thread.join(timeout)
        return self.local_cache_complete

    def close(self) -> None:
        """Stop background loads and copies, close the files (reads must have ended)."""
        load = self._load
        if load is not None:
            load.stop()
        if self._load_thread is not None:
            self._load_thread.join()
        if load is not None:
            load.close()
        copy = self._local
        if copy is not None:
            copy.stop()
            if self._local_thread is not None:
                self._local_thread.join()
            copy.close()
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
        offset, shape, _ = self._layout[name]
        line = self.line_bytes(name)
        position = offset + row * shape[1] * line + start_h * line
        copy = self._local
        if copy is not None:
            # From the local copy once every chunk of the bytes is there.
            cached = copy.reader(name, position, out.nbytes)
            if cached is not None:
                try:
                    copy.read(cached, out, position)
                    copy.local_reads += 1
                    return
                except OSError as exc:
                    copy.fail(cached, f"read failed: {exc!r}")
            copy.set_reads += 1
        fd = self._fds.get(name)
        if fd is None:
            with self._fd_lock:
                fd = self._fds.get(name)
                if fd is None:
                    fd = os.open(self.path_of(name), os.O_RDONLY)
                    self._fds[name] = fd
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
    # and the share of rows at or above the cropland threshold (None: not known). For
    # the rarecrop scheme (row_stat_name "rare"): mean rare-crop pixel fraction and
    # share of upweighted rows.
    crop_frac: float | None = None
    crop_rows: float | None = None
    row_stat_name: str = "crop"
    # Gradient accumulation: equal consecutive row blocks, one per microbatch.
    num_microbatches: int = 1
    # With the loader's timeline_inputs (else None): ``[B, M_mt, 12]`` whether each
    # stored slot of each multitemporal modality holds data, and its calendar month
    # (0-11), for targets computed from the whole stored timeline.
    timeline_valid: torch.Tensor | None = None
    timeline_month: torch.Tensor | None = None
    # With side layers (else empty): per layer the ``[B, P, S, 1, C]`` stored rows of the
    # crop (as ``raw``'s maps; zeros for a bucket whose source lacks the layer) and the
    # ``[B]`` row validity (False there).
    side: dict[str, torch.Tensor] = field(default_factory=dict)
    side_valid: dict[str, torch.Tensor] = field(default_factory=dict)
    # With row layers (else empty): per layer the ``[B, D]`` values of the step's rows
    # (zeros for a bucket whose source lacks the layer) and their ``[B]`` validity
    # (False there).
    row: dict[str, torch.Tensor] = field(default_factory=dict)
    row_valid: dict[str, torch.Tensor] = field(default_factory=dict)
    # With extra rows (else None): the extra source the step's rows came from (None:
    # the bucket's own source).
    extra_rows: str | None = None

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
        if self.timeline_valid is not None:
            out["timeline_valid"] = self.timeline_valid
        if self.timeline_month is not None:
            out["timeline_month"] = self.timeline_month
        for name, tensor in self.side.items():
            out[f"side/{name}"] = tensor
            out[f"side_valid/{name}"] = self.side_valid[name]
        for name, tensor in self.row.items():
            out[f"row/{name}"] = tensor
            out[f"row_valid/{name}"] = self.row_valid[name]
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
    ``cropmix[<pct>]``, ``rarecrop[<k>]``) over the main set's rows, from the set's
    per-row cropland fractions (``row_stats_path``, default
    ``<compact_dir>/stats/row_stats.npz``; a row is cropland at ``crop_frac >=
    crop_threshold``) or, for ``rarecrop``, its per-row rare-crop scores
    (``rare_stats_path``, default ``<compact_dir>/stats/rarecrop_stats.npz``; full
    weight at ``rare_score >= rare_saturation``). The scheme sets each epoch's row
    order (a function of seed and epoch, so resumable); each step then records its
    rows' cropland (or rare-crop) fraction. Buckets that read an extra source are not
    reweighted.

    ``grad_accum_steps`` (default 1): microbatches per step (see the module docstring);
    ``global_batch_size`` must be a multiple of it.

    ``local_io_threads`` (default None: keep ``num_io_threads``): once every source the
    loader reads is local (a complete local copy, or a finished RAM load) and at least
    one has a local copy, the batches are read by this many threads instead (many
    threads hide a network file system's latency; a local disk needs fewer).

    ``timeline_inputs`` (default False): every batch also carries each stored slot's
    validity and calendar month for the whole stored timeline (:meth:`_timeline_plan`),
    not only the bucket's window.

    Side layers (:class:`CompactSourceConfig` ``side_layers`` of ``source`` or of an
    extra source; default none): every batch carries each layer any source has
    (:attr:`side_layers`), read at the crop's rows like a map, with its rows' validity.
    A bucket whose source lacks a layer gets zeros and invalid rows for it (e.g. no
    labels for the 64 px steps), so every bucket has the same inputs.

    Row layers (:class:`CompactSourceConfig` ``row_layers``; default none): every batch
    carries each layer any source has (:attr:`row_layers`), the step's rows' vectors and
    validity, gathered from the step's source's RAM copy (with ``extra_rows``, the drawn
    source's); zeros and invalid rows for a step whose source lacks the layer.

    ``extra_rows`` (default None: off) maps extra source names to step shares ``f``:
    each step whose bucket reads a source of that extra source's crop width draws, from
    ``np.random.default_rng([seed, epoch, step, 3])``, whether its rows come from the
    extra source instead (cumulative shares per crop width, below 1). The rows are the
    extra source's epoch permutation at the step's position (as for a bucket that
    names an extra source). Sources used this way are not named by any bucket.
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
        local_io_threads: int | None = None,
        rare_stats_path: str | None = None,
        rare_saturation: float = DEFAULT_RARE_SATURATION,
        timeline_inputs: bool = False,
        extra_rows: dict[str, float] | None = None,
    ) -> None:
        """Create the loader; see :class:`LeanDataLoaderConfig`."""
        super().__init__(
            work_dir=work_dir,
            global_batch_size=global_batch_size,
            dp_world_size=dp_world_size,
            dp_rank=dp_rank,
            fs_local_rank=fs_local_rank,
        )
        if not buckets:
            raise ValueError("the lean loader needs at least one bucket")
        if grad_accum_steps < 1 or global_batch_size % (
            grad_accum_steps * dp_world_size
        ):
            raise ValueError(
                f"grad_accum_steps ({grad_accum_steps}) must be >= 1, and "
                f"grad_accum_steps x dp_world_size ({grad_accum_steps * dp_world_size}) "
                f"must divide global_batch_size ({global_batch_size})"
            )
        self.grad_accum_steps = grad_accum_steps
        # Samples per microbatch on this rank (one replay of a bucket's step); buckets'
        # own batch sizes apply to it. Data parallel: every rank plans the step's rows
        # for all ranks with the same generators and takes its own contiguous slice
        # (_make_batch), so one rank gives exactly the single-GPU batches.
        self.microbatch_size = global_batch_size // (grad_accum_steps * dp_world_size)
        self.dataset = source
        self.extra_sources: dict[str, CompactSource] = dict(extra_sources or {})
        for name, extra in self.extra_sources.items():
            _check_compatible(source, extra, name)
            extra.prepare()  # no-op when prepared
        # Side layers of any source: name -> (stored dtype, (T, C)), the same everywhere.
        self.side_layers: dict[str, tuple[str, tuple[int, int]]] = {}
        for src in [source, *self.extra_sources.values()]:
            for name in src.side_dirs:
                spec = (src.side_dtype(name), src.row_shape(name)[2:])
                if self.side_layers.setdefault(name, spec) != spec:
                    raise ValueError(
                        f"side layer {name!r} is {spec} in {src.compact_dir}, "
                        f"{self.side_layers[name]} in another source"
                    )
        # Row layers of any source: name -> (stored dtype, width), the same everywhere.
        self.row_layers: dict[str, tuple[str, int]] = {}
        for src in [source, *self.extra_sources.values()]:
            for name in src.row_dirs:
                row_spec = src.row_spec(name)
                if self.row_layers.setdefault(name, row_spec) != row_spec:
                    raise ValueError(
                        f"row layer {name!r} is {row_spec} in {src.compact_dir}, "
                        f"{self.row_layers[name]} in another source"
                    )
        self.buckets = list(buckets)
        for bucket in self.buckets:
            bucket_source = self.source_of(bucket)
            bucket.validate(
                crop_px=bucket_source.crop_px, max_patch_size=max_patch_size
            )
            if bucket.timesteps > MAX_SEQUENCE_LENGTH:
                raise ValueError(f"bucket {bucket} has more than 12 timesteps")
            # At most the global batch, and at most the rows of an extra source.
            rows = self.global_step_batch_size(bucket)
            if bucket.source is not None and rows > len(bucket_source):
                raise ValueError(
                    f"bucket {bucket} takes {rows} rows per step, source "
                    f"{bucket.source!r} has {len(bucket_source)}"
                )
        self.extra_rows: dict[str, float] = dict(extra_rows or {})
        # Per crop width: the extra-rows sources a step of that width may draw.
        self._extra_rows_by_px: dict[int, list[tuple[str, float]]] = {}
        if self.extra_rows:
            self._init_extra_rows()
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
        self.local_io_threads = local_io_threads
        self.timeline_inputs = timeline_inputs
        self._pool: ThreadPoolExecutor | None = None
        # The IO threads switched to local_io_threads (once every read is local).
        self._io_switched = False
        self._perm: np.ndarray | None = None
        self._extra_perms: dict[str, np.ndarray] = {}
        self.row_sampler: RowSampler | None = None
        scheme = parse_row_weights(row_weights)
        if scheme is not None and scheme.rare_repeat:
            source.prepare()  # no-op when prepared
            assert source.sample_indices is not None
            stats_path = rare_stats_path or default_rare_stats_path(source.compact_dir)
            rare_frac, rare_score = load_rare_stats(
                stats_path, source.num_rows, source.meta.get("build_id")
            )
            self.row_sampler = RowSampler(
                scheme,
                rare_frac[source.sample_indices],
                threshold=rare_saturation,
                batch_size=global_batch_size,
                repeats=rare_repeats(
                    rare_score[source.sample_indices],
                    scheme.rare_repeat,
                    rare_saturation,
                ),
            )
        elif scheme is not None:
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
        if self.row_sampler is not None:
            logger.info(
                f"lean loader: {self.row_sampler.describe()} (statistics: {stats_path})"
            )
        self._mock_cache: dict[int, LeanBatch] = {}
        self._mock_futures: dict[int, Future[LeanBatch]] = {}
        for name, extra in self.extra_sources.items():
            used = [str(b) for b in self.buckets if b.source == name]
            if name in self.extra_rows:
                used = [
                    f"{self.extra_rows[name]:.0%} of the steps of every "
                    f"{extra.crop_px} px bucket (extra rows)"
                ]
            logger.info(
                f"lean loader: extra source {name!r} ({extra.compact_dir}, "
                f"{extra.crop_px} px, {len(extra)} rows, "
                f"{'in RAM' if extra.in_memory else 'pread'}) for {used}"
            )

    def _init_extra_rows(self) -> None:
        """Check ``extra_rows`` and group its sources by crop width."""
        named = {b.source for b in self.buckets if b.source is not None}
        widths = {self.source_of(b).crop_px for b in self.buckets}
        for name, share in self.extra_rows.items():
            extra = self.extra_sources.get(name)
            if extra is None:
                raise ValueError(
                    f"extra_rows names {name!r}, which is not an extra source "
                    f"({sorted(self.extra_sources)})"
                )
            if name in named:
                raise ValueError(
                    f"extra_rows source {name!r} is also a bucket's source"
                )
            if not 0.0 < share < 1.0:
                raise ValueError(f"extra_rows share of {name!r} must be in (0, 1)")
            if extra.crop_px not in widths:
                raise ValueError(
                    f"extra_rows source {name!r} has {extra.crop_px} px crops; the "
                    f"buckets read {sorted(widths)} px sources"
                )
            self._extra_rows_by_px.setdefault(extra.crop_px, []).append((name, share))
        for px, items in self._extra_rows_by_px.items():
            total = sum(share for _, share in items)
            if total >= 1.0:
                raise ValueError(
                    f"extra_rows shares of the {px} px sources sum to {total} >= 1"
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
            **self._row_weight_state(),
            **({"extra_rows": dict(self.extra_rows)} if self.extra_rows else {}),
        }

    def _row_weight_state(self) -> dict[str, Any]:
        """The row-weight scheme's entries of :meth:`state_dict` (none when off)."""
        sampler = self.row_sampler
        if sampler is None:
            return {}
        key = "rare_saturation" if sampler.scheme.rare_repeat else "crop_threshold"
        return {"row_weights": sampler.scheme.name, key: sampler.threshold}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Resume from :meth:`state_dict`."""
        if state_dict.get("dataset_fingerprint") != self.dataset.fingerprint:
            logger.warning("Restoring lean loader state from a different data source")
        extra = {name: src.fingerprint for name, src in self.extra_sources.items()}
        if state_dict.get("extra_source_fingerprints", {}) != extra:
            logger.warning("Restoring lean loader state with different extra sources")
        current = self._row_weight_state()
        keys = ("row_weights", "crop_threshold", "rare_saturation")
        saved = {k: state_dict[k] for k in keys if k in state_dict}
        if saved != current:
            logger.warning(
                "Restoring lean loader state with different row weights: saved "
                f"{saved}, now {current}"
            )
        if state_dict.get("extra_rows", {}) != self.extra_rows:
            logger.warning(
                f"Restoring lean loader state with different extra rows: saved "
                f"{state_dict.get('extra_rows', {})}, now {self.extra_rows}"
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
        if (
            self.local_io_threads
            and not self._io_switched
            and any(src.local_cache for src in self.sources())
            and self._reads_local()
        ):
            # Called by one thread (the batch producer), between batches.
            self._io_switched = True
            old, self._pool = self._pool, None
            if old is not None:
                old.shutdown(wait=False)
            self.num_io_threads = self.local_io_threads
            logger.info(
                f"lean loader: every read is local now, {self.num_io_threads} IO "
                "threads" + _since_job_start()
            )
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self.num_io_threads, thread_name_prefix="lean-io"
            )
        return self._pool

    def sources(self) -> list[CompactSource]:
        """The main source and the extra sources."""
        return [self.dataset, *self.extra_sources.values()]

    def _reads_local(self) -> bool:
        """Every source's reads come from a complete local copy or a finished RAM load."""
        return all(
            src.local_cache_complete or (src.in_memory and not src.loading)
            for src in self.sources()
        )

    def local_cache_fraction(self) -> float | None:
        """Share of the bytes in use that reads take from local copies.

        Over the sources with one; None if none has one.
        """
        ready = total = 0
        for src in self.sources():
            r, t = src.local_cache_bytes()
            ready += r
            total += t
        if not any(src.local_cache for src in self.sources()):
            return None
        return ready / max(total, 1)

    def source_of(
        self, bucket: LeanBucket, source: str | None | object = BUCKET_SOURCE
    ) -> CompactSource:
        """The compact crop set a bucket reads (``source``: a step's drawn source)."""
        name = bucket.source if source is BUCKET_SOURCE else source
        if name is None:
            return self.dataset
        assert isinstance(name, str)
        extra = self.extra_sources.get(name)
        if extra is None:
            raise ValueError(
                f"bucket {bucket} reads source {name!r}, which the loader does "
                f"not have (extra sources: {sorted(self.extra_sources)}); set "
                "LeanDataLoaderConfig.extra_sources (recipes: FR_LEAN_COMPACT_DIR_WIDE)"
            )
        return extra

    def step_source(self, bucket: LeanBucket, step: int) -> str | None:
        """The source a step's rows come from: the bucket's, or a drawn extra-rows one.

        Without extra rows (or none of the bucket's crop width): the bucket's source,
        no draw. Otherwise one uniform draw from the step's own generator
        (``[seed, epoch, step, 3]``), against the cumulative shares.
        """
        if not self._extra_rows_by_px:
            return bucket.source
        options = self._extra_rows_by_px.get(self.source_of(bucket).crop_px)
        if not options:
            return bucket.source
        u = float(np.random.default_rng([self.seed, self.epoch, step, 3]).random())
        total = 0.0
        for name, share in options:
            total += share
            if u < total:
                return name
        return bucket.source

    def microbatch_rows(self, bucket: LeanBucket) -> int:
        """Samples per microbatch of a bucket on this rank: its CUDA graph's static batch.

        Data parallel: the bucket's batch over all ranks (its own batch size or fraction
        of the microbatches of every rank), split evenly, rounded up.
        """
        if self.dp_world_size == 1:
            return bucket.resolved_batch_size(self.microbatch_size)
        total = bucket.resolved_batch_size(self.microbatch_size * self.dp_world_size)
        return max(1, -(-total // self.dp_world_size))

    def step_batch_size(self, bucket: LeanBucket) -> int:
        """Samples per step of a bucket on this rank: ``grad_accum_steps`` microbatches."""
        return self.grad_accum_steps * self.microbatch_rows(bucket)

    def global_step_batch_size(self, bucket: LeanBucket) -> int:
        """Samples per step of a bucket over every data-parallel rank."""
        return self.dp_world_size * self.step_batch_size(bucket)

    def rank_slice(self, bucket: LeanBucket) -> slice:
        """This rank's rows of a step's :meth:`global_step_batch_size` planned rows."""
        b = self.step_batch_size(bucket)
        return slice(self.dp_rank * b, (self.dp_rank + 1) * b)

    def step_rows(
        self, bucket: LeanBucket, step: int, source: str | None | object = BUCKET_SOURCE
    ) -> np.ndarray:
        """A step's rows over every rank (indices into its source's prepared rows).

        Main source: the first ``batch`` (:meth:`global_step_batch_size`) of the step's
        ``global_batch_size`` slot of the epoch order. Extra source: ``batch`` rows of
        its epoch permutation from position ``step * global_batch_size``, wrapping
        around. ``source``: the step's drawn source (default: the bucket's).
        """
        assert self._perm is not None
        b = self.global_step_batch_size(bucket)
        start = step * self.global_batch_size
        name = bucket.source if source is BUCKET_SOURCE else source
        if name is None:
            return self._perm[start : start + b]
        assert isinstance(name, str)
        perm = self._extra_perms[name]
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
        self,
        bucket: LeanBucket,
        rows: np.ndarray,
        rng: np.random.Generator,
        source: str | None | object = BUCKET_SOURCE,
    ) -> dict[str, np.ndarray]:
        """Crop and timestep windows of a batch (``rows`` index the prepared rows).

        Same rules as ``CompactCropDataset`` (and ``OlmoEarthDataset``): crop rows and
        columns uniform in the stored crop; the timestep window starts uniformly among
        the valid starts (``get_valid_start_ts``) of the cropped timeline; a slot of a
        modality with a missing-timestep mask is valid only if it is in range and
        holds data; an absent modality is missing everywhere. ``source``: the step's
        drawn source (default: the bucket's).
        """
        src = self.source_of(bucket, source)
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
        plan = {
            "start_h": start_h,
            "start_w": start_w,
            "start_t": start_t,
            "slots": slots.astype(np.int64),
            "valid_mt": valid_mt,
            "present": present,
            "timestamps": timestamps,
            "mt_present": mt_present,
        }
        if self.timeline_inputs:
            plan.update(self._timeline_plan(src, rows, mt_present))
        return plan

    @staticmethod
    def _timeline_plan(
        src: CompactSource, rows: np.ndarray, mt_present: np.ndarray
    ) -> dict[str, np.ndarray]:
        """``timeline_inputs``: every stored slot's validity and calendar month.

        By the rules :meth:`plan` applies to the window's slots: a modality with a
        missing-timestep mask stores timeline position ``s`` in slot ``s`` (valid if
        filled); one without stores the cropped timeline from its first position
        (``first + s``, valid while ``s`` is within the cropped length). An absent
        modality, or a row without multitemporal data, is invalid everywhere. Returns
        ``[B, M_mt, 12]`` ``timeline_valid`` (bool) and ``timeline_month`` (int64).
        """
        s = np.arange(MAX_SEQUENCE_LENGTH)
        has_mask = src.has_mask[rows][..., None]  # [B, M_mt, 1]
        first = src.first[rows][:, None, None]
        last = src.last[rows][:, None, None]
        position = np.where(has_mask, s, np.minimum(first + s, last))
        in_length = s < src.current_length[rows][:, None, None]
        valid = np.where(has_mask, src.filled[rows], in_length)
        valid &= mt_present[..., None] & ~src.no_data[rows][:, None, None]
        months = np.broadcast_to(src.timestamps[rows][:, None, :, 1], position.shape)
        month = np.take_along_axis(months, position, axis=2)
        return {
            "timeline_valid": np.ascontiguousarray(valid),
            "timeline_month": month.astype(np.int64),
        }

    def _alloc_raw(
        self,
        bucket: LeanBucket,
        batch: int,
        source: str | None | object = BUCKET_SOURCE,
    ) -> dict[str, torch.Tensor]:
        src = self.source_of(bucket, source)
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

    def _alloc_side(
        self,
        bucket: LeanBucket,
        batch: int,
        source: str | None | object = BUCKET_SOURCE,
    ) -> dict[str, torch.Tensor]:
        """Pinned ``[batch, P, S, T, C]`` buffers of every side layer.

        Zeros for the layers the step's source lacks; the others are left for the
        reads to fill (every byte is written). Zeroed with numpy: ``torch.zeros`` fills
        with an OpenMP parallel region, whose threads then spin and take CPU from the
        training loop.
        """
        src = self.source_of(bucket, source)
        pin = torch.cuda.is_available()
        out = {}
        for name, (dtype, shape) in self.side_layers.items():
            out[name] = torch.empty(
                (batch, bucket.pixels, src.crop_px, *shape),
                dtype=_TORCH_DTYPES[dtype],
                pin_memory=pin,
            )
            if name not in src.side_dirs:
                out[name].numpy().fill(0)
        return out

    def _side_valid(
        self,
        bucket: LeanBucket,
        rows: np.ndarray,
        source: str | None | object = BUCKET_SOURCE,
    ) -> dict[str, np.ndarray]:
        """``[B]`` validity of the step's rows per side layer (False: source lacks it)."""
        src = self.source_of(bucket, source)
        return {
            name: (
                src.side_valid[name][rows]
                if name in src.side_valid
                else np.zeros(len(rows), dtype=bool)
            )
            for name in self.side_layers
        }

    def _row_values(
        self,
        bucket: LeanBucket,
        rows: np.ndarray,
        source: str | None | object = BUCKET_SOURCE,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """``[B, D]`` values and ``[B]`` validity of the step's rows per row layer.

        Zeros and False for the layers the step's source (``source``: the step's drawn
        source, default the bucket's) lacks.
        """
        src = self.source_of(bucket, source)
        values: dict[str, np.ndarray] = {}
        valid: dict[str, np.ndarray] = {}
        for name, (dtype, width) in self.row_layers.items():
            if name in src.row_values:
                values[name] = src.row_values[name][rows]
                valid[name] = src.row_valid[name][rows]
            else:
                values[name] = np.zeros((len(rows), width), dtype=dtype)
                valid[name] = np.zeros(len(rows), dtype=bool)
        return values, valid

    def _to_batch(
        self,
        bucket_index: int,
        raw: dict[str, torch.Tensor],
        plan: dict[str, np.ndarray],
        rows: np.ndarray,
        curriculum_progress: float | None = None,
        num_microbatches: int = 1,
        side: dict[str, torch.Tensor] | None = None,
        side_valid: dict[str, np.ndarray] | None = None,
        row: dict[str, np.ndarray] | None = None,
        row_valid: dict[str, np.ndarray] | None = None,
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
        if "timeline_valid" in plan:
            data.timeline_valid = pinned(plan["timeline_valid"], torch.bool)
            data.timeline_month = pinned(plan["timeline_month"], torch.int64)
        if side:
            assert side_valid is not None
            data.side = side
            data.side_valid = {
                name: pinned(valid, torch.bool) for name, valid in side_valid.items()
            }
        if row:
            assert row_valid is not None
            data.row = {
                name: pinned(values, _TORCH_DTYPES[values.dtype.name])
                for name, values in row.items()
            }
            data.row_valid = {
                name: pinned(valid, torch.bool) for name, valid in row_valid.items()
            }
        return LeanBatch(bucket.patch_size, data, bucket.query_patch_size)

    def _make_batch(self, step: int) -> LeanBatch:
        assert self._perm is not None
        rng = self.step_rng(step)
        bucket_index, progress = self.draw_bucket(step, rng)
        bucket = self.buckets[bucket_index]
        # Extra rows: possibly another source of the same crop width (own generator).
        source = self.step_source(bucket, step)
        # A bucket with its own (smaller) batch size takes the first rows of the step's
        # global_batch_size rows, so every step keeps its place in the epoch's order.
        # With gradient accumulation the batch holds every microbatch's rows.
        rows = self.step_rows(bucket, step, source)
        plan = self.plan(bucket, rows, rng, source)
        if self.dp_world_size > 1:
            # Every rank drew the same plan for every rank's rows: keep this rank's.
            sel = self.rank_slice(bucket)
            rows = rows[sel]
            plan = {key: value[sel] for key, value in plan.items()}
        b = len(rows)
        raw = self._alloc_raw(bucket, b, source)
        src = self.source_of(bucket, source)
        assert src.sample_indices is not None
        stored_rows = src.sample_indices[rows]
        mt_index = {m: i for i, m in enumerate(src.multitemporal)}
        st_index = {m: i for i, m in enumerate(src.static)}
        arrays = {name: raw[name].numpy() for name in raw}
        side = self._alloc_side(bucket, b, source) if self.side_layers else {}
        # The source's side layers are read like its maps (the others stay zero).
        side_arrays = {
            name: tensor.numpy()
            for name, tensor in side.items()
            if name in src.side_dirs
        }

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
            for name, array in side_arrays.items():
                src.read_lines(
                    name, int(stored_rows[i]), int(plan["start_h"][i]), array[i]
                )

        list(self._executor().map(fill, range(b)))
        row, row_valid = (
            self._row_values(bucket, rows, source) if self.row_layers else ({}, {})
        )
        batch = self._to_batch(
            bucket_index,
            raw,
            plan,
            stored_rows,
            progress,
            self.grad_accum_steps,
            side=side,
            side_valid=self._side_valid(bucket, rows, source) if side else None,
            row=row,
            row_valid=row_valid,
        )
        if source != bucket.source:
            batch.data.extra_rows = source
        if self.row_sampler is not None and source is None:
            batch.data.crop_frac, batch.data.crop_rows = self.row_sampler.batch_stats(
                rows
            )
            batch.data.row_stat_name = self.row_sampler.stat_name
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
        if self.timeline_inputs:
            shape = (b, len(src.multitemporal), MAX_SEQUENCE_LENGTH)
            plan["timeline_valid"] = np.ones(shape, dtype=bool)
            plan["timeline_month"] = np.broadcast_to(
                np.arange(MAX_SEQUENCE_LENGTH) % 12, shape
            ).astype(np.int64)
        side = self._alloc_side(bucket, b) if self.side_layers else {}
        for tensor in side.values():
            # Random bit flags, every row valid (drawn after everything above, so the
            # other values are those without side layers).
            arr = tensor.numpy()
            size = min(arr.size, 1 << 16) if self.fast_mock_batches else arr.shape
            values = rng.integers(0, 256, size=size)
            if self.fast_mock_batches:
                arr.reshape(-1)[...] = np.resize(values, arr.size)
            else:
                arr[...] = values
        row: dict[str, np.ndarray] = {}
        for name, (dtype, width) in self.row_layers.items():
            # Random values, every row valid (drawn after everything above, so the
            # other values are those without row layers).
            if np.dtype(dtype).kind == "f":
                row[name] = rng.normal(0, 1, size=(b, width)).astype(dtype)
            else:
                row[name] = rng.integers(0, 32, size=(b, width)).astype(dtype)
        return self._to_batch(
            bucket_index,
            raw,
            plan,
            np.zeros(b, dtype=np.int64),
            side=side,
            side_valid={name: np.ones(b, dtype=bool) for name in side},
            row=row,
            row_valid={name: np.ones(b, dtype=bool) for name in row},
        )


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
            cropland rows), ``rarecrop`` / ``rarecrop<k>`` (rows with rare fine crop
            classes up to k times as often, default 4). None (default) or ``"none"``:
            the original uniform order, no statistics read.
        row_stats_path: The set's per-row statistics
            (``scripts/fast_recipe/compact_row_stats.py``). None:
            ``<compact_dir>/stats/row_stats.npz``.
        crop_threshold: A row with ``crop_frac >= crop_threshold`` is a cropland row.
        rare_stats_path: The set's per-row rare-crop scores for ``rarecrop``
            (``scripts/fast_recipe/compact_rarecrop_stats.py``). None:
            ``<compact_dir>/stats/rarecrop_stats.npz``.
        rare_saturation: ``rarecrop``: the rare-crop score that earns the full k
            draws (:func:`~olmoearth_pretrain.data.row_weights.rare_repeats`).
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
        local_io_threads: Threads reading crops once every read is local (sources with
            ``local_cache_dir``; see :class:`LeanDataLoader`). None: ``num_io_threads``
            throughout.
        timeline_inputs: Also give every batch each stored slot's validity and
            calendar month (``LeanRawBatch.timeline_valid`` / ``timeline_month``), for
            targets computed from the whole stored timeline (the lean module's
            phenology target, ``FR_PHENO_TARGET``). False (default): the batches as
            before the option existed.
        extra_rows: Extra rows (changes training; default None: off; recipes:
            ``FR_LEAN_EXTRA_ROWS``): ``{extra source name: f}``, each a source of
            ``extra_sources`` that no bucket names; with probability ``f`` a step whose
            bucket reads a source of that crop width reads its rows from it instead
            (same bucket and graph; see :class:`LeanDataLoader`).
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
    local_io_threads: int | None = None
    rare_stats_path: str | None = None
    rare_saturation: float = DEFAULT_RARE_SATURATION
    timeline_inputs: bool = False
    extra_rows: dict[str, float] | None = None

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
            fs_local_rank=get_fs_local_rank(),
            curriculum=get_curriculum(self.curriculum),
            curriculum_steps=self.curriculum_steps,
            extra_sources=extra_sources,
            row_weights=self.row_weights,
            row_stats_path=self.row_stats_path,
            crop_threshold=self.crop_threshold,
            grad_accum_steps=self.grad_accum_steps,
            fast_mock_batches=self.fast_mock_batches,
            local_io_threads=self.local_io_threads,
            rare_stats_path=self.rare_stats_path,
            rare_saturation=self.rare_saturation,
            timeline_inputs=self.timeline_inputs,
            extra_rows=self.extra_rows,
        )
