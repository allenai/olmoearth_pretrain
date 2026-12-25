"""The lean loader's local-disk copy of a compact set (``local_cache_dir``), on the CPU.

The copy changes only where a read's bytes come from, never which bytes a batch holds:
batches are pinned to the digests of the loader without it (``GOLDEN`` of
``test_lean_startup``), before, during and after the copy, and when parts of it fail.
"""

import errno
import hashlib
import itertools
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from olmoearth_pretrain.data import lean_loader
from olmoearth_pretrain.data.lean_loader import (
    CompactSource,
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
    _CachedFile,
    _LocalCopy,
)
from olmoearth_pretrain.train.lean.buckets import WIDE_SOURCE, LeanBucket
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
    write_compact_set,
)
from tests.unit.train.test_lean_startup import (
    GOLDEN,
    GOLDEN_MOCKS,
    NUM_SAMPLES,
    batch_digests,
    build_loader,
    mock_digest,
)

# 4 KiB chunks: the fixture's files are 3 KB - 0.9 MB, so most span many chunks and a
# crop read spans several (a map file is one chunk with an unaligned end).
CHUNK_MIB = 4096 / 2**20


def cached_source(
    compact_dir: Path,  # noqa: F811
    cache_dir: Path,
    num_samples: int | None = NUM_SAMPLES,
    threads: int = 3,
    **kwargs: Any,
) -> CompactSource:
    """A pread source of the fixture set with a local copy in ``cache_dir``."""
    return CompactSourceConfig(
        compact_dir=str(compact_dir),
        training_modalities=MODALITIES,
        num_samples=num_samples,
        local_cache_dir=str(cache_dir),
        local_cache_threads=threads,
        local_cache_chunk_mib=CHUNK_MIB,
        **kwargs,
    ).build()


def copy_of(source: CompactSource) -> _LocalCopy:
    """The source's local copy."""
    copy = source._local
    assert copy is not None
    return copy


def assert_copy_matches_set(source: CompactSource) -> None:
    """Every byte a read can take from the copy is the set file's byte."""
    copy = copy_of(source)
    for name, f in copy.files.items():
        if f.failed or f.skipped:
            continue
        expected = np.fromfile(source.path_of(name), dtype=np.uint8)[: f.nbytes]
        got = np.empty(f.nbytes, dtype=np.uint8)
        for k in np.flatnonzero(f.ready):
            a, b = k * f.chunk_bytes, min((k + 1) * f.chunk_bytes, f.nbytes)
            copy.read(f, got[a:b], a)
            np.testing.assert_array_equal(got[a:b], expected[a:b], err_msg=name)


def test_batches_are_the_same_with_the_local_copy(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """While and after copying: the batches and mocks of the loader without a copy."""
    source = cached_source(compact_dir, tmp_path / "cache")
    loader = build_loader(source)
    try:
        assert source.local_cache
        assert batch_digests(loader) == GOLDEN
        assert mock_digest(loader) == GOLDEN_MOCKS
        assert source.wait_local_cache(timeout=60)
        copy = copy_of(source)
        assert copy.fraction == 1.0 and source.local_cache_fraction() == 1.0
        assert loader.local_cache_fraction() == 1.0
        assert not copy.errors
        # Unnamed copies: nothing is left in the directory.
        assert os.listdir(tmp_path / "cache") == []
        # The used rows only (the fixture has 48, 40 are used), whole 4 KiB blocks.
        s2 = copy.files["sentinel2_l2a"]
        offset = source._layout["sentinel2_l2a"][0]
        assert s2.nbytes == lean_loader._align_up(
            offset + NUM_SAMPLES * source.row_bytes("sentinel2_l2a")
        )
        assert_copy_matches_set(source)
        set_reads = copy.set_reads
        assert batch_digests(loader) == GOLDEN
        assert copy.set_reads == set_reads and copy.local_reads > 0
    finally:
        source.close()


def test_whole_files_with_unaligned_ends(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Every row: each file is copied to its (unaligned) end; same batches as pread."""
    plain = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    expected = batch_digests(build_loader(plain))
    plain.close()
    source = cached_source(compact_dir, tmp_path, num_samples=None)
    loader = build_loader(source)
    try:
        assert source.wait_local_cache(timeout=60)
        for name, f in copy_of(source).files.items():
            assert f.nbytes == os.path.getsize(source.path_of(name))
        assert any(f.nbytes % 4096 for f in copy_of(source).files.values())
        assert_copy_matches_set(source)
        assert batch_digests(loader) == expected
    finally:
        source.close()


def test_reads_switch_chunk_by_chunk_and_skip_partly_written_chunks(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-copy: copied chunks are read locally, the rest (some half written) from the set.

    The first chunks copy; then each worker writes garbage over its chunk's range and
    stalls before writing the real bytes. Batches built meanwhile must match the
    golden digests, so no read touched a chunk that was not marked ready.
    """
    gate = threading.Event()
    stalled = threading.Event()
    write_local = _LocalCopy._write_local
    order = itertools.count()
    copied_first = 150

    def slow(
        self: _LocalCopy, f: _CachedFile, view: memoryview, start: int, n: int
    ) -> None:
        if next(order) >= copied_first:
            os.pwrite(f.rw_fd, b"\xa5" * n, start)
            stalled.set()
            assert gate.wait(timeout=60)
        write_local(self, f, view, start, n)

    monkeypatch.setattr(_LocalCopy, "_write_local", slow)
    source = cached_source(compact_dir, tmp_path, threads=2)
    loader = build_loader(source)
    try:
        assert stalled.wait(timeout=60)
        copy = copy_of(source)
        assert 0.0 < copy.fraction < 1.0 and not copy.complete
        assert batch_digests(loader) == GOLDEN
        assert copy.local_reads > 0 and copy.set_reads > 0
        assert loader.local_cache_fraction() == copy.fraction
        gate.set()
        assert source.wait_local_cache(timeout=60)
        assert_copy_matches_set(source)
        set_reads = copy.set_reads
        assert batch_digests(loader) == GOLDEN
        assert copy.set_reads == set_reads
    finally:
        gate.set()
        source.close()


def test_buffered_copy_where_o_direct_is_unsupported(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without O_DIRECT on the local disk: buffered writes and reads, same bytes."""
    create = _LocalCopy._create

    def no_direct(self: _LocalCopy, f: _CachedFile, path: str) -> None:
        create(self, f, path)
        f.direct_write = f.direct_read = False

    monkeypatch.setattr(_LocalCopy, "_create", no_direct)
    source = cached_source(compact_dir, tmp_path)
    loader = build_loader(source)
    try:
        assert source.wait_local_cache(timeout=60)
        assert_copy_matches_set(source)
        assert batch_digests(loader) == GOLDEN
        assert copy_of(source).set_reads == 0
    finally:
        source.close()


def test_failed_writes_leave_the_file_on_the_set(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write error drops that file's copy; its reads stay on the set."""
    write_local = _LocalCopy._write_local
    calls = itertools.count()

    def broken(
        self: _LocalCopy, f: _CachedFile, view: memoryview, start: int, n: int
    ) -> None:
        # Sentinel-1's fourth chunk fails (after some of its chunks were copied).
        if f.name == "sentinel1" and next(calls) >= 3:
            raise OSError(errno.EIO, "disk error")
        write_local(self, f, view, start, n)

    monkeypatch.setattr(_LocalCopy, "_write_local", broken)
    source = cached_source(compact_dir, tmp_path)
    loader = build_loader(source)
    try:
        assert not source.wait_local_cache(timeout=60)
        copy = copy_of(source)
        s1 = copy.files["sentinel1"]
        assert s1.failed and not s1.complete and copy.errors
        assert all(f.complete for n, f in copy.files.items() if n != "sentinel1")
        assert copy.bytes_ready == sum(
            f.nbytes for n, f in copy.files.items() if n != "sentinel1"
        )
        assert copy.reader("sentinel1", 128, 16) is None
        assert batch_digests(loader) == GOLDEN
        assert copy.local_reads > 0 and copy.set_reads > 0
    finally:
        source.close()


def test_failed_local_reads_go_back_to_the_set(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read error on the copy: that read and the file's later reads use the set."""
    source = cached_source(compact_dir, tmp_path)
    loader = build_loader(source)
    try:
        assert source.wait_local_cache(timeout=60)
        read = _LocalCopy.read

        def broken(
            self: _LocalCopy, f: _CachedFile, out: np.ndarray, position: int
        ) -> None:
            if f.name == "landsat":
                raise OSError(errno.EIO, "disk error")
            read(self, f, out, position)

        monkeypatch.setattr(_LocalCopy, "read", broken)
        assert batch_digests(loader) == GOLDEN
        copy = copy_of(source)
        assert copy.files["landsat"].failed and not copy.complete
        assert not source.local_cache_complete
        assert copy.fraction < 1.0 and copy.set_reads > 0
    finally:
        source.close()


def test_source_read_errors_are_retried_then_left_to_the_set(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient read error is retried; a persistent one leaves the chunk on the set."""
    monkeypatch.setattr(lean_loader.time, "sleep", lambda seconds: None)
    read_source = _LocalCopy._read_source
    attempts: dict[tuple[str, int], int] = {}
    lock = threading.Lock()

    def flaky(
        self: _LocalCopy, f: _CachedFile, view: memoryview, start: int, n: int
    ) -> None:
        key = (f.name, start // self.chunk_bytes)
        with lock:
            attempts[key] = attempts.get(key, 0) + 1
            count = attempts[key]
        if key == ("sentinel2_l2a", 7) or (key == ("landsat", 2) and count == 1):
            raise OSError(errno.EIO, "network error")
        read_source(self, f, view, start, n)

    monkeypatch.setattr(_LocalCopy, "_read_source", flaky)
    source = cached_source(compact_dir, tmp_path)
    loader = build_loader(source)
    try:
        assert not source.wait_local_cache(timeout=60)
        copy = copy_of(source)
        s2 = copy.files["sentinel2_l2a"]
        assert not s2.ready[7] and s2.ready.sum() == s2.num_chunks - 1
        assert attempts[("sentinel2_l2a", 7)] == lean_loader._LOCAL_COPY_ATTEMPTS
        assert copy.files["landsat"].complete
        assert len(copy.errors) == 1
        assert_copy_matches_set(source)
        assert batch_digests(loader) == GOLDEN
    finally:
        source.close()


def test_no_space_or_no_directory_reads_the_set(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Too little free space, or a directory that cannot be made: plain set reads."""
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    cases: list[dict[str, Any]] = [
        dict(cache_dir=tmp_path / "full", local_cache_reserve_gib=1e9),
        dict(cache_dir=blocker / "cache"),
    ]
    for kwargs in cases:
        source = cached_source(compact_dir, **kwargs)
        loader = build_loader(source)
        try:
            assert not source.wait_local_cache(timeout=60)
            assert source.local_cache_fraction() == 0.0
            assert loader.local_cache_fraction() == 0.0
            assert batch_digests(loader) == GOLDEN
            assert copy_of(source).local_reads == 0
        finally:
            source.close()
    assert os.listdir(tmp_path / "full") == []


def test_io_threads_switch_once_every_read_is_local(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """``local_io_threads`` replaces ``num_io_threads`` once the copy is complete."""
    source = cached_source(compact_dir, tmp_path)
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=6,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[LeanBucket(2, 2, 4, 1)],
        num_io_threads=3,
        prefetch_batches=2,
        local_io_threads=1,
    )
    loader = config.build(source)
    try:
        assert source.wait_local_cache(timeout=60)
        loader.reshuffle(1)
        next(iter(loader))
        assert loader.num_io_threads == 1
        assert loader._pool is not None and loader._pool._max_workers == 1
    finally:
        source.close()
    # Without a local copy nothing switches.
    plain = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    loader = config.build(plain)
    loader.reshuffle(1)
    next(iter(loader))
    assert loader.num_io_threads == 3 and loader.local_cache_fraction() is None


def digests_of(loader: LeanDataLoader, steps: int) -> list[str]:
    """Digests of the first ``steps`` batches of epoch 1."""
    loader.reshuffle(1)
    loader.batches_processed = 0
    out = []
    for batch in itertools.islice(loader, steps):
        h = hashlib.sha256(np.asarray(batch.data.rows).tobytes())
        for key, value in sorted(batch.data.tensors().items()):
            h.update(key.encode())
            h.update(value.numpy().tobytes())
        out.append(h.hexdigest()[:16])
    return out


def test_extra_source_copy(
    compact_dir: Path,  # noqa: F811
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A wide set is copied too; the loader's fraction covers both sets."""
    wide_dir = write_compact_set(
        tmp_path_factory.mktemp("compact_wide"), crop=16, rows=40, seed=5
    )
    cache = tmp_path_factory.mktemp("cache")

    def loader_for(cache_dir: Path | None) -> LeanDataLoader:
        local: dict[str, Any] = (
            dict(local_cache_dir=str(cache_dir), local_cache_chunk_mib=CHUNK_MIB)
            if cache_dir
            else {}
        )
        config = LeanDataLoaderConfig(
            work_dir="/tmp/lean_test",
            global_batch_size=4,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[1],
            seed=3,
            masking_config=masking_config(),
            buckets=[
                LeanBucket(2, 2, 4, 1),
                LeanBucket(4, 4, 3, 2, batch_fraction=0.5, source=WIDE_SOURCE),
            ],
            num_io_threads=2,
            prefetch_batches=2,
            extra_sources={
                WIDE_SOURCE: CompactSourceConfig(
                    compact_dir=str(wide_dir), training_modalities=MODALITIES, **local
                )
            },
        )
        source = CompactSourceConfig(
            compact_dir=str(compact_dir), training_modalities=MODALITIES, **local
        ).build()
        return config.build(source)

    expected = digests_of(loader_for(None), 10)
    loader = loader_for(cache)
    try:
        assert digests_of(loader, 10) == expected
        for src in loader.sources():
            assert src.wait_local_cache(timeout=60)
        assert loader.local_cache_fraction() == 1.0
        assert loader._reads_local()
        assert digests_of(loader, 10) == expected
    finally:
        for src in loader.sources():
            src.close()


def test_recipe_local_cache_settings_from_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Off by default; FR_LEAN_LOCAL_CACHE turns it on for pread sets."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
    import lean_bench
    import lean_common as lc

    for var in (
        "FR_LEAN_LOCAL_CACHE",
        "FR_LEAN_LOCAL_CACHE_THREADS",
        "FR_LEAN_LOCAL_CACHE_CHUNK_MIB",
        "FR_LEAN_LOCAL_CACHE_RESERVE_GIB",
        "FR_LEAN_LOCAL_IO_THREADS",
        "FR_LEAN_BUCKETS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FR_LEAN_RAM_ROWS", "0")
    common = lean_bench.common_components("lean_test")
    config = lc.build_dataset_config(common)
    assert config.local_cache_dir is None
    assert lc.build_dataloader_config(common, 8).local_io_threads is None
    monkeypatch.setenv("FR_LEAN_LOCAL_CACHE", str(tmp_path))
    config = lc.build_dataset_config(common)
    assert config.local_cache_dir == str(tmp_path) and not config.in_memory
    assert config.local_cache_threads == 32 and config.local_cache_chunk_mib == 16
    assert config.local_cache_reserve_gib is None
    assert lc.build_dataloader_config(common, 8).local_io_threads == 32
    monkeypatch.setenv("FR_LEAN_LOCAL_CACHE_THREADS", "8")
    monkeypatch.setenv("FR_LEAN_LOCAL_CACHE_CHUNK_MIB", "64")
    monkeypatch.setenv("FR_LEAN_LOCAL_CACHE_RESERVE_GIB", "500")
    monkeypatch.setenv("FR_LEAN_LOCAL_IO_THREADS", "0")
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide")
    config = lc.build_dataset_config(common)
    assert config.local_cache_threads == 8 and config.local_cache_chunk_mib == 64
    assert config.local_cache_reserve_gib == 500
    loader_config = lc.build_dataloader_config(common, 8)
    assert loader_config.local_io_threads is None
    assert loader_config.extra_sources is not None
    assert loader_config.extra_sources[WIDE_SOURCE].local_cache_dir == str(tmp_path)
