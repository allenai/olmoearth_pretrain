"""Unit tests for the node-local H5 cache (_LocalFileCache / local_cache_dir)."""

import os
import shutil
from collections import namedtuple
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from upath import UPath

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import (
    OlmoEarthDataset,
    OlmoEarthDatasetConfig,
    _LocalFileCache,
)
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _write_sample(path: Path, seed: int = 0) -> None:
    """Write a tiny sample H5 file in the layout OlmoEarthDataset reads."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset(
            Modality.SENTINEL2_L2A.name,
            data=rng.random((4, 4, 3, 12), dtype=np.float32),
        )
        f.create_dataset("timestamps", data=np.array([[1, 1, 2020]] * 3))
        group = f.create_group(ConvertToH5py.missing_timesteps_mask_group_name)
        group.create_dataset(
            Modality.SENTINEL2_L2A.name, data=np.array([True, False, True])
        )


def _cache_files(cache_dir: Path) -> list[Path]:
    return sorted(p for p in cache_dir.rglob("*") if p.is_file())


@pytest.fixture
def source_file(tmp_path: Path) -> UPath:
    """A sample H5 file in a fake 'remote' directory."""
    path = tmp_path / "remote" / "h5" / "sample_0.h5"
    _write_sample(path)
    return UPath(path)


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    """The local cache directory (not created yet)."""
    return tmp_path / "local_cache"


class TestLocalFileCache:
    """Tests for the _LocalFileCache helper."""

    def test_miss_copies_then_hit_reuses(
        self, source_file: UPath, cache_dir: Path
    ) -> None:
        """First get copies the file locally; later gets reuse it without copying."""
        cache = _LocalFileCache(cache_dir, min_free_gb=0)
        source_reads: list[int] = []

        path, is_local = cache.get(source_file, lambda: source_reads.append(1))
        assert is_local
        assert Path(str(path)) == Path(cache.local_path_for(source_file))
        assert str(path).startswith(str(cache_dir))
        assert Path(str(path)).read_bytes() == Path(str(source_file)).read_bytes()
        assert (cache.hits, cache.misses) == (0, 1)
        assert source_reads == [1]

        # Remove the source: a hit must not touch it.
        os.remove(str(source_file))
        path2, is_local2 = cache.get(source_file, lambda: source_reads.append(1))
        assert is_local2
        assert path2 == path
        assert (cache.hits, cache.misses) == (1, 1)
        assert source_reads == [1]

    def test_source_read_only_once(
        self, source_file: UPath, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A miss opens the source exactly once (copy, then read the local copy)."""
        cache = _LocalFileCache(cache_dir, min_free_gb=0)
        opened: list[str] = []
        orig_open = type(source_file).open

        def counting_open(self: UPath, *args: Any, **kwargs: Any) -> Any:
            opened.append(str(self))
            return orig_open(self, *args, **kwargs)

        monkeypatch.setattr(type(source_file), "open", counting_open)
        cache.get(source_file)
        cache.get(source_file)
        assert opened.count(str(source_file)) == 1

    def test_no_tmp_files_left(self, tmp_path: Path, cache_dir: Path) -> None:
        """Successful copies leave only the final files, no temp files."""
        cache = _LocalFileCache(cache_dir, min_free_gb=0)
        for i in range(5):
            src = tmp_path / "remote" / f"sample_{i}.h5"
            _write_sample(src, seed=i)
            cache.get(UPath(src))
        files = _cache_files(cache_dir)
        assert [p.name for p in files] == [f"sample_{i}.h5" for i in range(5)]
        assert not any(".tmp." in p.name for p in files)

    def test_same_name_different_dirs_do_not_collide(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        """Files with the same name in different source dirs get distinct paths."""
        src_a = tmp_path / "a" / "sample_0.h5"
        src_b = tmp_path / "b" / "sample_0.h5"
        _write_sample(src_a, seed=1)
        _write_sample(src_b, seed=2)
        cache = _LocalFileCache(cache_dir, min_free_gb=0)
        path_a, _ = cache.get(UPath(src_a))
        path_b, _ = cache.get(UPath(src_b))
        assert path_a != path_b
        assert Path(str(path_a)).read_bytes() == src_a.read_bytes()
        assert Path(str(path_b)).read_bytes() == src_b.read_bytes()

    def test_disk_reserve_fallback(
        self,
        source_file: UPath,
        cache_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When free space is below the reserve, the source path is returned."""
        monkeypatch.setattr(
            shutil, "disk_usage", lambda path: _DiskUsage(10**12, 10**12, 10**9)
        )
        cache = _LocalFileCache(cache_dir, min_free_gb=200.0)
        path, is_local = cache.get(source_file)
        assert not is_local
        assert path == source_file
        assert cache.skipped_full == 1
        assert _cache_files(cache_dir) == []

    def test_disk_reserve_accounts_for_copied_bytes(
        self,
        tmp_path: Path,
        cache_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Between statvfs checks, bytes copied by this process count against free space."""
        src0 = tmp_path / "remote" / "sample_0.h5"
        src1 = tmp_path / "remote" / "sample_1.h5"
        _write_sample(src0, seed=0)
        _write_sample(src1, seed=1)
        size = src0.stat().st_size
        reserve = 10**9
        # Room for exactly one file above the reserve, as of the cached reading.
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda path: _DiskUsage(10**12, 0, reserve + size + size // 2),
        )
        cache = _LocalFileCache(
            cache_dir, min_free_gb=reserve / 1024**3, disk_check_interval_s=3600
        )
        _, first_local = cache.get(UPath(src0))
        _, second_local = cache.get(UPath(src1))
        assert first_local
        assert not second_local
        assert cache.skipped_full == 1

    def test_copy_failure_fallback(
        self,
        source_file: UPath,
        cache_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A failing copy falls back to the source, cleans up, and warns rate-limited."""

        def failing_copy(src: Any, dst: Any, length: int = 0) -> None:
            dst.write(b"partial")
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(shutil, "copyfileobj", failing_copy)
        cache = _LocalFileCache(cache_dir, min_free_gb=0)
        with caplog.at_level("WARNING"):
            for _ in range(3):
                path, is_local = cache.get(source_file)
                assert not is_local
                assert path == source_file
        assert cache.failures == 3
        assert _cache_files(cache_dir) == []
        warnings = [r for r in caplog.records if "failed to cache" in r.getMessage()]
        assert len(warnings) == 1

    def test_unwritable_cache_dir_fallback(
        self, source_file: UPath, tmp_path: Path
    ) -> None:
        """If the cache dir cannot be created, reads fall back to the source."""
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("x")
        cache = _LocalFileCache(blocker / "cache", min_free_gb=0)
        path, is_local = cache.get(source_file)
        assert not is_local
        assert path == source_file

    def test_concurrent_writer_replaced_file(
        self, source_file: UPath, cache_dir: Path
    ) -> None:
        """Two caches (e.g. two workers) copying the same file both succeed."""
        cache_a = _LocalFileCache(cache_dir, min_free_gb=0)
        cache_b = _LocalFileCache(cache_dir, min_free_gb=0)
        local = Path(cache_a.local_path_for(source_file))
        # Simulate b copying concurrently by forcing a miss for both.
        cache_a.get(source_file)
        local.unlink()
        cache_b.get(source_file)
        cache_a._copy(source_file, str(local))
        assert local.read_bytes() == Path(str(source_file)).read_bytes()
        assert [p.name for p in _cache_files(cache_dir)] == ["sample_0.h5"]

    def test_rejects_remote_cache_dir(self) -> None:
        """The cache dir must be a local path."""
        with pytest.raises(ValueError):
            _LocalFileCache("gs://bucket/cache")

    def test_process_state_reset_on_new_pid(
        self,
        source_file: UPath,
        cache_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Counters are per process: a different pid re-initializes them."""
        cache = _LocalFileCache(cache_dir, min_free_gb=0)
        cache.get(source_file)
        assert cache.misses == 1
        monkeypatch.setattr(os, "getpid", lambda: -12345)
        cache.get(source_file)
        assert (cache.hits, cache.misses) == (1, 0)


class TestDatasetLocalCache:
    """Tests for OlmoEarthDataset with local_cache_dir."""

    @staticmethod
    def _make_dataset(h5py_dir: Path, **kwargs: Any) -> OlmoEarthDataset:
        return OlmoEarthDataset(
            h5py_dir=UPath(h5py_dir),
            training_modalities=[Modality.SENTINEL2_L2A.name],
            dtype=np.float32,
            **kwargs,
        )

    @staticmethod
    def _assert_same(a: tuple[dict, dict], b: tuple[dict, dict]) -> None:
        for da, db in zip(a, b):
            assert da.keys() == db.keys()
            for k in da:
                np.testing.assert_array_equal(da[k], db[k])

    def test_read_h5_file_matches_uncached(
        self, source_file: UPath, cache_dir: Path
    ) -> None:
        """Reads through the cache return the same data as direct reads."""
        h5py_dir = Path(str(source_file.parent))
        direct = self._make_dataset(h5py_dir)
        cached = self._make_dataset(h5py_dir, local_cache_dir=str(cache_dir))
        assert direct._local_cache is None

        expected = direct.read_h5_file(source_file)
        self._assert_same(cached.read_h5_file(source_file), expected)  # miss
        self._assert_same(cached.read_h5_file(source_file), expected)  # hit
        assert cached._local_cache is not None
        assert (cached._local_cache.hits, cached._local_cache.misses) == (1, 1)
        # Uncached dataset leaves the cache dir alone.
        assert [p.name for p in _cache_files(cache_dir)] == ["sample_0.h5"]

    def test_corrupt_cached_copy_falls_back(
        self, source_file: UPath, cache_dir: Path
    ) -> None:
        """A corrupt cached copy is removed and the source is read instead."""
        h5py_dir = Path(str(source_file.parent))
        direct = self._make_dataset(h5py_dir)
        cached = self._make_dataset(h5py_dir, local_cache_dir=str(cache_dir))
        cached.read_h5_file(source_file)
        assert cached._local_cache is not None
        local = Path(cached._local_cache.local_path_for(source_file))
        local.write_bytes(b"not an h5 file")
        self._assert_same(
            cached.read_h5_file(source_file), direct.read_h5_file(source_file)
        )
        assert not local.exists()

    def test_config_passes_through(self, tmp_path: Path, cache_dir: Path) -> None:
        """OlmoEarthDatasetConfig builds a dataset with the local cache settings."""
        h5py_dir = tmp_path / "h5"
        h5py_dir.mkdir()
        config = OlmoEarthDatasetConfig(
            h5py_dir=str(h5py_dir),
            training_modalities=[Modality.SENTINEL2_L2A.name],
            local_cache_dir=str(cache_dir),
            local_cache_min_free_gb=12.5,
        )
        dataset = config.build()
        assert dataset._local_cache is not None
        assert dataset._local_cache.cache_dir == str(cache_dir)
        assert dataset._local_cache.min_free_bytes == int(12.5 * 1024**3)

        default = OlmoEarthDatasetConfig(
            h5py_dir=str(h5py_dir),
            training_modalities=[Modality.SENTINEL2_L2A.name],
        ).build()
        assert default._local_cache is None

    def test_cache_dir_and_local_cache_dir_exclusive(
        self, tmp_path: Path, cache_dir: Path
    ) -> None:
        """Setting both cache_dir and local_cache_dir is an error."""
        h5py_dir = tmp_path / "h5"
        h5py_dir.mkdir()
        with pytest.raises(ValueError):
            self._make_dataset(
                h5py_dir,
                cache_dir=UPath(tmp_path / "other"),
                local_cache_dir=str(cache_dir),
            )
