"""Startup paths of the lean loader: background / O_DIRECT RAM loads, index reads, mocks.

Every option here changes only when and how bytes reach RAM, never which bytes a batch
holds, so the batches are pinned to digests computed with the loader as it was before
these options existed (same fixture set, seed and buckets).
"""

import errno
import hashlib
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.lean_loader import (
    CompactSource,
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
    _ram_array,
    _RamLoad,
    _read_npy_prefix,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
)

BUCKETS = [
    LeanBucket(2, 2, 4, 1),
    LeanBucket(1, 4, 6, 1, weight=2.0),
    LeanBucket(4, 2, 3, 4, batch_size=3),
]
NUM_SAMPLES = 40
# (epoch, bucket index, digest of rows + every tensor) of the first 12 batches (two
# epochs of 6 x 6 of the 40 rows), from the loader before background / O_DIRECT loads,
# the preadv index reads and mock prefetching existed (commit 2070b4efd; pread and RAM
# gave the same digests).
GOLDEN = [
    (1, 0, "dbe33c7db63d90f0"),
    (1, 1, "9d1be87746ba477f"),
    (1, 2, "ef63a20bad014826"),
    (1, 0, "f7c7146827fb8e82"),
    (1, 2, "7843a5f306ef9dca"),
    (1, 0, "f892b1f9dd084e3b"),
    (2, 0, "e4a43946dc1cd73c"),
    (2, 0, "8bb16534098c206f"),
    (2, 0, "c9bde36f941c36f8"),
    (2, 1, "200b017688111c61"),
    (2, 0, "0c420c84dff40abe"),
    (2, 1, "a7e405a1e7d86fe2"),
]
GOLDEN_MOCKS = "5f24ab4484d9e648"


def build_loader(source: CompactSource, io_threads: int = 2) -> LeanDataLoader:
    """The digest loader (seed 3, batch 6, three buckets) over a source."""
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=6,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=BUCKETS,
        num_io_threads=io_threads,
        prefetch_batches=2,
    )
    return config.build(source)


def batch_digests(loader: LeanDataLoader) -> list[tuple[int, int, str]]:
    """Digests of every batch of epochs 1 and 2."""
    out = []
    for epoch in (1, 2):
        loader.reshuffle(epoch)
        loader.batches_processed = 0
        for batch in loader:
            h = hashlib.sha256()
            h.update(np.asarray(batch.data.rows).tobytes())
            for key, value in sorted(batch.data.tensors().items()):
                h.update(key.encode())
                h.update(str(tuple(value.shape)).encode())
                h.update(value.numpy().tobytes())
            out.append((epoch, batch.data.bucket_index, h.hexdigest()[:16]))
    return out


def mock_digest(loader: LeanDataLoader) -> str:
    """Digest of every bucket's mock batch."""
    h = hashlib.sha256()
    for i in range(len(loader.buckets)):
        for _, value in sorted(loader.get_mock_batch(i).data.tensors().items()):
            h.update(value.numpy().tobytes())
    return h.hexdigest()[:16]


def stored_rows(compact_dir: Path, name: str, rows: int) -> np.ndarray:  # noqa: F811
    """The first stored rows of a modality, read by numpy."""
    return np.array(np.load(compact_dir / f"{name}.npy", mmap_mode="r")[:rows])


SOURCE_OPTIONS: dict[str, dict[str, Any]] = {
    "pread": dict(in_memory=False),
    "ram": dict(in_memory=True),
    "ram_direct": dict(in_memory=True, direct_io=True, load_chunk_mib=0.01),
    "background": dict(in_memory=True, background_load=True, load_threads=3),
    "background_direct": dict(
        in_memory=True,
        background_load=True,
        direct_io=True,
        load_threads=4,
        load_chunk_mib=0.004,
    ),
}


@pytest.mark.parametrize("mode", list(SOURCE_OPTIONS))
def test_batches_match_the_original_loader(
    compact_dir: Path,  # noqa: F811
    mode: str,
) -> None:
    """Every read path and load option yields the original loader's batches and mocks."""
    source = CompactSourceConfig(
        compact_dir=str(compact_dir),
        training_modalities=MODALITIES,
        num_samples=NUM_SAMPLES,
        **SOURCE_OPTIONS[mode],
    ).build()
    loader = build_loader(source)
    try:
        assert batch_digests(loader) == GOLDEN
        assert mock_digest(loader) == GOLDEN_MOCKS
        if source.in_memory:
            assert source.wait_loaded(timeout=60)
            assert source.ram_fraction() == 1.0 and not source.loading
    finally:
        source.close()


def test_batches_while_the_background_load_is_stalled(
    compact_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows not in RAM yet: loaded on first use, or read from the file; same batches.

    The bulk workers stall after claiming their first chunk until the batches are
    built, so reads find rows absent (the reader loads the whole row into RAM) and
    rows claimed by a stalled worker (the reader reads the crop from the file).
    """
    gate = threading.Event()
    read_into_ram = _RamLoad._read_into_ram

    def stalled(self: _RamLoad, name: str, a: int, b: int) -> None:
        if threading.current_thread().name.startswith("lean-ram-"):
            assert gate.wait(timeout=60)
        read_into_ram(self, name, a, b)

    monkeypatch.setattr(_RamLoad, "_read_into_ram", stalled)
    source = CompactSourceConfig(
        compact_dir=str(compact_dir),
        training_modalities=MODALITIES,
        num_samples=NUM_SAMPLES,
        in_memory=True,
        background_load=True,
        direct_io=True,
        load_threads=2,
        # 8 rows of the 8x8 crops per chunk of most modalities: a stalled worker holds
        # rows that the batches need.
        load_chunk_mib=0.002,
    ).build()
    loader = build_loader(source)
    try:
        assert source.loading and source.ram_fraction() < 1.0
        assert batch_digests(loader) == GOLDEN
        load = source._load
        assert load is not None
        assert load.rows_fetched > 0
        assert load.rows_bypassed > 0
        gate.set()
        assert source.wait_loaded(timeout=60)
        assert source.ram_fraction() == 1.0 and not source.loading
        for name in MODALITIES:
            np.testing.assert_array_equal(
                source._ram[name], stored_rows(compact_dir, name, NUM_SAMPLES)
            )
        # From RAM now: the same batches again.
        assert batch_digests(loader) == GOLDEN
    finally:
        gate.set()
        source.close()


def test_ram_load_without_o_direct_reads_the_same_bytes(
    compact_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An O_DIRECT read rejected with EINVAL falls back to buffered reads."""

    def rejected(self: _RamLoad, *args: Any) -> None:
        raise OSError(errno.EINVAL, "O_DIRECT rejected")

    monkeypatch.setattr(_RamLoad, "_read_direct", rejected)
    source = CompactSource(
        str(compact_dir),
        MODALITIES,
        num_samples=NUM_SAMPLES,
        in_memory=True,
        direct_io=True,
        load_threads=2,
        load_chunk_mib=0.01,
    )
    source.prepare()
    try:
        for name in MODALITIES:
            np.testing.assert_array_equal(
                source._ram[name], stored_rows(compact_dir, name, NUM_SAMPLES)
            )
    finally:
        source.close()


def test_synchronous_ram_load_raises_on_read_errors(
    compact_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without background_load a failed read fails prepare(), as before."""

    def broken(self: _RamLoad, name: str, a: int, b: int) -> None:
        raise OSError(errno.EIO, "broken")

    monkeypatch.setattr(_RamLoad, "_read_into_ram", broken)
    source = CompactSource(
        str(compact_dir), MODALITIES, num_samples=NUM_SAMPLES, in_memory=True
    )
    with pytest.raises(OSError, match="RAM load failed"):
        source.prepare()


def test_index_prefix_reads_match_np_load(compact_dir: Path) -> None:  # noqa: F811
    """The preadv index reads return np.load's rows (and clip like slicing)."""
    for name in CompactSource.INDEX_ARRAYS:
        path = compact_dir / "index" / f"{name}.npy"
        full = np.load(path)
        for rows in (0, 7, len(full), len(full) + 5):
            got = _read_npy_prefix(str(path), rows)
            assert got.dtype == full.dtype
            np.testing.assert_array_equal(got, full[:rows])


def test_ram_array() -> None:
    """Writable, the requested shape and dtype; zero-sized arrays work."""
    arr = _ram_array((3, 4, 5), np.dtype("uint16"))
    assert arr.shape == (3, 4, 5) and arr.dtype == np.uint16 and arr.flags.writeable
    arr[...] = 7
    assert int(arr.sum()) == 7 * 60
    assert _ram_array((0, 4), np.dtype("int8")).shape == (0, 4)


def test_prefetched_mock_batches_are_the_same(compact_dir: Path) -> None:  # noqa: F811
    """prefetch_mock_batches builds the values get_mock_batch builds by itself."""
    source = CompactSourceConfig(
        compact_dir=str(compact_dir),
        training_modalities=MODALITIES,
        num_samples=NUM_SAMPLES,
    ).build()
    prefetched = build_loader(source)
    prefetched.prefetch_mock_batches([2, 0, 1], threads=3)
    assert mock_digest(prefetched) == GOLDEN_MOCKS
    assert not prefetched._mock_futures
    plain = build_loader(source)
    for i in range(len(BUCKETS)):
        a = prefetched.get_mock_batch(i).data.tensors()
        b = plain.get_mock_batch(i).data.tensors()
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a)


def lean_module(compact_dir: Path) -> tuple[Any, LeanDataLoader]:  # noqa: F811
    """A small v1.3 model on the lean module (eager, fp32, CPU), two buckets."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("lean_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    source = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=3,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[LeanBucket(2, 2, 4, 1), LeanBucket(4, 2, 3, 4)],
        num_io_threads=2,
        prefetch_batches=2,
    )
    loader = config.build(source)
    loader.reshuffle(1)
    module = LeanLatentMIMTrainModuleConfig(
        **fields, cuda_graphs=False, graph_warmup_steps=1
    ).build(model, device=torch.device("cpu"))
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    return module, loader


@pytest.fixture
def restore_matmul_precision() -> Any:
    """Undo the float32 matmul precision the recipe imports set."""
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


def test_bucket_preparation_with_prefetched_mocks_trains_identically(
    compact_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    restore_matmul_precision: None,
) -> None:
    """prepare_all_buckets with background mock batches: same warm-ups, same training."""

    def train(prefetch: bool) -> list[torch.Tensor]:
        if not prefetch:
            monkeypatch.setattr(
                LeanDataLoader, "prefetch_mock_batches", lambda self, *a, **k: None
            )
        module, loader = lean_module(compact_dir)
        torch.manual_seed(1)
        report = module.prepare_all_buckets()
        assert set(report) == {str(b) for b in loader.buckets}
        assert all(v["mock_s"] >= 0 for v in report.values())
        batches = iter(loader)
        for _ in range(3):
            module.run_lean_step(next(batches))
            module.optim_step()
        monkeypatch.undo()
        return [p.detach().clone() for p in module.model.parameters()]

    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # deterministic CPU reductions in both runs
    try:
        with_prefetch = train(True)
        without = train(False)
    finally:
        torch.set_num_threads(threads)
    assert len(with_prefetch) == len(without)
    assert all(torch.equal(a, b) for a, b in zip(with_prefetch, without))


def test_recipe_ram_load_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Background O_DIRECT loads by default; the env restores the original load."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
    import lean_bench
    import lean_common as lc

    for var in (
        "FR_LEAN_BG_LOAD",
        "FR_LEAN_DIRECT_IO",
        "FR_LEAN_LOAD_THREADS",
        "FR_LEAN_LOAD_CHUNK_MIB",
        "FR_LEAN_RAM_ROWS",
    ):
        monkeypatch.delenv(var, raising=False)
    common = lean_bench.common_components("lean_test")
    config = lc.build_dataset_config(common)
    assert config.in_memory and config.background_load and config.direct_io
    assert config.load_threads == 64 and config.load_chunk_mib == 16
    monkeypatch.setenv("FR_LEAN_BG_LOAD", "0")
    monkeypatch.setenv("FR_LEAN_DIRECT_IO", "0")
    monkeypatch.setenv("FR_LEAN_LOAD_THREADS", "32")
    monkeypatch.setenv("FR_LEAN_LOAD_CHUNK_MIB", "0")
    config = lc.build_dataset_config(common)
    assert not config.background_load and not config.direct_io
    assert config.load_threads == 32 and config.load_chunk_mib is None
