"""Unit tests for scripts/tools/build_tessera_v2_precomputed.py (pure logic, no model)."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.precomputed import (
    PrecomputedModality,
    PrecomputedModalityConfig,
)

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "tools"
    / "build_tessera_v2_precomputed.py"
)


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    """The builder script as a module."""
    spec = importlib.util.spec_from_file_location("build_tessera_v2", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_captures(path: Path) -> str:
    """Two windows (samples 0-3: asc, desc, asc; samples 8-11: one desc), window 4-7 failed."""
    np.savez(
        path,
        first_id=np.array([0, 8]),
        offsets=np.array([0, 3, 4]),
        orbit=np.array([0, 1, 0, 1], np.int8),
        fetch_failed_first_id=np.array([4]),
    )
    return str(path)


def test_s1_captures(builder: ModuleType, tmp_path: Path) -> None:
    """Orbit lookup by sample id, and failed windows."""
    captures = builder.S1Captures(write_captures(tmp_path / "caps.npz"))
    assert captures.orbits(2).tolist() == [0, 1, 0]
    assert captures.orbits(11).tolist() == [1]
    assert captures.orbits(5).tolist() == []
    assert captures.fetch_failed(6) and not captures.fetch_failed(2)


def test_split_by_orbit(builder: ModuleType) -> None:
    """Captures go to the ascending or descending input in time order."""
    s1 = np.arange(3)[:, None, None, None] * np.ones((3, 2, 2, 2), np.float32)
    out = builder.split_by_orbit(
        s1, np.array([10.0, 20.0, 30.0]), np.array([0, 1, 0], np.int8)
    )
    assert out["s1_asc_doys"].tolist() == [10.0, 30.0]
    assert out["s1_asc_bands"][:, 0, 0, 0].tolist() == [0.0, 2.0]
    assert out["s1_desc_doys"].tolist() == [20.0]
    with pytest.raises(ValueError):
        builder.split_by_orbit(s1, np.array([1.0, 2.0, 3.0]), np.array([0], np.int8))


def test_int8_row_round_trip(builder: ModuleType, tmp_path: Path) -> None:
    """An int8 row reads back through PrecomputedModality at scale 1/32."""
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(128, 128, 128)).astype(np.float32)
    unobserved = np.zeros((128, 128), bool)
    unobserved[0, :5] = True
    row = np.frombuffer(builder.encode_row(emb, unobserved, "int8"), np.int8)
    store = tmp_path / "store"
    store.mkdir()
    np.save(store / "idx.npy", np.array([7]))
    np.save(store / "values.npy", row.reshape(1, 128, 128, 128))
    cfg = PrecomputedModalityConfig(
        path=str(store), scale=1 / builder.INT8_SCALE, nodata=builder.INT8_NODATA
    )
    got = PrecomputedModality("tessera_v2", cfg).get(7, 128, 128)
    assert got is not None
    assert np.all(got[0, :5] == MISSING_VALUE)
    ok = ~unobserved
    clipped = np.clip(emb, -127 / 32, 127 / 32)
    assert np.abs(got[:, :, 0][ok] - clipped[ok]).max() <= 0.5 / 32 + 1e-6
    empty = np.frombuffer(builder.empty_row("int8"), np.int8)
    assert np.all(empty == builder.INT8_NODATA)


def write_h5(path: Path, **arrays: np.ndarray) -> None:
    """One sample H5 with the given datasets."""
    with h5py.File(path, "w") as f:
        for k, v in arrays.items():
            f.create_dataset(k, data=v)


def test_read_inputs(builder: ModuleType, tmp_path: Path) -> None:
    """S2 reorder + SCL mask, S1 dB -> units split by orbit, failed fetch -> None."""
    s2_dir, s1_dir = tmp_path / "s2", tmp_path / "s1"
    s2_dir.mkdir()
    s1_dir.mkdir()
    ts = np.array([[1, 0, 2021], [11, 0, 2021], [21, 0, 2021]])
    s2 = (
        np.ones((4, 4, 3, 12), np.uint16)
        * np.arange(12, dtype=np.uint16)[None, None, None]
    )
    scl = np.full((4, 4, 3, 1), 4, np.uint8)
    scl[:, :, 1] = 9  # cloud
    for sid in (2, 6):
        write_h5(
            s2_dir / f"sample_{sid}.h5",
            sentinel2_l2a=s2,
            sentinel2_scl=scl,
            timestamps_sentinel2_l2a=ts,
            timestamps_sentinel2_scl=ts,
        )
    write_h5(
        s1_dir / "sample_2.h5",
        sentinel1=np.full((4, 4, 3, 2), -10.0, np.float16),
        timestamps_sentinel1=ts,
    )
    captures = builder.S1Captures(write_captures(tmp_path / "caps.npz"))
    inp = builder.read_inputs(2, str(s2_dir), str(s1_dir), captures)
    assert inp is not None
    assert inp["s2_bands"].shape == (3, 4, 4, 10)
    assert inp["s2_bands"][0, 0, 0].tolist() == [
        float(i) for i in builder.S2_TO_TESSERA
    ]
    assert inp["s2_masks"][:, 0, 0].tolist() == [1, 0, 1]
    assert inp["s2_doys"].tolist() == [1.0, 11.0, 21.0]
    assert inp["s1_asc_doys"].tolist() == [1.0, 21.0]
    assert inp["s1_desc_doys"].tolist() == [11.0]
    assert np.all(inp["s1_asc_bands"] == (2 * -10.0 + 50) * 200)
    assert builder.read_inputs(6, str(s2_dir), str(s1_dir), captures) is None
    assert builder.read_inputs(3, str(s2_dir), str(s1_dir), captures) is None


def init_args(tmp_path: Path, out: Path) -> argparse.Namespace:
    """Arguments for init with a 5-sample id map (samples 1 and 3 unmapped)."""
    id_map = tmp_path / "id_map.npy"
    np.save(id_map, np.array([7, -1, 2, -1, 4]))
    return argparse.Namespace(
        out_dir=str(out),
        id_map=str(id_map),
        s2_dir="s2",
        s1_dir="s1",
        s1_captures="captures.npz",
        ckpt="student.pt",
        dtype="int8",
    )


def test_init_writes_store_and_inputs(builder: ModuleType, tmp_path: Path) -> None:
    """Init writes the sorted index, an empty values file and the inputs run reads."""
    out = tmp_path / "store"
    args = init_args(tmp_path, out)
    builder.cmd_init(args)
    assert np.load(out / "idx.npy").tolist() == [2, 4, 7]
    values = np.load(out / "values.npy", mmap_mode="r")
    assert values.shape == (3, *builder.SHAPE) and values.dtype == np.int8
    inputs = json.loads((out / "build.json").read_text())
    assert inputs == {k: getattr(args, k) for k in builder.INPUT_ARGS}


@pytest.mark.parametrize(
    "existing", ["idx.npy", "values.npy", "build.json", ".progress"]
)
def test_init_refuses_existing_store(
    builder: ModuleType, tmp_path: Path, existing: str
) -> None:
    """Init never overwrites any part of a store, so run cannot skip stale chunks."""
    out = tmp_path / "store"
    out.mkdir()
    (out / existing).touch()
    with pytest.raises(FileExistsError):
        builder.cmd_init(init_args(tmp_path, out))
    assert (out / existing).stat().st_size == 0


def test_init_needs_all_inputs(builder: ModuleType, tmp_path: Path) -> None:
    """Init fails before writing anything if an input argument is missing."""
    out = tmp_path / "store"
    args = init_args(tmp_path, out)
    args.ckpt = None
    with pytest.raises(ValueError, match="--ckpt"):
        builder.cmd_init(args)
    assert not out.exists()
