"""Unit tests for precomputed modalities."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.precomputed import (
    PrecomputedModality,
    PrecomputedModalityConfig,
)


def write_arrays(root: Path, idx: np.ndarray, values: np.ndarray) -> str:
    """Write idx.npy and values.npy under root."""
    root.mkdir(exist_ok=True)
    np.save(root / "idx.npy", idx)
    np.save(root / "values.npy", values)
    return str(root)


@pytest.fixture
def bluetopo(tmp_path: Path) -> PrecomputedModality:
    """Depth in decimetres for samples 3 (top half labelled) and 7 (unlabelled)."""
    values = np.full((2, 4, 4), -1, dtype=np.int16)
    values[0, :2] = 25
    path = write_arrays(tmp_path / "bluetopo", np.array([3, 7]), values)
    return PrecomputedModality(
        "bluetopo", PrecomputedModalityConfig(path=path, scale=0.1, nodata=-1)
    )


def test_labelled_sample(bluetopo: PrecomputedModality) -> None:
    """Values are scaled, with MISSING_VALUE where unlabelled."""
    depth = bluetopo.get(3, 4, 4)
    assert depth is not None
    assert depth.shape == (4, 4, 1, 1)
    assert np.allclose(depth[:2], 2.5)
    assert np.all(depth[2:] == MISSING_VALUE)


def test_fill_value(bluetopo: PrecomputedModality) -> None:
    """Unlabelled pixels take fill_value when it is set."""
    bluetopo.config.fill_value = -5.0
    depth = bluetopo.get(3, 4, 4)
    assert depth is not None
    assert np.all(depth[2:] == -5.0)


def test_unlisted_sample_is_missing(bluetopo: PrecomputedModality) -> None:
    """Samples not in idx.npy have no values."""
    assert bluetopo.get(5, 4, 4) is None
    assert bluetopo.get(100, 4, 4) is None


def test_unlabelled_sample_is_missing(bluetopo: PrecomputedModality) -> None:
    """A listed sample with no labelled pixels has no values."""
    assert bluetopo.get(7, 4, 4) is None


def test_min_valid_fraction(bluetopo: PrecomputedModality) -> None:
    """Samples under min_valid_fraction labelled pixels have no values."""
    bluetopo.config.min_valid_fraction = 0.6
    assert bluetopo.get(3, 4, 4) is None


def test_multiband(tmp_path: Path) -> None:
    """[M, H, W, C] values keep their bands."""
    values = np.random.default_rng(0).random((1, 4, 4, 64), dtype=np.float32)
    path = write_arrays(tmp_path / "gse", np.array([0]), values)
    out = PrecomputedModality("gse", PrecomputedModalityConfig(path=path)).get(0, 4, 4)
    assert out is not None
    assert np.array_equal(out[:, :, 0], values[0])


def test_nan_nodata(tmp_path: Path) -> None:
    """With nodata=NaN, a pixel with any NaN channel is unlabelled."""
    values = np.ones((1, 4, 4, 128), dtype=np.float16)
    values[0, 0, 0, 5] = np.nan
    values[0, 1] = np.nan
    path = write_arrays(tmp_path / "tessera_v2", np.array([0]), values)
    config = PrecomputedModalityConfig(path=path, nodata=float("nan"))
    out = PrecomputedModality("tessera_v2", config).get(0, 4, 4)
    assert out is not None
    assert out.dtype == np.float32
    assert np.all(out[0, 0] == MISSING_VALUE)
    assert np.all(out[1] == MISSING_VALUE)
    assert np.all(out[0, 1:] == 1.0)
    assert np.all(out[2:] == 1.0)


def test_wrong_band_count(bluetopo: PrecomputedModality) -> None:
    """Values whose band count doesn't match the modality are rejected."""
    gse = PrecomputedModality("gse", bluetopo.config)
    with pytest.raises(ValueError, match="expected"):
        gse.get(3, 4, 4)


def test_multitemporal_rejected(bluetopo: PrecomputedModality) -> None:
    """Only static spatial modalities can be precomputed."""
    with pytest.raises(ValueError, match="static"):
        PrecomputedModality("sentinel1", bluetopo.config)


def test_shape_mismatch(bluetopo: PrecomputedModality) -> None:
    """Values on the wrong grid raise instead of failing later in subsetting."""
    with pytest.raises(ValueError, match="expected"):
        bluetopo.get(3, 8, 8)


def test_unsorted_index(tmp_path: Path) -> None:
    """An unsorted idx.npy is rejected rather than giving wrong lookups."""
    path = write_arrays(
        tmp_path / "bluetopo", np.array([7, 3]), np.zeros((2, 4, 4), np.int16)
    )
    modality = PrecomputedModality("bluetopo", PrecomputedModalityConfig(path=path))
    with pytest.raises(ValueError, match="sorted"):
        modality.get(3, 4, 4)


def test_pickle_drops_store(bluetopo: PrecomputedModality) -> None:
    """Pickling for dataloader workers leaves the store to be reopened."""
    bluetopo.get(3, 4, 4)
    assert bluetopo._store is not None
    restored = pickle.loads(pickle.dumps(bluetopo))
    assert restored._store is None
    assert restored.get(3, 4, 4) is not None


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.float32, ">f4"])
def test_rows_match_np_load(tmp_path: Path, dtype: str) -> None:
    """Every row read back equals the array np.save wrote, for several dtypes."""
    values = np.random.default_rng(0).integers(-100, 100, size=(5, 4, 4)).astype(dtype)
    path = write_arrays(tmp_path / "store", np.arange(5) * 2, values)
    modality = PrecomputedModality("bluetopo", PrecomputedModalityConfig(path=path))
    for pos in range(5):
        got = modality.get(2 * pos, 4, 4)
        assert got is not None
        assert np.array_equal(got[:, :, 0, 0], values[pos].astype(np.float32))


def test_fortran_order_rejected(tmp_path: Path) -> None:
    """values.npy must be in C order."""
    values = np.asfortranarray(np.zeros((2, 4, 4), dtype=np.int16))
    path = write_arrays(tmp_path / "fortran", np.array([3, 7]), values)
    modality = PrecomputedModality("bluetopo", PrecomputedModalityConfig(path=path))
    with pytest.raises(ValueError, match="C order"):
        modality.get(3, 4, 4)


def test_truncated_values_rejected(tmp_path: Path) -> None:
    """A values.npy shorter than its header is caught when the store is opened."""
    path = write_arrays(
        tmp_path / "short", np.array([3, 7]), np.zeros((2, 4, 4), dtype=np.int16)
    )
    values_file = Path(path) / "values.npy"
    values_file.write_bytes(values_file.read_bytes()[:-10])
    modality = PrecomputedModality("bluetopo", PrecomputedModalityConfig(path=path))
    with pytest.raises(ValueError):
        modality.get(3, 4, 4)


def test_remote_path_rejected() -> None:
    """Only local stores are supported."""
    modality = PrecomputedModality(
        "bluetopo", PrecomputedModalityConfig(path="gs://bucket/store")
    )
    with pytest.raises(ValueError, match="local"):
        modality.get(3, 4, 4)


def test_sample_index_map(bluetopo: PrecomputedModality, tmp_path: Path) -> None:
    """With a map, the dataset's sample index is translated to the store's key."""
    map_path = tmp_path / "map.npy"
    np.save(map_path, np.array([7, -1, 3, 5]))
    bluetopo.config.sample_index_map_file = str(map_path)
    depth = bluetopo.get(2, 4, 4)
    assert depth is not None and np.allclose(depth[:2], 2.5)
    # 3 is a store key but maps to 5 (unlisted); 1 has no counterpart; 9 is off the map.
    for index in (3, 1, 9):
        assert bluetopo.get(index, 4, 4) is None
