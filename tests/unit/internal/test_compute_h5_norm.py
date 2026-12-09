"""Tests for compute_h5_norm."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.internal.compute_h5_norm import compute_normalization_values


def _write_samples(h5py_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Write h5 samples and return the valid sentinel1 vv and srtm values."""
    rng = np.random.default_rng(0)
    vv, srtm = [], []
    for i in range(6):
        # Samples store only the timesteps that are present, so T varies.
        s1 = rng.normal([-10.0, -16.0], 4.0, size=(8, 8, 2 + i, 2)).astype(np.float32)
        s1[0, :, 0, :] = -50.0  # border noise
        s1[1, 0, 0, :] = -100.0  # floor from convert_to_db
        elevation = rng.normal(500.0, 100.0, size=(8, 8, 1, 1)).astype(np.float32)
        elevation[0, 0] = MISSING_VALUE
        with h5py.File(h5py_dir / f"sample_{i}.h5", "w") as f:
            f.create_dataset("sentinel1", data=s1)
            f.create_dataset("srtm", data=elevation)
            f.create_dataset("latlon", data=np.zeros(2, dtype=np.float32))
        vv.append(s1[..., 0].ravel()[s1[..., 0].ravel() >= -37.0])
        srtm.append(elevation.ravel()[elevation.ravel() != MISSING_VALUE])
    return np.concatenate(vv), np.concatenate(srtm)


def test_compute_normalization_values(tmp_path: Path) -> None:
    """Stats match numpy on the valid values, with per-value filtering."""
    vv, srtm = _write_samples(tmp_path)

    norm = compute_normalization_values(
        str(tmp_path), ["sentinel1", "srtm", "landsat"], workers=2
    )

    assert set(norm) >= {"sentinel1", "srtm", "total_n", "sampled_n", "value_filters"}
    assert "landsat" not in norm
    assert norm["total_n"] == norm["sampled_n"] == 6
    for stats, values in ((norm["sentinel1"]["vv"], vv), (norm["srtm"]["srtm"], srtm)):
        assert stats["count"] == values.size
        assert stats["mean"] == pytest.approx(values.mean(), rel=1e-6)
        assert stats["std"] == pytest.approx(values.std(), rel=1e-6)
        span = values.max() - values.min()
        assert stats["p1"] == pytest.approx(
            np.percentile(values, 1, method="inverted_cdf"), abs=span / 500
        )
        assert stats["p99"] == pytest.approx(
            np.percentile(values, 99, method="inverted_cdf"), abs=span / 500
        )


def test_estimate_from_samples_files(tmp_path: Path) -> None:
    """estimate_from limits the number of files read."""
    _write_samples(tmp_path)

    norm = compute_normalization_values(str(tmp_path), ["srtm"], estimate_from=3)

    assert norm["total_n"] == 6
    assert norm["sampled_n"] == 3
    assert norm["srtm"]["srtm"]["count"] == 3 * 63
