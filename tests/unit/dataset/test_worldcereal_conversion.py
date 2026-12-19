"""Unit tests for the WorldCereal tile converter's value mapping."""

from pathlib import Path

import numpy as np
import pytest
from upath import UPath

from olmoearth_pretrain.data.constants import WORLDCEREAL_NODATA
from olmoearth_pretrain.dataset_creation.rslearn_to_olmoearth.worldcereal import (
    _stack_bands,
    check_output_is_new,
    to_olmoearth_values,
)


def test_to_olmoearth_values_keeps_nodata_distinct() -> None:
    """255 and other out-of-range codes become nodata; 254 means not this crop."""
    raw = np.array([0, 100, 254, 255, 252, 50], dtype=np.float32)
    np.testing.assert_array_equal(
        to_olmoearth_values(raw),
        [0, 100, 0, WORLDCEREAL_NODATA, WORLDCEREAL_NODATA, 50],
    )


def test_to_olmoearth_values_uint8_and_nan() -> None:
    """Integer products map the same way, and NaN is nodata."""
    np.testing.assert_array_equal(
        to_olmoearth_values(np.array([254, 255, 100, 0], dtype=np.uint8)),
        [0, WORLDCEREAL_NODATA, 100, 0],
    )
    out = to_olmoearth_values(np.array([np.nan, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(out, [WORLDCEREAL_NODATA, 0])


def test_missing_layers_are_nodata() -> None:
    """A band whose layer is missing is stored as nodata, not as 0 (not crop)."""
    band = np.full((1, 2, 2), 100, dtype=np.float32)
    values = to_olmoearth_values(_stack_bands([band, None, band]))  # type: ignore[arg-type]
    assert values.shape == (3, 2, 2)
    assert (values[0] == 100).all() and (values[2] == 100).all()
    assert (values[1] == WORLDCEREAL_NODATA).all()
    assert _stack_bands([None, None]) is None


def test_check_output_is_new(tmp_path: Path) -> None:
    """Existing WorldCereal tiles, metadata or CSV in the target path are refused."""
    check_output_is_new(UPath(tmp_path))
    for name in ("10_worldcereal", "10_worldcereal_meta", "10_worldcereal.csv"):
        target = tmp_path / name
        if name.endswith(".csv"):
            target.write_text("")
        else:
            target.mkdir()
        with pytest.raises(FileExistsError):
            check_output_is_new(UPath(tmp_path))
        target.unlink() if name.endswith(".csv") else target.rmdir()
