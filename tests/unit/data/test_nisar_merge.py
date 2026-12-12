"""Tests for merging the stored NISAR passes into the one-slot ``nisar`` modality."""

import numpy as np

from olmoearth_pretrain.data.constants import MAX_SEQUENCE_LENGTH
from olmoearth_pretrain.data.dataset import (
    _dense_months,
    merge_nisar_passes,
    nisar_pass_choice,
)


def _ragged(mask: np.ndarray, value: float) -> np.ndarray:
    """A ragged (2, 2, T_present, 2) array whose month-t entries are value + t."""
    months = np.flatnonzero(mask)
    out = np.zeros((2, 2, len(months), 2), dtype=np.float32)
    for i, t in enumerate(months):
        out[:, :, i] = value + t
    return out


def test_merge_takes_the_chosen_pass_and_unions_masks() -> None:
    """Months with both passes follow take_desc; single-pass months use that pass."""
    asc_mask = np.array([0, 1, 1, 0, 1, 0], dtype=bool)
    desc_mask = np.array([0, 0, 1, 1, 1, 0], dtype=bool)
    arrays = {
        "nisar_asc": _ragged(asc_mask, 100.0),
        "nisar_desc": _ragged(desc_mask, 200.0),
    }
    masks = {"nisar_asc": asc_mask, "nisar_desc": desc_mask}
    take_desc = np.array([1, 1, 0, 0, 1, 1], dtype=bool)
    result = merge_nisar_passes(arrays, masks, take_desc)
    assert result is not None
    merged, union = result
    np.testing.assert_array_equal(union, asc_mask | desc_mask)
    dense = _dense_months(merged, union)
    assert dense[0, 0, 1, 0] == 101.0  # asc only (take_desc ignored)
    assert dense[0, 0, 2, 0] == 102.0  # both, take_desc False -> asc
    assert dense[0, 0, 3, 0] == 203.0  # desc only (take_desc ignored)
    assert dense[0, 0, 4, 0] == 204.0  # both, take_desc True -> desc


def test_merge_single_pass_and_none() -> None:
    """One stored pass is passed through; no stored pass gives None."""
    mask = np.array([1, 0, 1], dtype=bool)
    asc = _ragged(mask, 10.0)
    take_desc = np.ones(3, dtype=bool)
    result = merge_nisar_passes({"nisar_asc": asc}, {"nisar_asc": mask}, take_desc)
    assert result is not None
    merged, union = result
    np.testing.assert_array_equal(merged, asc)
    np.testing.assert_array_equal(union, mask)
    assert merge_nisar_passes({}, {}, take_desc) is None


def test_pass_choice_is_fixed_per_sample() -> None:
    """The choice depends only on the sample index, and both passes get picked."""
    choices = np.stack([nisar_pass_choice(i) for i in range(200)])
    assert choices.shape == (200, MAX_SEQUENCE_LENGTH)
    np.testing.assert_array_equal(choices[17], nisar_pass_choice(17))
    assert 0.4 < choices.mean() < 0.6
    assert len({row.tobytes() for row in choices}) > 150
