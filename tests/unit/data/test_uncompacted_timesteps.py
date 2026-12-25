"""H5 sets that store every timestep slot (absent ones zeroed), e.g. piperw's open-set label banks.

The pretraining converter stores only the present timesteps and the loader fills them into the mask's True slots in
order. For uncompacted storage that would shift every month after a leading or interior gap, feed a zeroed month as
present and drop the last month; the loader now takes the present slots by position. Compacted storage is unchanged.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest
from upath import UPath

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.dataset import (
    GetItemArgs,
    OlmoEarthDataset,
    is_uncompacted,
)
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py

H = W = 4
T = 12
C_S2 = 12
C_LS = 11


def _dataset(h5py_dir: Path, modalities: list[str]) -> OlmoEarthDataset:
    return OlmoEarthDataset(
        h5py_dir=UPath(h5py_dir),
        training_modalities=modalities,
        dtype=np.float32,
        normalize=False,
    )


def _month_values(mask: np.ndarray, channels: int, offset: int = 0) -> np.ndarray:
    """[H, W, 12, C] with month m filled with offset + m + 1 where present, 0 where absent."""
    data = np.zeros((H, W, T, channels), np.uint16)
    for m in np.flatnonzero(mask):
        data[:, :, m] = offset + m + 1
    return data


def _write(
    h5py_dir: Path, arrays: dict[str, np.ndarray], masks: dict[str, np.ndarray]
) -> None:
    h5py_dir.mkdir()
    with h5py.File(
        h5py_dir / ConvertToH5py.sample_file_pattern.format(index=0), "w"
    ) as f:
        for name, arr in arrays.items():
            f[name] = arr
        f["timestamps"] = np.array([[15, m, 2024] for m in range(T)])
        g = f.create_group(ConvertToH5py.missing_timesteps_mask_group_name)
        for name, mask in masks.items():
            g[name] = mask


def _load(dataset: OlmoEarthDataset):
    args = GetItemArgs(idx=0, patch_size=1, sampled_hw_p=H, token_budget=None)
    return dataset[args][1]


def _reference_fill(data: np.ndarray, mask: np.ndarray, max_len: int) -> np.ndarray:
    """The loader's fill before the fix (compacted storage)."""
    out = np.full((*data.shape[:2], max_len, data.shape[3]), MISSING_VALUE, np.float32)
    present = np.flatnonzero(mask)
    k = min(len(present), data.shape[2])
    out[:, :, present[:k]] = data[:, :, :k]
    return out


def test_is_uncompacted() -> None:
    """Uncompacted = every slot stored and some absent."""
    mask = np.array([False, True, True, False, True])
    assert is_uncompacted(5, mask)
    assert not is_uncompacted(3, mask)  # compacted
    assert not is_uncompacted(5, np.ones(5, bool))  # all present: both layouts agree
    assert not is_uncompacted(4, mask)  # neither: left to the old path


def test_fill_missing_timesteps_uncompacted(tmp_path: Path) -> None:
    """Present slots are copied by position; absent slots are missing."""
    mask = np.array([False, True, True, False] + [True] * 7 + [False])
    data = _month_values(mask, 2).astype(np.float32)
    ds = _dataset(tmp_path, ["sentinel2_l2a"])
    out = ds._fill_missing_timesteps(data, mask)
    for m in range(T):
        if mask[m]:
            assert (out[:, :, m] == m + 1).all()
        else:
            assert (out[:, :, m] == MISSING_VALUE).all()


@pytest.mark.parametrize(
    "mask",
    [
        np.array([False, True, True, False] + [True] * 7 + [False]),
        np.array([True] * 6 + [False] * 6),
        np.array([False] * 3 + [True] * 9),
        np.array([True, False, True]),
    ],
)
def test_fill_missing_timesteps_compacted_unchanged(
    tmp_path: Path, mask: np.ndarray
) -> None:
    """Compacted storage (T == mask.sum()) fills exactly as before."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(H, W, int(mask.sum()), 3)).astype(np.float32)
    ds = _dataset(tmp_path, ["sentinel2_l2a"])
    np.testing.assert_array_equal(
        ds._fill_missing_timesteps(data, mask),
        _reference_fill(data, mask, ds.max_sequence_length),
    )


@pytest.mark.parametrize(
    "s2_mask,ls_mask",
    [
        # leading, interior and trailing gaps in the only modality: timestamps get cropped to months 1..10
        (np.array([False, True, True, False] + [True] * 7 + [False]), None),
        # S2 interior gap, Landsat leading gap; the union covers all 12 months (no crop)
        (
            np.array([True, True, False] + [True] * 9),
            np.array([False, False] + [True] * 10),
        ),
        # both modalities start late: crop by 2, S2 has an interior gap
        (
            np.array([False, False, True, False] + [True] * 8),
            np.array([False, False, True] + [True] * 9),
        ),
    ],
)
def test_dataset_uncompacted_matches_compacted(
    tmp_path: Path, s2_mask: np.ndarray, ls_mask: np.ndarray | None
) -> None:
    """The same sample stored uncompacted and compacted loads identically, months in their own slots."""
    masks = {"sentinel2_l2a": s2_mask}
    full = {"sentinel2_l2a": _month_values(s2_mask, C_S2)}
    if ls_mask is not None:
        masks["landsat"] = ls_mask
        full["landsat"] = _month_values(ls_mask, C_LS, offset=100)
    compact = {k: v[:, :, masks[k]] for k, v in full.items()}
    _write(tmp_path / "uncompacted", full, masks)
    _write(tmp_path / "compacted", compact, masks)
    modalities = list(masks)
    a = _load(_dataset(tmp_path / "uncompacted", modalities))
    b = _load(_dataset(tmp_path / "compacted", modalities))
    np.testing.assert_array_equal(a.timestamps, b.timestamps)
    union = np.logical_or.reduce(list(masks.values()))
    first = int(np.argmax(union))
    last = T - 1 - int(np.argmax(union[::-1]))
    for name, mask in masks.items():
        x, y = getattr(a, name), getattr(b, name)
        np.testing.assert_array_equal(x, y)
        offset = 100 if name == "landsat" else 0
        for i in range(x.shape[2]):
            m = first + i
            if m <= last and mask[m]:
                assert (x[:, :, i] == offset + m + 1).all(), (name, i)
                assert a.timestamps[i, 1] == m
            else:
                assert (x[:, :, i] == MISSING_VALUE).all(), (name, i)
        # every present month (the last one included) is in the sample
        assert sorted(np.unique(x[x != MISSING_VALUE]).astype(int)) == [
            offset + m + 1 for m in np.flatnonzero(mask)
        ]
