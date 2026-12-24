"""Tests for point-labelled windows: pad_to and point_label_crop (GEA-17 point labels)."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from upath import UPath

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.dataset import (
    GetItemArgs,
    OlmoEarthDataset,
    label_anchor,
    pad_spatial,
    point_crop_start,
    point_token_label,
)
from olmoearth_pretrain.data.text_labels import CHANNELS, LabelVocabulary
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py

SIZE, CENTRE = 63, 31


@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("hw_p", [1, 4, 7, 12, 16])
def test_point_crop_start_holds_anchor_at_token_centre(
    patch_size: int, hw_p: int
) -> None:
    """Crops contain the anchor at a token centre; crops that fit stay inside the real extent."""
    crop = hw_p * patch_size
    if crop > 128:
        return
    real = (32, 95)
    anchor = 63
    for _ in range(20):
        start = point_crop_start(128, crop, patch_size, anchor, real)
        assert 0 <= start <= 128 - crop
        assert start <= anchor < start + crop
        if (
            crop <= 128 - patch_size
        ):  # some start then puts the anchor at a token centre
            assert (anchor - start) % patch_size == patch_size // 2
        if crop <= real[1] - real[0] - patch_size:
            assert real[0] <= start and start + crop <= real[1]


def test_point_crop_start_without_anchor_covers_real_extent() -> None:
    """Without a label, small crops stay inside the real extent and large ones cover it."""
    for _ in range(20):
        s = point_crop_start(128, 32, 4, None, (32, 95))
        assert 32 <= s and s + 32 <= 95
        s = point_crop_start(128, 96, 8, None, (32, 95))
        assert s <= 32 and s + 96 >= 95


def test_pad_spatial_mirrors_imagery_and_blanks_labels() -> None:
    """Imagery is reflected, labels padded with MISSING_VALUE, and the real box returned."""
    s2 = (
        np.arange(SIZE * SIZE, dtype=np.float32)
        .reshape(SIZE, SIZE, 1, 1)
        .repeat(12, -1)
    )
    label = np.full((SIZE, SIZE, 1, CHANNELS), MISSING_VALUE, np.float32)
    label[30:33, 30:33, 0, 0] = 7
    d = {"sentinel2_l2a": s2, "text_label": label, "timestamps": np.zeros((1, 3))}
    box = pad_spatial(d, 128)
    assert box == (32, 95, 32, 95)
    assert d["sentinel2_l2a"].shape == (128, 128, 1, 12)
    assert (d["sentinel2_l2a"][32:95, 32:95] == s2).all()
    assert (d["sentinel2_l2a"][31, 32:95] == s2[1]).all()  # reflect
    assert d["text_label"].shape == (128, 128, 1, CHANNELS)
    assert (d["text_label"][:32] == MISSING_VALUE).all()
    assert label_anchor(d["text_label"]) == (63, 63)
    assert pad_spatial(d, 128) is None


def test_point_token_label_fills_the_anchor_token() -> None:
    """After the crop, the anchor's labels cover its whole token and nothing else."""
    full = np.full((128, 128, 1, CHANNELS), MISSING_VALUE, np.float32)
    full[62:65, 62:65, 0, 0] = 5
    full[63, 63, 0, 1] = 9
    start = (
        63 - 2 - 4 * 3,
        63 - 2 - 4 * 5,
    )  # anchor at offset 2 of token (3, 5) for patch size 4
    cropped = full[start[0] : start[0] + 32, start[1] : start[1] + 32]
    out = point_token_label(full, cropped, (63, 63), start, 4)
    labelled = np.argwhere((out[..., 0, :] != MISSING_VALUE).any(-1))
    assert labelled.min(0).tolist() == [12, 20] and labelled.max(0).tolist() == [15, 23]
    assert (out[12:16, 20:24, 0, 0] == 5).all() and (out[12:16, 20:24, 0, 1] == 9).all()


def test_dataset_point_label_crop(tmp_path: Path) -> None:
    """A 63 px point-labelled window loads at any crop with its label on the token at the point."""
    vocab_dir = tmp_path / "vocab"
    vocab = LabelVocabulary(["tree cover", "Winter wheat"])
    vocab.save(str(vocab_dir))
    h5py_dir = tmp_path / "h5"
    h5py_dir.mkdir()
    label = np.full((SIZE, SIZE, 1, CHANNELS), MISSING_VALUE, np.float32)
    label[30:33, 30:33, 0, 0] = vocab.id("Winter wheat")
    with h5py.File(
        h5py_dir / ConvertToH5py.sample_file_pattern.format(index=0), "w"
    ) as f:
        f["sentinel2_l2a"] = np.full((SIZE, SIZE, 3, 12), 1000, dtype=np.uint16)
        f["text_label"] = label
        f["timestamps"] = np.array([[21, 0, 2020], [20, 1, 2020], [22, 2, 2020]])
        g = f.create_group("missing_timesteps_masks")
        g["sentinel2_l2a"] = np.array([True, True, True])
    dataset = OlmoEarthDataset(
        h5py_dir=UPath(h5py_dir),
        training_modalities=["sentinel2_l2a", "sentinel1", "text_label"],
        dtype=np.float32,
        normalize=False,
        label_vocab_dir=str(vocab_dir),
        pad_to=128,
        point_label_crop=True,
    )
    wheat = vocab.id("Winter wheat")
    for patch_size, hw_p in [
        (1, 8),
        (2, 12),
        (4, 6),
        (4, 16),
        (8, 12),
        (8, 16),
        (3, 7),
    ]:
        args = GetItemArgs(
            idx=0, patch_size=patch_size, sampled_hw_p=hw_p, token_budget=100_000
        )
        _, sample = dataset[args]
        crop = patch_size * hw_p
        assert sample.sentinel2_l2a.shape[:2] == (crop, crop)
        assert sample.sentinel1.shape[:2] == (
            crop,
            crop,
        )  # missing modality at the crop size
        assert (sample.sentinel1 == MISSING_VALUE).all()
        # the 3 stored timesteps are mirrored at the edges, never missing
        assert (sample.sentinel2_l2a[:, :, :3] != MISSING_VALUE).all()
        lab = sample.text_label[..., 0, 0]
        where = np.argwhere(lab == wheat)
        assert len(where) == patch_size * patch_size
        r0, c0 = where.min(0)
        assert r0 % patch_size == 0 and c0 % patch_size == 0
        assert (lab[lab != wheat] == MISSING_VALUE).all()
