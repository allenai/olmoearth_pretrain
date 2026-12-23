"""Fixed-input (token_pixels) modalities: highres / highres_nir.

* the dataset crops the stored 0.625 m image like the rest of the sample, resamples it
  to token_pixels per token and places it at its timesteps;
* the time window is drawn to contain a highres timestep when one fits;
* absent_modalities leave a modality out of a dataset's samples and token budget;
* batch_per_sub_dataset draws every global batch from one sub-dataset, with that
  sub-dataset's tile size;
* the patch embedding and masking use token_pixels per token at every patch size.
"""

import functools
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from upath import UPath

from olmoearth_pretrain.data.collate import collate_double_masked_batched
from olmoearth_pretrain.data.concat import OlmoEarthConcatDataset
from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoader
from olmoearth_pretrain.data.dataset import (
    GetItemArgs,
    OlmoEarthDataset,
    compute_bandset_rates,
    resample_to_token_pixels,
)
from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchEmbed
from olmoearth_pretrain.train.masking import MaskingConfig, MaskValue

S2 = Modality.SENTINEL2_L2A
HR = Modality.HIGHRES
HR_NIR = Modality.HIGHRES_NIR
FACTOR = HR.image_tile_size_factor  # 16
assert HR.token_pixels is not None
TP: int = HR.token_pixels  # 32
TILE = 32  # S2 pixels per sample
HR_MONTHS = (3, 7)  # months holding the two highres images


def write_highres_h5_dir(
    root: Path, num_samples: int, with_highres: bool = True, tile: int = TILE
) -> UPath:
    """Write H5 samples like highres_build/bin/write_h5.py.

    S2 band 0 is the pixel row and band 1 the column, so crops can be located. Highres
    R / G are the S2 row / column of each 0.625 m pixel (constant over each 16x16
    block), B is 10 * (index of the image + 1); NIR is 200.
    """
    h5_dir = root / "h5py_data" / "mods" / str(num_samples)
    h5_dir.mkdir(parents=True)
    rows, cols = np.meshgrid(np.arange(tile), np.arange(tile), indexing="ij")
    for i in range(num_samples):
        with h5py.File(h5_dir / f"sample_{i}.h5", "w") as f:
            s2 = np.zeros((tile, tile, 12, S2.num_bands), np.uint16)
            s2[..., 0] = rows[:, :, None]
            s2[..., 1] = cols[:, :, None]
            f["sentinel2_l2a"] = s2
            f["timestamps"] = np.array([[1, m, 2024] for m in range(12)], np.int32)
            f["latlon"] = np.array([47.0, 8.0], np.float32)
            masks = f.create_group("missing_timesteps_masks")
            masks["sentinel2_l2a"] = np.ones(12, bool)
            if with_highres:
                hr_rows = np.repeat(np.repeat(rows, FACTOR, 0), FACTOR, 1)
                hr_cols = np.repeat(np.repeat(cols, FACTOR, 0), FACTOR, 1)
                hr = np.zeros((tile * FACTOR, tile * FACTOR, 2, 3), np.uint8)
                for k in range(2):
                    hr[:, :, k, 0] = hr_rows
                    hr[:, :, k, 1] = hr_cols
                    hr[:, :, k, 2] = 10 * (k + 1)
                f["highres"] = hr
                f["highres_nir"] = np.full(
                    (tile * FACTOR, tile * FACTOR, 2, 1), 200, np.uint8
                )
                present = np.zeros(12, bool)
                present[list(HR_MONTHS)] = True
                masks["highres"] = present
                masks["highres_nir"] = present
    return UPath(h5_dir)


def make_dataset(h5_dir: UPath, **kwargs: object) -> OlmoEarthDataset:
    """An unnormalized S2 + highres dataset over all samples of h5_dir."""
    dataset = OlmoEarthDataset(
        h5py_dir=h5_dir,
        training_modalities=[S2.name, HR.name, HR_NIR.name],
        dtype=np.float32,
        normalize=False,
        **kwargs,  # type: ignore[arg-type]
    )
    dataset.sample_indices = np.arange(int(h5_dir.name))
    return dataset


@pytest.fixture
def highres_dataset(tmp_path: Path) -> OlmoEarthDataset:
    """Two samples with S2 and two highres images (months 3 and 7)."""
    return make_dataset(write_highres_h5_dir(tmp_path, 2))


def test_resample_to_token_pixels() -> None:
    """Area average when shrinking, copy at equal size, interpolation when growing."""
    image = np.arange(16, dtype=np.uint8).reshape(4, 4, 1)
    assert np.array_equal(resample_to_token_pixels(image, 4), image)
    shrunk = resample_to_token_pixels(image, 2)
    assert np.allclose(shrunk[..., 0], [[2.5, 4.5], [10.5, 12.5]])
    assert resample_to_token_pixels(image, 8).shape == (8, 8, 1)


@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 8])
def test_getitem_crops_and_resamples_highres(
    highres_dataset: OlmoEarthDataset, patch_size: int
) -> None:
    """Highres covers the S2 crop at token_pixels per token, at its own timesteps."""
    hw_p = TILE // patch_size // 2
    args = GetItemArgs(
        idx=0,
        patch_size=patch_size,
        sampled_hw_p=hw_p,
        token_budget=100000,
    )
    for _ in range(5):
        _, sample = highres_dataset[args]
        s2, hr, nir = sample.sentinel2_l2a, sample.highres, sample.highres_nir
        assert hr is not None and nir is not None and s2 is not None
        num_t = s2.shape[2]
        assert hr.shape == (hw_p * TP, hw_p * TP, num_t, 3)
        assert nir.shape == (hw_p * TP, hw_p * TP, num_t, 1)
        months = sample.timestamps[:, 1]  # type: ignore[index]
        present = [t for t in range(num_t) if months[t] in HR_MONTHS]
        assert present, "the time window should hold a highres image"
        for t in range(num_t):
            if t not in present:
                assert (hr[:, :, t] == MISSING_VALUE).all()
                continue
            k = HR_MONTHS.index(months[t])
            assert np.allclose(hr[:, :, t, 2], 10 * (k + 1))
            assert np.allclose(nir[:, :, t], 200)
            # Each output pixel's S2 row/column: pixel i covers S2 pixel
            # start + i * patch_size / TP (exact where a token is whole S2 pixels).
            if patch_size % 2 == 0:
                step = TP // patch_size  # output pixels per S2 pixel
                expected_rows = s2[:, 0, t, 0].repeat(step)
                assert np.allclose(hr[:, step // 2, t, 0], expected_rows)
                expected_cols = s2[0, :, t, 1].repeat(step)
                assert np.allclose(hr[step // 2, :, t, 1], expected_cols)


@pytest.mark.parametrize("fine", [2, 3, 4])
@pytest.mark.parametrize("patch_size", [1, 2, 4])
def test_getitem_fine_factor(
    highres_dataset: OlmoEarthDataset, patch_size: int, fine: int
) -> None:
    """fine_factor m: m x m highres tokens per base token over the same ground crop."""
    hw_p = TILE // patch_size // 2
    args = GetItemArgs(
        idx=0,
        patch_size=patch_size,
        sampled_hw_p=hw_p,
        token_budget=100000,
        fine_factor=fine,
    )
    _, sample = highres_dataset[args]
    s2, hr, nir = sample.sentinel2_l2a, sample.highres, sample.highres_nir
    assert hr is not None and nir is not None and s2 is not None
    size = hw_p * fine * TP
    assert s2.shape[:2] == (hw_p * patch_size,) * 2
    assert hr.shape == (size, size, s2.shape[2], 3)
    assert nir.shape == (size, size, s2.shape[2], 1)
    present = [t for t in range(s2.shape[2]) if (hr[:, :, t] != MISSING_VALUE).any()]
    assert present
    t = present[0]
    # Output pixel i covers S2 pixels start + [i, i + 1) * patch_size / (fine * TP):
    # the first and last output rows lie in the crop's first and last S2 rows.
    assert np.isclose(hr[0, 0, t, 0], s2[0, 0, t, 0])
    assert np.isclose(hr[-1, 0, t, 0], s2[-1, 0, t, 0])
    assert np.isclose(hr[0, -1, t, 1], s2[0, -1, t, 1])
    # Monotone and spanning the crop.
    assert (np.diff(hr[:, 0, t, 0]) >= 0).all()


def test_getitem_without_highres_is_missing(tmp_path: Path) -> None:
    """A sample without highres gets all-MISSING highres at the crop's shape."""
    dataset = make_dataset(write_highres_h5_dir(tmp_path, 1, with_highres=False))
    args = GetItemArgs(idx=0, patch_size=4, sampled_hw_p=4, token_budget=100000)
    _, sample = dataset[args]
    assert sample.highres is not None
    assert sample.highres.shape[:2] == (4 * TP, 4 * TP)
    assert (sample.highres == MISSING_VALUE).all()


def test_absent_modalities_are_left_out(tmp_path: Path) -> None:
    """absent_modalities are not in the samples and not charged to the budget."""
    h5_dir = write_highres_h5_dir(tmp_path, 1, with_highres=False)
    dataset = make_dataset(h5_dir, absent_modalities=[HR.name, HR_NIR.name])
    # Budget for exactly 12 S2 timesteps of a 4x4 grid: with highres charged
    # (2 band sets x 3 timesteps x 16 tokens) there would be fewer.
    budget = 12 * 16 * S2.num_band_sets
    args = GetItemArgs(idx=0, patch_size=4, sampled_hw_p=4, token_budget=budget)
    _, sample = dataset[args]
    assert sample.highres is None and sample.highres_nir is None
    assert sample.sentinel2_l2a is not None
    assert sample.sentinel2_l2a.shape[2] == 12


def test_highres_budget_is_charged_as_fixed_timesteps() -> None:
    """Sparse modalities cost max_present_timesteps fixed timesteps per band set."""
    st, so, static, time_only = compute_bandset_rates([S2.name, HR.name, HR_NIR.name])
    assert st == S2.num_band_sets
    assert so == (HR.num_band_sets + HR_NIR.num_band_sets) * 3
    assert static == 0 and time_only == 0


def test_patch_embed_uses_token_pixels() -> None:
    """Every patch size projects a token from token_pixels x token_pixels inputs."""
    embed = FlexiPatchEmbed(
        modality_spec=HR, base_patch_size_at_16=8, in_chans=3, embedding_size=16
    )
    assert embed.base_patch_size == (TP, TP)
    assert embed.proj.in_features == 3 * TP * TP
    for patch_size in (1, 2, 4, 8):
        x = torch.randn(2, 3 * TP, 3 * TP, 2, 3)
        assert embed(x, patch_size=patch_size).shape == (2, 3, 3, 2, 16)


def test_masking_on_highres_batch(highres_dataset: OlmoEarthDataset) -> None:
    """random_time_with_decode masks highres per token and marks absent pixels missing."""
    args = GetItemArgs(idx=0, patch_size=4, sampled_hw_p=3, token_budget=100000)
    samples = [highres_dataset[args._replace(idx=i)] for i in range(2)]
    masking = MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode",
            "encode_ratio": 0.5,
            "decode_ratio": 0.5,
            "random_ratio": 0.5,
        }
    ).build()
    _, view_a, _ = collate_double_masked_batched(
        samples, transform=None, masking_strategy=masking, masking_strategy_b=None
    )
    hr, mask = view_a.highres, view_a.highres_mask
    assert hr is not None and mask is not None
    assert mask.shape == (*hr.shape[:-1], HR.num_band_sets)
    # One value per token.
    tokens = mask.reshape(2, 3, TP, 3, TP, hr.shape[3], 1)
    assert (tokens == tokens[:, :, :1, :, :1]).all()
    # Timesteps without an image are missing.
    absent = (hr == MISSING_VALUE).all(dim=(1, 2, 4))  # [B, T]
    for b, t in absent.nonzero().tolist():
        assert (mask[b, :, :, t] == MaskValue.MISSING.value).all()


class _SizedDataset(OlmoEarthDataset):
    """A dataset with only a length and the per-dataset batching settings."""

    def __init__(
        self, length: int, tile_size: int | None, absent: list[str] | None
    ) -> None:
        self.length = length
        self.tile_size = tile_size
        self.absent_modalities = absent or []
        self.training_modalities = [S2.name, HR.name, HR_NIR.name]

    def __len__(self) -> int:
        return self.length


def _concat_loader(tmp_path: Path, batch_per_sub_dataset: bool) -> OlmoEarthDataLoader:
    datasets = [
        _SizedDataset(10, None, [HR.name, HR_NIR.name]),  # like osm_sampling 128
        _SizedDataset(7, 64, None),
        _SizedDataset(5, 32, None),
    ]
    concat = OlmoEarthConcatDataset(datasets)
    concat.training_modalities = datasets[0].training_modalities
    masking = MaskingConfig(strategy_config={"type": "random"}).build()
    return OlmoEarthDataLoader(
        dataset=concat,
        work_dir=tmp_path,
        global_batch_size=2,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=list(range(1, 13)),
        token_budget=2250,
        tile_size=128,
        batch_per_sub_dataset=batch_per_sub_dataset,
        seed=0,
        collator=functools.partial(
            collate_double_masked_batched, transform=None, masking_strategy=masking
        ),
        masking_strategy=masking,
    )


def test_mixed_sub_datasets_require_batch_per_sub_dataset(tmp_path: Path) -> None:
    """Sub-datasets with different tile sizes cannot share batches."""
    loader = _concat_loader(tmp_path, batch_per_sub_dataset=False)
    with pytest.raises(ValueError, match="batch_per_sub_dataset"):
        _ = loader.total_unique_batches + loader._group_of(0)


def test_batch_per_sub_dataset(tmp_path: Path) -> None:
    """Every global batch comes from one sub-dataset and fits its tile size."""
    loader = _concat_loader(tmp_path, batch_per_sub_dataset=True)
    assert loader.total_unique_batches == 5 + 3 + 2
    loader._epoch = 1  # type: ignore[attr-defined]
    indices = loader._build_global_indices()
    assert len(indices) == 10 * 2
    batches = indices.reshape(-1, 2)
    groups = np.searchsorted([10, 17, 22], batches, side="right")
    assert (groups == groups[:, :1]).all()
    assert sorted(np.bincount(groups[:, 0]).tolist()) == [2, 3, 5]

    from olmoearth_pretrain.data.dataloader import _IterableDatasetWrapper

    wrapper = _IterableDatasetWrapper(loader)
    tile_of_group = [128, 64, 32]
    params = list(
        wrapper._get_batch_item_params_iterator(
            batches.reshape(-1), list(range(1, 9)), list(range(1, 13)), 2
        )
    )
    for (idx, patch_size, hw_p, target_t, *_), group in zip(
        params, groups.reshape(-1), strict=True
    ):
        assert hw_p * patch_size <= tile_of_group[group]
        st, so, static, time_only = loader._group_rates[group]
        assert so * hw_p**2 + static + target_t * (st * hw_p**2 + time_only) <= 2250
    # The osm-like group is not charged for highres.
    assert loader._group_rates[0][1] == 0
    assert loader._group_rates[1][1] == 6
