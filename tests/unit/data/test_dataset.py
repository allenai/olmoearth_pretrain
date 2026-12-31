"""Unit tests for the dataset module."""

import importlib
import os
import threading
import time
from logging import getLogger
from pathlib import Path
from typing import Any
from unittest.mock import patch

import h5py
import hdf5plugin
import numpy as np
import pytest
import torch
from upath import UPath

from olmoearth_pretrain.data.collate import collate_olmoearth_pretrain
from olmoearth_pretrain.data.constants import (
    MISSING_VALUE,
    Modality,
)
from olmoearth_pretrain.data.dataset import (
    GetItemArgs,
    OlmoEarthDataset,
    OlmoEarthSample,
    get_valid_start_ts,
    subset_sample_default,
)
from olmoearth_pretrain.data.device_normalize import DeviceNormalizer
from olmoearth_pretrain.data.precomputed import PrecomputedModalityConfig
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py
from olmoearth_pretrain.dataset.rechunk_h5 import rechunk_h5_file

logger = getLogger(__name__)


def test_collate_olmoearth_pretrain(
    samples_with_missing_modalities: list[tuple[int, OlmoEarthSample]],
) -> None:
    """Test the collate_olmoearth_pretrain function."""
    collated_sample = collate_olmoearth_pretrain(
        samples_with_missing_modalities,
    )

    # Check that all required fields are present
    assert collated_sample[1].sentinel2_l2a is not None
    assert collated_sample[1].sentinel1 is not None
    assert collated_sample[1].worldcover is not None
    assert collated_sample[1].latlon is not None
    assert collated_sample[1].timestamps is not None

    # Check the shapes
    assert collated_sample[1].sentinel2_l2a.shape[0] == 3
    assert collated_sample[1].sentinel1.shape[0] == 3
    assert collated_sample[1].worldcover.shape[0] == 3
    assert collated_sample[1].latlon.shape[0] == 3
    assert collated_sample[1].timestamps.shape[0] == 3

    # Check the missing modality mask values
    assert torch.all(collated_sample[1].sentinel1[1] == MISSING_VALUE)
    assert torch.all(collated_sample[1].worldcover[2] == MISSING_VALUE)


class TestOlmoEarthSample:
    """Test the OlmoEarthSample class."""

    def test_subset_with_missing_modalities(
        self,
        samples_with_missing_modalities: list[tuple[int, OlmoEarthSample]],
    ) -> None:
        """Test subsetting a collated sample with missing modalities."""
        sampled_hw_p = 4
        patch_size = 2
        max_tokens_per_instance = 100
        current_length = 12
        sample: OlmoEarthSample = samples_with_missing_modalities[1][1]
        subset_sample = subset_sample_default(
            sample,
            patch_size=patch_size,
            max_tokens_per_instance=max_tokens_per_instance,
            sampled_hw_p=sampled_hw_p,
            current_length=current_length,
        )

        # Check that the shapes are correct
        assert subset_sample.sentinel2_l2a is not None
        assert subset_sample.sentinel1 is not None
        assert subset_sample.worldcover is not None

        assert subset_sample.sentinel2_l2a.shape[0] == 8
        assert subset_sample.sentinel1.shape[0] == 8
        assert subset_sample.worldcover.shape[0] == 8

        # Check that the missing modality masks are preserved
        assert (subset_sample.sentinel1[1] != MISSING_VALUE).sum() == 0

    def test_get_valid_start_ts_raises_if_timesteps_are_not_cropped(self) -> None:
        """Test the get_valid_start_ts function."""
        with pytest.raises(ValueError):
            missing_timesteps = {
                "sentinel2_l2a": np.array([False] * 6 + [True] * 6),
                "sentinel1": np.array([False] * 6 + [True] * 6),
            }
            max_t = 2
            current_length = 6
            get_valid_start_ts(missing_timesteps, max_t, current_length)

    def test_get_valid_start_ts_with_cropped_timesteps(self) -> None:
        """Test the get_valid_start_ts function with properly cropped timesteps."""
        missing_timesteps = {
            "sentinel2_l2a": np.array([True] * 4 + [False] * 2 + [True] * 2),
            "sentinel1": np.array([True] * 4 + [False] * 2 + [True] * 1 + [False] * 1),
        }
        max_t = 2
        current_length = 8

        # This should not raise an error since timesteps are properly cropped
        start_ts = get_valid_start_ts(missing_timesteps, max_t, current_length)

        # Verify that a valid start timestamp is returned
        for t in start_ts:
            assert 0 <= t <= current_length - max_t


def _layout(shape: tuple[int, ...], compressed: bool) -> dict:
    """create_dataset arguments: one zstd chunk per array, or contiguous."""
    return {"chunks": shape, **hdf5plugin.Zstd(clevel=3)} if compressed else {}


def _write_samples_with_missing_timesteps(
    h5py_dir: UPath, compressed: bool = False
) -> int:
    """Write three 32x32 samples with missing timesteps; returns how many.

    With compressed, each array is one zstd chunk, as the pretraining converter writes.
    """
    rng = np.random.default_rng(0)
    size = 32
    s2, s1, landsat = Modality.SENTINEL2_L2A, Modality.SENTINEL1, Modality.LANDSAT
    # Per sample, which timesteps each modality stores. A modality left out is absent.
    stored_timesteps = [
        {
            s2.name: [True] * 12,
            s1.name: [True, False] * 6,
            landsat.name: [False, True, True] * 4,
        },
        {s2.name: [False] * 2 + [True] * 10, s1.name: [False] * 3 + [True] * 9},
        {
            s2.name: [True] * 6,
            landsat.name: [True, False, False, True, True, False],
        },
    ]
    for index, masks in enumerate(stored_timesteps):
        num_timestamps = len(masks[s2.name])
        h5_path = h5py_dir / ConvertToH5py.sample_file_pattern.format(index=index)
        with h5py.File(str(h5_path), "w") as h5file:
            for name, mask in masks.items():
                shape = (size, size, sum(mask), Modality.get(name).num_bands)
                h5file.create_dataset(
                    name,
                    data=rng.integers(1, 1000, shape).astype(np.uint16),
                    **_layout(shape, compressed),
                )
            if index != 1:
                h5file.create_dataset(
                    Modality.WORLDCOVER.name,
                    data=rng.integers(1, 100, (size, size, 1, 1)).astype(np.uint8),
                    **_layout((size, size, 1, 1), compressed),
                )
            h5file.create_dataset(
                "timestamps",
                data=np.stack(
                    [
                        np.ones(num_timestamps, dtype=int),
                        np.arange(num_timestamps),
                        np.full(num_timestamps, 2021),
                    ],
                    axis=1,
                ),
            )
            masks_group = h5file.create_group(
                ConvertToH5py.missing_timesteps_mask_group_name
            )
            for name, mask in masks.items():
                masks_group.create_dataset(name, data=np.array(mask))
    return len(stored_timesteps)


class TestOlmoEarthDataset:
    """Test the OlmoEarthDataset class."""

    @pytest.fixture
    def tmp_h5py_dir(self, tmp_path: Path) -> UPath:
        """Create a temporary h5py directory."""
        h5py_dir = tmp_path / "h5py_data"
        h5py_dir.mkdir()
        return UPath(h5py_dir)

    def test_fill_missing_timesteps(self, tmp_h5py_dir: UPath) -> None:
        """Test _fill_missing_timesteps function."""
        # Create test data
        h, w, t, c = 4, 4, 10, 2
        data = np.random.randn(h, w, t, c).astype(np.float32)
        # Only first and last timesteps present
        mask = np.array([True, False, True])
        max_sequence_length = 5

        # Create dataset instance
        dataset = OlmoEarthDataset(
            h5py_dir=tmp_h5py_dir,
            training_modalities=["sentinel2_l2a"],
            dtype=np.float32,
            max_sequence_length=max_sequence_length,
            normalize=False,  # Disable normalization for testing
        )

        # Fill missing timesteps
        filled_data = dataset._fill_missing_timesteps(data, mask)

        # Check shape
        assert filled_data.shape == (h, w, max_sequence_length, c)

        # Check that original data is preserved at correct timesteps
        # the data is stored without any missing data for the missing timesteps
        assert np.array_equal(filled_data[..., 0, :], data[..., 0, :])
        assert np.array_equal(filled_data[..., 2, :], data[..., 1, :])

        # Check that missing timesteps are filled with MISSING_VALUE
        assert np.all(filled_data[..., 1, :] == MISSING_VALUE)
        assert np.all(filled_data[..., 3:, :] == MISSING_VALUE)

    def test_fill_missing_modality(
        self,
        tmp_h5py_dir: UPath,
        samples_with_missing_modalities: list[tuple[int, OlmoEarthSample]],
    ) -> None:
        """Test _fill_missing_modality function."""
        sample = samples_with_missing_modalities[0][1]
        dataset = OlmoEarthDataset(
            h5py_dir=tmp_h5py_dir,
            training_modalities=["sentinel2_l2a", "sentinel1"],
            dtype=np.float32,
            normalize=False,  # Disable normalization for testing
        )

        # Test filling a missing modality
        filled_data = dataset._fill_missing_modality(
            "sentinel1", sample.height, sample.width, sample.time
        )

        # Check shape matches expected shape
        expected_shape = sample.get_expected_shape("sentinel1")
        assert filled_data.shape == expected_shape

        # Check all values are MISSING_VALUE
        assert np.all(filled_data == MISSING_VALUE)

    def test_fill_sample_with_missing_values(self, tmp_h5py_dir: UPath) -> None:
        """Test fill_sample_with_missing_values function."""
        # Create test data
        h, w, t, c = 4, 4, 3, 2
        data = np.random.randn(h, w, t, c).astype(np.float32)
        max_sequence_length = 5

        # Create timestamps
        timestamps = np.array([[1, 1, 2023], [2, 1, 2023], [3, 1, 2023]])

        sample_dict = {
            "sentinel2_l2a": data,
            "timestamps": timestamps,
        }
        missing_timesteps_masks = {"sentinel2_l2a": np.array([True, False, True])}

        dataset = OlmoEarthDataset(
            h5py_dir=tmp_h5py_dir,
            training_modalities=["sentinel2_l2a", "sentinel1"],
            dtype=np.float32,
            max_sequence_length=max_sequence_length,
            normalize=False,  # Disable normalization for testing
        )

        # Pad timestamps
        sample_dict, current_length = dataset._pad_timestamps(sample_dict)

        # Fill missing values
        sample, missing_modalities = dataset.fill_sample_with_missing_values(
            sample_dict, missing_timesteps_masks
        )

        # Check that sentinel1 is in missing_modalities
        assert "sentinel1" in missing_modalities

        # Check if timestamps are padded correctly
        assert sample.time == max_sequence_length

        # Check that sentinel2_l2a has been filled correctly
        assert sample.sentinel2_l2a is not None
        expected_shape = (h, w, dataset.max_sequence_length, c)
        assert sample.sentinel2_l2a.shape == expected_shape

        # Check that missing timesteps are filled with MISSING_VALUE
        assert np.all(sample.sentinel2_l2a[..., 1, :] == MISSING_VALUE)
        assert np.all(sample.sentinel2_l2a[..., 3:, :] == MISSING_VALUE)

    def test_crop_timestamps(self) -> None:
        """Test _crop_timestamps function."""
        timestamps = np.array([[i, 1, 2023] for i in range(10)])

        missing_timesteps_masks = {
            Modality.SENTINEL2_L2A.name: np.array([True] * 8 + [False] * 2),
            Modality.LANDSAT.name: np.array([False] * 3 + [True] * 6),
        }
        cropped_timestamps, cropped_missing_timesteps_masks = (
            OlmoEarthDataset._crop_timestamps_and_masks(
                timestamps, missing_timesteps_masks
            )
        )
        assert len(cropped_timestamps) == 9
        assert len(cropped_missing_timesteps_masks[Modality.SENTINEL2_L2A.name]) == 9
        assert len(cropped_missing_timesteps_masks[Modality.LANDSAT.name]) == 9

    def test_getitem_matches_fill_then_subset(self, tmp_h5py_dir: UPath) -> None:
        """__getitem__ crops before it fills; the sample must equal fill then subset."""
        s2, s1, landsat = Modality.SENTINEL2_L2A, Modality.SENTINEL1, Modality.LANDSAT
        num_samples = _write_samples_with_missing_timesteps(tmp_h5py_dir)

        dataset = OlmoEarthDataset(
            h5py_dir=tmp_h5py_dir,
            training_modalities=[
                s2.name,
                s1.name,
                landsat.name,
                Modality.WORLDCOVER.name,
            ],
            dtype=np.float32,
            normalize=False,
        )

        def fill_then_subset(args: GetItemArgs) -> OlmoEarthSample:
            sample_dict, masks = dataset.read_h5_file(
                dataset._get_h5_file_path(args.idx)
            )
            timestamps, masks = dataset._crop_timestamps_and_masks(
                sample_dict["timestamps"], masks
            )
            sample_dict["timestamps"] = timestamps
            sample_dict, current_length = dataset._pad_timestamps(sample_dict)
            sample, _ = dataset.fill_sample_with_missing_values(sample_dict, masks)
            return subset_sample_default(
                sample,
                patch_size=args.patch_size,
                max_tokens_per_instance=args.token_budget,
                sampled_hw_p=args.sampled_hw_p,
                current_length=current_length,
                missing_timesteps_masks=masks,
                target_t=args.target_t,
            )

        # (patch_size, sampled_hw_p, token_budget, target_t)
        shapes = [(2, 4, 600, None), (4, 8, 4000, 5), (1, 6, 800, None)]
        for idx in range(num_samples):
            for patch_size, sampled_hw_p, token_budget, target_t in shapes:
                args = GetItemArgs(
                    idx, patch_size, sampled_hw_p, token_budget, target_t=target_t
                )
                for seed in range(3):
                    np.random.seed(seed)
                    expected = fill_then_subset(args).as_dict()
                    np.random.seed(seed)
                    actual = dataset[args][1].as_dict()
                    assert actual.keys() == expected.keys()
                    for name, value in expected.items():
                        actual_value = actual[name]
                        assert value is not None and actual_value is not None
                        assert actual_value.dtype == value.dtype
                        assert np.array_equal(actual_value, value)

    @pytest.mark.parametrize("read_crop_only", [False, True])
    def test_device_normalization_matches_worker_normalization(
        self, tmp_h5py_dir: UPath, read_crop_only: bool
    ) -> None:
        """Deferred normalization on the device matches the workers' bit for bit.

        defer_normalization plus DeviceNormalizer gives the worker-normalized sample,
        MISSING_VALUE entries (missing timesteps) included.
        """
        num_samples = _write_samples_with_missing_timesteps(tmp_h5py_dir)
        modalities = [
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.LANDSAT.name,
            Modality.WORLDCOVER.name,
        ]
        datasets = {
            normalize_here: OlmoEarthDataset(
                h5py_dir=tmp_h5py_dir,
                training_modalities=modalities,
                dtype=np.float32,
                read_crop_only=read_crop_only,
                defer_normalization=not normalize_here,
            )
            for normalize_here in (True, False)
        }
        device_normalizer = DeviceNormalizer()
        saw_missing = False
        for idx in range(num_samples):
            for patch_size, sampled_hw_p, token_budget in ((2, 4, 600), (1, 6, 800)):
                args = GetItemArgs(idx, patch_size, sampled_hw_p, token_budget)
                np.random.seed(idx)
                expected = datasets[True][args][1]
                np.random.seed(idx)
                raw = datasets[False][args][1]
                raw_tensors = OlmoEarthSample(
                    **{k: torch.as_tensor(v) for k, v in raw.as_dict().items()}
                )
                actual = device_normalizer(raw_tensors)
                for name in expected.modalities:
                    want = torch.as_tensor(getattr(expected, name))
                    got = getattr(actual, name)
                    assert got.dtype == want.dtype == torch.float32, name
                    assert torch.equal(got, want), name
                    saw_missing |= bool((want == MISSING_VALUE).any())
                    assert not torch.equal(got, getattr(raw_tensors, name)) or bool(
                        (want == MISSING_VALUE).all()
                    ), name
        assert saw_missing  # the comparison covers MISSING_VALUE entries

    @pytest.mark.parametrize("chunk_px", [None, 8])
    def test_read_crop_only_matches_full_read(
        self, tmp_h5py_dir: UPath, tmp_path: Path, chunk_px: int | None
    ) -> None:
        """read_crop_only gives the same samples, from single-chunk or rechunked files."""
        num_samples = _write_samples_with_missing_timesteps(
            tmp_h5py_dir, compressed=True
        )
        h5py_dir = tmp_h5py_dir
        if chunk_px is not None:
            h5py_dir = UPath(tmp_path / "rechunked")
            h5py_dir.mkdir()
            for idx in range(num_samples):
                name = ConvertToH5py.sample_file_pattern.format(index=idx)
                rechunk_h5_file(tmp_h5py_dir / name, h5py_dir / name, chunk_px)
            with h5py.File(str(h5py_dir / "sample_0.h5"), "r") as h5file:
                assert h5file[Modality.SENTINEL2_L2A.name].chunks[:2] == (8, 8)
        modalities = [
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.LANDSAT.name,
            Modality.WORLDCOVER.name,
            Modality.WORLDCOVER_ONEHOT.name,
        ]
        full_read = OlmoEarthDataset(
            h5py_dir=tmp_h5py_dir,
            training_modalities=modalities,
            dtype=np.float32,
            normalize=False,
        )
        crop_read = OlmoEarthDataset(
            h5py_dir=h5py_dir,
            training_modalities=modalities,
            dtype=np.float32,
            normalize=False,
            read_crop_only=True,
        )
        # (patch_size, sampled_hw_p, token_budget, target_t)
        shapes = [(2, 4, 600, None), (4, 8, 4000, 5), (1, 6, 800, None), (1, 3, 400, 2)]
        for idx in range(num_samples):
            for patch_size, sampled_hw_p, token_budget, target_t in shapes:
                args = GetItemArgs(
                    idx, patch_size, sampled_hw_p, token_budget, target_t=target_t
                )
                for seed in range(4):
                    np.random.seed(seed)
                    expected = full_read[args][1].as_dict()
                    expected_next_draw = np.random.random()
                    np.random.seed(seed)
                    actual = crop_read[args][1].as_dict()
                    # Same number of random draws, so later samples match too.
                    assert np.random.random() == expected_next_draw
                    assert list(actual) == list(expected)
                    for name, value in expected.items():
                        actual_value = actual[name]
                        assert value is not None and actual_value is not None
                        assert actual_value.dtype == value.dtype, name
                        assert np.array_equal(actual_value, value), name

    def test_prepare_and_filter_sample_indices_by_dataset_percentage(
        self, setup_h5py_dir_20_samples: UPath
    ) -> None:
        """Test the prepare and filter sample indices by dataset percentage."""
        same_seed = 42
        dataset1 = OlmoEarthDataset(
            h5py_dir=setup_h5py_dir_20_samples,
            training_modalities=["sentinel2_l2a", "sentinel1"],
            dtype=np.float32,
            normalize=False,
            dataset_percentage=0.5,
            seed=same_seed,
        )
        dataset1.prepare()
        assert len(dataset1) == 10
        assert dataset1.sample_indices is not None
        assert len(dataset1.sample_indices) == 10

        dataset2 = OlmoEarthDataset(
            h5py_dir=setup_h5py_dir_20_samples,
            training_modalities=["sentinel2_l2a", "sentinel1"],
            dtype=np.float32,
            normalize=False,
            dataset_percentage=0.5,
            seed=same_seed,
        )
        dataset2.prepare()
        assert len(dataset2) == 10
        assert dataset2.sample_indices is not None
        assert len(dataset2.sample_indices) == 10

        assert np.array_equal(dataset1.sample_indices, dataset2.sample_indices)

    def test_prepare_and_filter_sample_indices_by_dataset_percentage_different_seed(
        self, setup_h5py_dir_20_samples: UPath
    ) -> None:
        """Test the prepare and filter sample indices by dataset percentage with different seed."""
        seed1 = 43
        dataset1 = OlmoEarthDataset(
            h5py_dir=setup_h5py_dir_20_samples,
            training_modalities=["sentinel2_l2a", "sentinel1"],
            dtype=np.float32,
            normalize=False,
            dataset_percentage=0.7,
            seed=seed1,
        )
        dataset1.prepare()
        assert len(dataset1) == 14
        assert dataset1.sample_indices is not None
        assert len(dataset1.sample_indices) == 14

        seed2 = 44
        dataset2 = OlmoEarthDataset(
            h5py_dir=setup_h5py_dir_20_samples,
            training_modalities=["sentinel2_l2a", "sentinel1"],
            dtype=np.float32,
            normalize=False,
            dataset_percentage=0.7,
            seed=seed2,
        )
        dataset2.prepare()
        assert len(dataset2) == 14
        assert dataset2.sample_indices is not None
        assert len(dataset2.sample_indices) == 14

        assert not np.array_equal(dataset1.sample_indices, dataset2.sample_indices)


def test_concurrent_cache_copies_of_one_file(tmp_path: Path) -> None:
    """Writers caching the same file at once each finish, and the copy is whole."""
    src_dir = UPath(tmp_path / "src")
    src_dir.mkdir()
    payload = os.urandom(1 << 20)
    (src_dir / "sample_0.h5").write_bytes(payload)
    dataset = OlmoEarthDataset.__new__(OlmoEarthDataset)
    dataset.cache_dir = UPath(tmp_path / "cache")
    dataset.cache_dir.mkdir()
    dataset._apply_throttling = lambda: None  # type: ignore[method-assign]

    def slow_copy(src: Any, dst: Any, length: int = 0) -> None:
        # Small chunks with pauses, so the writers' copies overlap.
        while chunk := src.read(64 << 10):
            dst.write(chunk)
            time.sleep(0.002)

    errors: list[BaseException] = []

    def cache() -> None:
        try:
            dataset._cached_h5_path(src_dir / "sample_0.h5")
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    with patch("olmoearth_pretrain.data.dataset.shutil.copyfileobj", slow_copy):
        threads = [threading.Thread(target=cache) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors
    assert (dataset.cache_dir / "sample_0.h5").read_bytes() == payload
    assert not list(dataset.cache_dir.glob("*.tmp"))


class TestComputeNDVI:
    """Test NDVI computation in OlmoEarthDataset."""

    @pytest.fixture
    def tmp_h5py_dir(self, tmp_path: Path) -> UPath:
        """Create a temporary h5py directory."""
        h5py_dir = tmp_path / "h5py_data"
        h5py_dir.mkdir()
        return UPath(h5py_dir)

    @pytest.fixture
    def dataset(self, tmp_h5py_dir: UPath) -> OlmoEarthDataset:
        """Create a dataset instance for testing."""
        return OlmoEarthDataset(
            h5py_dir=tmp_h5py_dir,
            training_modalities=["sentinel2_l2a", "ndvi"],
            dtype=np.float32,
            normalize=False,
        )

    def test_compute_ndvi_basic(self, dataset: OlmoEarthDataset) -> None:
        """Test NDVI computation with normal reflectance values."""
        h, w, t = 4, 4, 3
        num_s2_bands = Modality.SENTINEL2_L2A.num_bands  # 12
        s2_data = np.random.uniform(0.01, 1.0, (h, w, t, num_s2_bands)).astype(
            np.float32
        )
        # B04 (Red) at index 2, B08 (NIR) at index 3
        red = s2_data[..., 2]
        nir = s2_data[..., 3]
        expected_ndvi = (nir - red) / (nir + red)

        ndvi, missing_modalities = dataset._compute_ndvi(s2_data, ["ndvi"])
        assert ndvi.shape == (h, w, t, 1)
        np.testing.assert_allclose(ndvi[..., 0], expected_ndvi, atol=1e-6)
        assert "ndvi" not in missing_modalities

    def test_compute_ndvi_missing_red(self, dataset: OlmoEarthDataset) -> None:
        """Test that NDVI is MISSING_VALUE when B04 (Red) is missing."""
        h, w, t = 4, 4, 2
        num_s2_bands = Modality.SENTINEL2_L2A.num_bands
        s2_data = np.random.uniform(0.01, 1.0, (h, w, t, num_s2_bands)).astype(
            np.float32
        )
        # Set B04 to MISSING_VALUE for the first timestep
        s2_data[:, :, 0, 2] = MISSING_VALUE

        ndvi, _ = dataset._compute_ndvi(s2_data, [])
        # First timestep should be all MISSING_VALUE
        assert np.all(ndvi[:, :, 0, 0] == MISSING_VALUE)
        # Second timestep should be computed normally
        assert np.all(ndvi[:, :, 1, 0] != MISSING_VALUE)

    def test_compute_ndvi_missing_nir(self, dataset: OlmoEarthDataset) -> None:
        """Test that NDVI is MISSING_VALUE when B08 (NIR) is missing."""
        h, w, t = 4, 4, 2
        num_s2_bands = Modality.SENTINEL2_L2A.num_bands
        s2_data = np.random.uniform(0.01, 1.0, (h, w, t, num_s2_bands)).astype(
            np.float32
        )
        # Set B08 to MISSING_VALUE for all timesteps at a specific pixel
        s2_data[1, 2, :, 3] = MISSING_VALUE

        ndvi, _ = dataset._compute_ndvi(s2_data, [])
        # That pixel should be MISSING_VALUE for all timesteps
        assert np.all(ndvi[1, 2, :, 0] == MISSING_VALUE)
        # Other pixels should be computed normally
        assert ndvi[0, 0, 0, 0] != MISSING_VALUE

    def test_compute_ndvi_both_bands_missing(self, dataset: OlmoEarthDataset) -> None:
        """Test that NDVI is MISSING_VALUE when both B04 and B08 are missing."""
        h, w, t = 2, 2, 1
        num_s2_bands = Modality.SENTINEL2_L2A.num_bands
        s2_data = np.full((h, w, t, num_s2_bands), MISSING_VALUE, dtype=np.float32)

        ndvi, _ = dataset._compute_ndvi(s2_data, [])
        assert np.all(ndvi == MISSING_VALUE)

    def test_compute_ndvi_zero_denominator(self, dataset: OlmoEarthDataset) -> None:
        """Test NDVI is 0 when NIR + Red = 0 (both bands are zero)."""
        h, w, t = 2, 2, 1
        num_s2_bands = Modality.SENTINEL2_L2A.num_bands
        s2_data = np.zeros((h, w, t, num_s2_bands), dtype=np.float32)

        ndvi, _ = dataset._compute_ndvi(s2_data, [])
        assert np.all(ndvi == 0.0)

    def test_compute_ndvi_removes_from_missing_modalities(
        self, dataset: OlmoEarthDataset
    ) -> None:
        """Test that _compute_ndvi removes 'ndvi' from missing_modalities."""
        h, w, t = 2, 2, 1
        num_s2_bands = Modality.SENTINEL2_L2A.num_bands
        s2_data = np.random.uniform(0.01, 1.0, (h, w, t, num_s2_bands)).astype(
            np.float32
        )
        _, updated_missing = dataset._compute_ndvi(s2_data, ["ndvi", "sentinel1"])
        assert "ndvi" not in updated_missing
        assert "sentinel1" in updated_missing

    def test_compute_ndvi_values_bounded(self, dataset: OlmoEarthDataset) -> None:
        """Test that computed NDVI values are in [-1, 1] for non-missing pixels."""
        h, w, t = 8, 8, 4
        num_s2_bands = Modality.SENTINEL2_L2A.num_bands
        s2_data = np.random.uniform(0.01, 1.0, (h, w, t, num_s2_bands)).astype(
            np.float32
        )

        ndvi, _ = dataset._compute_ndvi(s2_data, [])
        assert np.all(ndvi >= -1.0)
        assert np.all(ndvi <= 1.0)


def test_helios_dataset_config_deprecation_warning(tmp_path: Path) -> None:
    """Ensure the legacy HeliosDatasetConfig emits a deprecation warning."""
    module = importlib.import_module("helios.data.dataset")

    with pytest.warns(DeprecationWarning):
        module.HeliosDatasetConfig(
            h5py_dir=str(tmp_path),
            training_modalities=[Modality.SENTINEL2_L2A.name],
        )


class TestPrecomputedModality:
    """End-to-end __getitem__ with a precomputed modality."""

    def dataset(
        self,
        h5py_dir: UPath,
        tmp_path: Path,
        idx: list[int],
        values: np.ndarray,
        normalize: bool = False,
        **config: float,
    ) -> OlmoEarthDataset:
        """A dataset with worldcover from the H5 files and bluetopo from values."""
        root = tmp_path / "bluetopo"
        root.mkdir()
        np.save(root / "idx.npy", np.array(idx))
        np.save(root / "values.npy", values)
        dataset = OlmoEarthDataset(
            h5py_dir=h5py_dir,
            training_modalities=[Modality.WORLDCOVER.name, Modality.BLUETOPO.name],
            dtype=np.float32,
            normalize=normalize,
            precomputed_modalities={
                Modality.BLUETOPO.name: PrecomputedModalityConfig(
                    path=str(root), **config
                )
            },
        )
        dataset.prepare()
        return dataset

    def test_cropped_with_sample(self, setup_h5py_dir: UPath, tmp_path: Path) -> None:
        """Precomputed values are cropped to the same window as H5 modalities."""
        # Each pixel's value is its flat position, so the crop offset is recoverable.
        positions = np.arange(256 * 256, dtype=np.float32).reshape(1, 256, 256)
        dataset = self.dataset(setup_h5py_dir, tmp_path, [0], positions)
        full = dataset[GetItemArgs(idx=0, patch_size=1, sampled_hw_p=256)][1]
        args = GetItemArgs(idx=0, patch_size=1, sampled_hw_p=16, token_budget=1500)
        _, item = dataset[args]
        assert item.bluetopo.shape == (16, 16, 1, 1)  # type: ignore
        r0, c0 = divmod(int(item.bluetopo[0, 0, 0, 0]), 256)  # type: ignore
        window = (slice(r0, r0 + 16), slice(c0, c0 + 16))
        assert np.array_equal(item.bluetopo, full.bluetopo[window])  # type: ignore
        assert np.array_equal(item.worldcover, full.worldcover[window])  # type: ignore

    @pytest.mark.parametrize(
        "fill_value, normalized_fill", [(-5.0, -0.125), (MISSING_VALUE, MISSING_VALUE)]
    )
    def test_fill_value_normalization(
        self,
        setup_h5py_dir: UPath,
        tmp_path: Path,
        fill_value: float,
        normalized_fill: float,
    ) -> None:
        """A decode fill value is normalized with the depths; MISSING_VALUE is kept."""
        values = np.full((1, 256, 256), -1, dtype=np.int16)
        values[0, :128] = 100
        dataset = self.dataset(
            setup_h5py_dir,
            tmp_path,
            [0],
            values,
            normalize=True,
            scale=0.1,
            nodata=-1,
            fill_value=fill_value,
        )
        _, item = dataset[GetItemArgs(idx=0, patch_size=1, sampled_hw_p=256)]
        # 10 m on the predefined 0-40 m range.
        assert np.allclose(item.bluetopo[:128], 0.25)  # type: ignore
        assert np.allclose(item.bluetopo[128:], normalized_fill)  # type: ignore

    def test_unlisted_sample_is_missing(
        self, setup_h5py_dir: UPath, tmp_path: Path
    ) -> None:
        """A sample without precomputed values gets an all-MISSING_VALUE modality."""
        values = np.ones((1, 256, 256), dtype=np.int16)
        dataset = self.dataset(setup_h5py_dir, tmp_path, [5], values, normalize=True)
        _, item = dataset[GetItemArgs(idx=0, patch_size=1, sampled_hw_p=256)]
        assert np.all(item.bluetopo == MISSING_VALUE)  # type: ignore
