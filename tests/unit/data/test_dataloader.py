"""Unit tests for dataloader module."""

import contextlib
import functools
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.collate import (
    collate_double_masked_batched,
    collate_single_masked_batched,
)
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataloader import (
    OlmoEarthDataLoader,
    OlmoEarthDataLoaderConfig,
    _IterableDatasetWrapper,
)
from olmoearth_pretrain.data.dataset import (
    OlmoEarthDataset,
    OlmoEarthSample,
    compute_bandset_rates,
)
from olmoearth_pretrain.data.transform import FlipAndRotateSpace, NoTransform
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.train.masking import MaskingConfig


def test_get_batch_item_params_iterator(tmp_path: Path, setup_h5py_dir: Path) -> None:
    """Test the _get_batch_item_params_iterator function."""
    # Setup test data
    """Test the OlmoEarthDataLoader class."""
    training_modalities = [
        Modality.SENTINEL2_L2A.name,
        Modality.SENTINEL1.name,
        Modality.WORLDCOVER.name,
        Modality.OPENSTREETMAP_RASTER.name,
    ]
    dataset = OlmoEarthDataset(
        h5py_dir=setup_h5py_dir,
        training_modalities=training_modalities,
        dtype=np.float32,
    )
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    collator = functools.partial(
        collate_single_masked_batched, transform=None, masking_strategy=masking_strategy
    )

    dataset.prepare()
    dataloader = OlmoEarthDataLoader(
        dataset=dataset,
        work_dir=tmp_path,
        global_batch_size=1,
        dp_world_size=1,
        dp_rank=0,
        fs_local_rank=0,
        seed=0,
        shuffle=True,
        num_workers=0,
        collator=collator,
        target_device_type="cpu",
        token_budget=1000000,
        min_patch_size=1,
        max_patch_size=1,
        sampled_hw_p_list=[256],
        masking_strategy=masking_strategy,
        num_masked_views=1,
    )

    dataloader.reshuffle()

    indices = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    patch_size = [1, 2, 3]
    sampled_hw_p = [4, 5, 6]
    rank_batch_size = 3

    # Set a fixed random seed for reproducibility
    dw = _IterableDatasetWrapper(dataloader)

    # Get iterator
    iterator = dw._get_batch_item_params_iterator(
        indices, patch_size, sampled_hw_p, rank_batch_size
    )

    # First batch (should all have the same patch_size and sampled_hw_p)
    first_batch = [next(iterator) for _ in range(3)]

    # Check that all items in first batch have the same patch_size and sampled_hw_p
    first_patch_size = first_batch[0][1]
    first_sampled_hw_p = first_batch[0][2]
    assert all(item[1] == first_patch_size for item in first_batch)
    assert all(item[2] == first_sampled_hw_p for item in first_batch)

    # Second batch (should have different patch_size and sampled_hw_p)
    second_batch = [next(iterator) for _ in range(3)]

    # Check that all items in second batch have the same patch_size and sampled_hw_p
    second_patch_size = second_batch[0][1]
    second_sampled_hw_p = second_batch[0][2]
    assert all(item[1] == second_patch_size for item in second_batch)
    assert all(item[2] == second_sampled_hw_p for item in second_batch)

    # Check that the patch_size or sampled_hw_p changed between batches
    assert (first_patch_size != second_patch_size) or (
        first_sampled_hw_p != second_sampled_hw_p
    )

    # Test that all indices are yielded
    remaining = list(iterator)
    assert len(remaining) == 4  # remaining 4 indices

    # Test that the indices are correct
    all_indices = [item[0] for item in first_batch + second_batch + remaining]
    assert all_indices == list(indices)

    # Test that the third batch has consistent parameters
    if len(remaining) >= 3:
        third_batch = remaining[:3]
        third_patch_size = third_batch[0][1]
        third_sampled_hw_p = third_batch[0][2]
        assert all(item[1] == third_patch_size for item in third_batch)
        assert all(item[2] == third_sampled_hw_p for item in third_batch)


def _build_shape_sampling_dataloader(
    tmp_path: Path,
    setup_h5py_dir: Path,
    *,
    token_budget: int,
    sampled_hw_p_list: list[int],
    time_priority_prob: float,
    temporal_bias: float = 0.0,
    min_tokens_per_instance: int = 0,
    min_patch_size: int = 1,
    max_patch_size: int = 1,
    tile_size: int = 256,
    max_location_queries: int | None = None,
    global_batch_size: int = 1,
    dp_world_size: int = 1,
    dp_rank: int = 0,
    shared_batch_shapes: bool | None = None,
) -> OlmoEarthDataLoader:
    """Build a dataloader exercising the (patch_size, hw_p, t) shape sampler.

    ``shared_batch_shapes=None`` leaves the loader's default.
    """
    training_modalities = [
        Modality.SENTINEL2_L2A.name,
        Modality.SENTINEL1.name,
        Modality.WORLDCOVER.name,
        Modality.OPENSTREETMAP_RASTER.name,
    ]
    dataset = OlmoEarthDataset(
        h5py_dir=setup_h5py_dir,
        training_modalities=training_modalities,
        dtype=np.float32,
    )
    masking_strategy = MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode",
            "only_decode_modalities": [
                Modality.WORLDCOVER.name,
                Modality.OPENSTREETMAP_RASTER.name,
            ],
        }
    ).build()
    collator = functools.partial(
        collate_single_masked_batched, transform=None, masking_strategy=masking_strategy
    )
    dataset.prepare()
    shared_batch_shapes_kwarg: dict[str, Any] = (
        {}
        if shared_batch_shapes is None
        else {"shared_batch_shapes": shared_batch_shapes}
    )
    return OlmoEarthDataLoader(
        dataset=dataset,
        work_dir=tmp_path,
        global_batch_size=global_batch_size,
        dp_world_size=dp_world_size,
        dp_rank=dp_rank,
        fs_local_rank=0,
        seed=0,
        shuffle=True,
        num_workers=0,
        collator=collator,
        target_device_type="cpu",
        **shared_batch_shapes_kwarg,
        token_budget=token_budget,
        min_patch_size=min_patch_size,
        max_patch_size=max_patch_size,
        sampled_hw_p_list=sampled_hw_p_list,
        time_priority_prob=time_priority_prob,
        temporal_bias=temporal_bias,
        min_tokens_per_instance=min_tokens_per_instance,
        max_timesteps=12,
        tile_size=tile_size,
        max_location_queries=max_location_queries,
        masking_strategy=masking_strategy,
        num_masked_views=1,
    )


def test_location_query_patch_size_is_drawn_per_rank_batch_under_the_budget(
    tmp_path: Path, setup_h5py_dir: Path
) -> None:
    """With max_location_queries each rank batch draws one in-budget location-query patch size.

    It divides the batch's patch size and fits the budget; without max_location_queries it is
    None.
    """
    dl = _build_shape_sampling_dataloader(
        tmp_path,
        setup_h5py_dir,
        token_budget=4096,
        sampled_hw_p_list=[2, 4, 8],
        time_priority_prob=0.5,
        min_patch_size=1,
        max_patch_size=4,
        max_location_queries=256,
    )
    dl.reshuffle()
    items = list(
        _IterableDatasetWrapper(dl)._get_batch_item_params_iterator(
            np.arange(400), dl.patch_sizes, dl.sampled_hw_p_list, rank_batch_size=4
        )
    )
    seen: set[int] = set()
    for start in range(0, len(items), 4):
        batch = items[start : start + 4]
        assert len({(ps, lps) for _i, ps, _hw, _t, lps in batch}) == 1
        _idx, ps, hw, _t, lps = batch[0]
        assert lps is not None and ps % lps == 0
        assert lps == ps or (hw * ps // lps) ** 2 <= 256
        seen.add(lps)
    assert len(seen) > 1

    # A budget too small for any sub-token grid falls back to one location query per token.
    dl_tiny = _build_shape_sampling_dataloader(
        tmp_path / "tiny",
        setup_h5py_dir,
        token_budget=4096,
        sampled_hw_p_list=[2, 4, 8],
        time_priority_prob=0.5,
        max_patch_size=4,
        max_location_queries=1,
    )
    dl_tiny.reshuffle()
    assert all(
        lps == ps
        for _idx, ps, _hw, _t, lps in _IterableDatasetWrapper(
            dl_tiny
        )._get_batch_item_params_iterator(
            np.arange(40), dl_tiny.patch_sizes, dl_tiny.sampled_hw_p_list, 4
        )
    )

    dl_off = _build_shape_sampling_dataloader(
        tmp_path / "off",
        setup_h5py_dir,
        token_budget=4096,
        sampled_hw_p_list=[2, 4, 8],
        time_priority_prob=0.5,
        max_patch_size=4,
    )
    dl_off.reshuffle()
    assert all(
        lps is None
        for *_rest, lps in _IterableDatasetWrapper(
            dl_off
        )._get_batch_item_params_iterator(
            np.arange(40), dl_off.patch_sizes, dl_off.sampled_hw_p_list, 4
        )
    )


def test_shared_batch_shapes_synchronizes_ranks(
    tmp_path: Path, setup_h5py_dir: Path
) -> None:
    """shared_batch_shapes gives every rank the same shape sequence, and is the default.

    Without it each rank draws its own shapes; rank 0's sequence is the same
    either way, so turning the flag on does not change what rank 0 trains on.
    """
    world_size = 4
    rank_batch_size = 4

    def shapes(rank: int, shared: bool | None) -> list[tuple[int, int, int]]:
        dl = _build_shape_sampling_dataloader(
            tmp_path / f"rank{rank}_shared{shared}",
            setup_h5py_dir,
            token_budget=4096,
            sampled_hw_p_list=[2, 4, 8, 16],
            time_priority_prob=0.5,
            temporal_bias=2.0,
            max_patch_size=4,
            global_batch_size=world_size * rank_batch_size,
            dp_world_size=world_size,
            dp_rank=rank,
            shared_batch_shapes=shared,
        )
        dl.reshuffle()
        items = _IterableDatasetWrapper(dl)._get_batch_item_params_iterator(
            np.arange(200), dl.patch_sizes, dl.sampled_hw_p_list, rank_batch_size
        )
        return [(ps, hw, t) for _idx, ps, hw, t, _lps in items]

    shared = [shapes(rank, shared=True) for rank in range(world_size)]
    assert all(seq == shared[0] for seq in shared[1:])
    # The sequence is not degenerate: shapes vary across batches.
    assert len(set(shared[0])) > 1

    independent = [shapes(rank, shared=False) for rank in range(world_size)]
    assert independent[0] == shared[0]
    assert any(seq != independent[0] for seq in independent[1:])

    # A loader built without the flag shares shapes, and so does the config.
    assert [shapes(rank, shared=None) for rank in range(world_size)] == shared
    config = OlmoEarthDataLoaderConfig(
        work_dir=str(tmp_path),
        global_batch_size=world_size * rank_batch_size,
        min_patch_size=1,
        max_patch_size=4,
        sampled_hw_p_list=[2, 4, 8, 16],
        seed=0,
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
    )
    assert config.shared_batch_shapes is True
    dataset = OlmoEarthDataset(
        h5py_dir=setup_h5py_dir,
        training_modalities=[Modality.SENTINEL2_L2A.name],
        dtype=np.float32,
    )
    assert config.build(dataset).shared_batch_shapes is True


def test_shape_sampler_emits_target_t_and_respects_budget(
    tmp_path: Path, setup_h5py_dir: Path
) -> None:
    """target_t is emitted, capped by the budget, and hw_p>12 is reachable."""
    dl = _build_shape_sampling_dataloader(
        tmp_path,
        setup_h5py_dir,
        token_budget=4096,
        sampled_hw_p_list=[4, 8, 16, 24],
        time_priority_prob=0.5,
    )
    dl.reshuffle()
    dw = _IterableDatasetWrapper(dl)

    st, so = dl._space_time_bandsets, dl._space_only_bandsets
    static, tbs = dl._static_bandsets, dl._time_bandsets
    assert dl.token_budget is not None
    budget = cast(int, dl.token_budget)

    def budget_max_t(hw: int) -> int:
        per_t = st * hw * hw + tbs
        remaining = budget - (so * hw * hw + static)
        return min(dl.max_timesteps, remaining // per_t)

    items = list(
        dw._get_batch_item_params_iterator(
            np.arange(400), dl.patch_sizes, dl.sampled_hw_p_list, rank_batch_size=4
        )
    )

    assert all(len(it) == 5 for it in items)
    hw_seen: set[int] = set()
    t_by_hw: dict[int, set[int]] = {}
    for _idx, ps, hw, t, _lps in items:
        assert 1 <= t <= budget_max_t(hw), f"t={t} exceeds budget cap for hw={hw}"
        assert hw * ps <= dl.tile_size
        hw_seen.add(hw)
        t_by_hw.setdefault(hw, set()).add(t)
    # Large grids (>12, impossible under the old IMAGE_TILE_SIZE cap here) are reachable.
    assert max(hw_seen) >= 16
    # target_t is now an independent axis: for a grid that admits a full year it is
    # not pinned to the budget maximum, so we observe multiple distinct t values.
    assert any(len(ts) > 1 for hw, ts in t_by_hw.items() if budget_max_t(hw) > 1)
    # And a full-year sequence is sampled for at least one feasible grid.
    assert any(dl.max_timesteps in ts for ts in t_by_hw.values())


def test_min_tokens_floor_and_temporal_bias(
    tmp_path: Path, setup_h5py_dir: Path
) -> None:
    """The token floor removes tiny shapes; temporal_bias favours fuller sequences."""
    dl = _build_shape_sampling_dataloader(
        tmp_path,
        setup_h5py_dir,
        token_budget=8192,
        sampled_hw_p_list=[1, 2, 4, 8, 12],
        time_priority_prob=0.5,
        temporal_bias=3.0,
        min_tokens_per_instance=36,
    )
    dl.reshuffle()
    dw = _IterableDatasetWrapper(dl)

    st = dl._space_time_bandsets  # spacetime band-sets (maps excluded)
    items = list(
        dw._get_batch_item_params_iterator(
            np.arange(600), dl.patch_sizes, dl.sampled_hw_p_list, rank_batch_size=4
        )
    )
    tokens = [(hw, t, st * hw * hw * t) for _idx, _ps, hw, t, _lps in items]
    # Floor holds: no shape costs fewer than min_tokens, so the hw=1,t=1 corner is gone.
    assert all(tok >= 36 for _hw, _t, tok in tokens)
    assert not any(hw == 1 and t == 1 for hw, t, _tok in tokens)
    # hw=1 costs st tokens/timestep, so a 36-token floor forces t >= ceil(36/st):
    # small grids are pushed onto long sequences.
    min_t_h1 = -(-36 // st)
    assert all(t >= min_t_h1 for hw, t, _tok in tokens if hw == 1)
    # Temporal bias pushes the mean sequence length well above the uniform midpoint.
    mean_t = float(np.mean([t for _hw, t, _tok in tokens]))
    assert mean_t > 7.0


def test_exclude_only_decode_frees_budget(tmp_path: Path, setup_h5py_dir: Path) -> None:
    """Decode-only maps are kept out of the budget, lowering the space-only rate."""
    dl = _build_shape_sampling_dataloader(
        tmp_path,
        setup_h5py_dir,
        token_budget=4096,
        sampled_hw_p_list=[8, 16],
        time_priority_prob=0.0,
    )
    assert dl.budget_exclude_modalities == frozenset(
        [Modality.WORLDCOVER.name, Modality.OPENSTREETMAP_RASTER.name]
    )
    # Space-only band-set rate is lower than it would be with the maps counted.
    _st, so_with_maps, _static, _time = compute_bandset_rates(
        dl.dataset.training_modalities, dl.tokenization_config
    )
    assert dl._space_only_bandsets < so_with_maps


def _create_test_dataloader(
    tmp_path: Path,
    seed: int = 42,
    shuffle: bool = True,
    num_dataset_repeats_per_epoch: int = 1,
    global_batch_size: int = 2,
) -> OlmoEarthDataLoader:
    """Helper function to create a test dataloader with common parameters."""

    class MockDataset(OlmoEarthDataset):
        def __init__(self, length: int) -> None:
            self.length = length

        def __len__(self) -> int:
            return self.length

    dataset = MockDataset(length=20)
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    collator = functools.partial(
        collate_single_masked_batched, transform=None, masking_strategy=masking_strategy
    )
    return OlmoEarthDataLoader(
        dataset=dataset,
        work_dir=tmp_path,
        global_batch_size=global_batch_size,
        dp_world_size=1,
        dp_rank=0,
        fs_local_rank=0,
        seed=seed,
        shuffle=shuffle,
        num_workers=0,
        collator=collator,
        target_device_type="cpu",
        token_budget=1000000,
        min_patch_size=1,
        max_patch_size=1,
        sampled_hw_p_list=[256],
        num_dataset_repeats_per_epoch=num_dataset_repeats_per_epoch,
        masking_strategy=masking_strategy,
        num_masked_views=1,
    )


def test_build_global_indices_same_seed_epoch_deterministic(tmp_path: Path) -> None:
    """Test that same seed and epoch produce identical indices."""
    dataloader1 = _create_test_dataloader(tmp_path, seed=42)
    dataloader1._epoch = 1
    indices1 = dataloader1._build_global_indices()

    dataloader2 = _create_test_dataloader(tmp_path, seed=42)
    dataloader2._epoch = 1
    indices2 = dataloader2._build_global_indices()

    np.testing.assert_array_equal(
        indices1, indices2, "Same seed and epoch should produce identical indices"
    )


def test_build_global_indices_different_epochs_different_shuffle(
    tmp_path: Path,
) -> None:
    """Test that different epochs produce different shuffled orders."""
    dataloader1 = _create_test_dataloader(tmp_path, seed=42)
    dataloader1._epoch = 1
    indices1 = dataloader1._build_global_indices()

    dataloader2 = _create_test_dataloader(tmp_path, seed=42)
    dataloader2._epoch = 2
    indices2 = dataloader2._build_global_indices()

    # Should have same length but different order (with high probability)
    assert len(indices1) == len(indices2), (
        "Different epochs should produce same length indices"
    )

    assert not np.array_equal(indices1, indices2), (
        "Different epochs should produce different shuffled order"
    )


def test_build_global_indices_no_shuffle_consistent(tmp_path: Path) -> None:
    """Test that no shuffle produces identical results regardless of epoch."""
    dataloader1 = _create_test_dataloader(tmp_path, seed=42, shuffle=False)
    dataloader1._epoch = 1
    indices1 = dataloader1._build_global_indices()

    dataloader2 = _create_test_dataloader(tmp_path, seed=42, shuffle=False)
    dataloader2._epoch = 5
    indices2 = dataloader2._build_global_indices()

    np.testing.assert_array_equal(
        indices1,
        indices2,
        "No shuffle should produce identical results regardless of epoch",
    )


def test_build_global_indices_different_seeds_different_results(tmp_path: Path) -> None:
    """Test that different seeds produce different results."""
    dataloader1 = _create_test_dataloader(tmp_path, seed=42)
    dataloader1._epoch = 1
    indices1 = dataloader1._build_global_indices()

    dataloader2 = _create_test_dataloader(tmp_path, seed=999)
    dataloader2._epoch = 1
    indices2 = dataloader2._build_global_indices()

    # Different seeds should produce different results (with high probability)
    assert not np.array_equal(indices1, indices2), (
        "Different seeds should produce different results"
    )


def test_build_global_indices_multiple_repeats_deterministic(tmp_path: Path) -> None:
    """Test that multiple dataset repeats are deterministic."""
    dataloader1 = _create_test_dataloader(
        tmp_path, seed=42, num_dataset_repeats_per_epoch=3
    )
    dataloader1._epoch = 1
    indices1 = dataloader1._build_global_indices()

    dataloader2 = _create_test_dataloader(
        tmp_path, seed=42, num_dataset_repeats_per_epoch=3
    )
    dataloader2._epoch = 1
    indices2 = dataloader2._build_global_indices()

    np.testing.assert_array_equal(
        indices1,
        indices2,
        "Same parameters should produce identical results with multiple repeats",
    )


def test_build_global_indices_properties_validation(tmp_path: Path) -> None:
    """Test that built indices have expected properties and constraints."""
    dataloader = _create_test_dataloader(tmp_path, seed=42)
    dataloader._epoch = 1
    indices = dataloader._build_global_indices()

    # Basic properties
    assert len(indices) > 0, "Indices should not be empty"
    assert isinstance(indices, np.ndarray), "Indices should be numpy array"
    assert indices.dtype == np.uint32, "Indices should be uint32 type"

    # All indices should be valid dataset indices
    assert np.all(indices >= 0), "All indices should be non-negative"
    assert np.all(indices < len(dataloader.dataset)), (
        "All indices should be within dataset bounds"
    )

    # Length should be divisible by global batch size (due to cropping)
    assert len(indices) % dataloader.global_batch_size == 0, (
        "Indices length should be divisible by global batch size"
    )


class TestDataLoaderConfigValidation:
    """Tests for OlmoEarthDataLoaderConfig validation."""

    def test_config_validation_requires_masking_config(self) -> None:
        """Test that masking_config is always required."""
        config = OlmoEarthDataLoaderConfig(
            work_dir="/tmp/test",
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[4],
            seed=42,
            num_masked_views=1,
            masking_config=None,  # Not provided
        )

        with pytest.raises(ValueError, match="masking_config must be provided"):
            config.validate()

    def test_config_validation_invalid_num_masked_views(self) -> None:
        """Test that invalid num_masked_views raises ValueError."""
        config = OlmoEarthDataLoaderConfig(
            work_dir="/tmp/test",
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[4],
            seed=42,
            num_masked_views=3,  # Invalid
            masking_config=MaskingConfig(strategy_config={"type": "random"}),
        )

        with pytest.raises(ValueError, match="num_masked_views must be 1 or 2"):
            config.validate()

    def test_config_validation_invalid_num_masked_views_zero(self) -> None:
        """Test that num_masked_views=0 raises ValueError."""
        config = OlmoEarthDataLoaderConfig(
            work_dir="/tmp/test",
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[4],
            seed=42,
            num_masked_views=0,  # Invalid (legacy mode removed)
            masking_config=MaskingConfig(strategy_config={"type": "random"}),
        )

        with pytest.raises(ValueError, match="num_masked_views must be 1 or 2"):
            config.validate()

    def test_config_validation_valid_single_masked(self) -> None:
        """Test that valid single masked config passes validation."""
        config = OlmoEarthDataLoaderConfig(
            work_dir="/tmp/test",
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[4],
            seed=42,
            num_masked_views=1,
            masking_config=MaskingConfig(strategy_config={"type": "random"}),
        )

        # Should not raise
        config.validate()

    def test_transform_defaults_to_no_op_and_can_be_overridden(self) -> None:
        """The default transform is an explicit no-op that an override can change."""
        config = OlmoEarthDataLoaderConfig(
            work_dir="/tmp/test",
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[4],
            seed=42,
            masking_config=MaskingConfig(strategy_config={"type": "random"}),
        )
        assert config.transform_config is not None
        assert isinstance(config.transform_config.build(), NoTransform)

        overridden = config.merge(["transform_config.transform_type=flip_and_rotate"])
        assert overridden.transform_config is not None
        assert isinstance(overridden.transform_config.build(), FlipAndRotateSpace)

    def test_config_validation_valid_double_masked(self) -> None:
        """Test that valid double masked config passes validation."""
        config = OlmoEarthDataLoaderConfig(
            work_dir="/tmp/test",
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[4],
            seed=42,
            num_masked_views=2,
            masking_config=MaskingConfig(strategy_config={"type": "random"}),
            masking_config_b=MaskingConfig(strategy_config={"type": "time"}),
        )

        # Should not raise
        config.validate()


class TestGetMockBatch:
    """Tests for OlmoEarthDataLoader.get_mock_batch method."""

    def test_get_mock_batch_single_masked(
        self, tmp_path: Path, setup_h5py_dir: Path
    ) -> None:
        """Test get_mock_batch returns correct format for single masked mode."""
        import functools

        training_modalities = [
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.WORLDCOVER.name,
        ]
        dataset = OlmoEarthDataset(
            h5py_dir=setup_h5py_dir,
            training_modalities=training_modalities,
            dtype=np.float32,
        )
        dataset.prepare()

        masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()

        # Use batched collator (as the config.build() method does)
        collator = functools.partial(
            collate_single_masked_batched,
            transform=None,
            masking_strategy=masking_strategy,
        )

        dataloader = OlmoEarthDataLoader(
            dataset=dataset,
            work_dir=tmp_path,
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=1,
            sampled_hw_p_list=[8],
            token_budget=1000000,
            seed=42,
            collator=collator,
            num_masked_views=1,
            masking_strategy=masking_strategy,
        )

        mock_batch = dataloader.get_mock_batch()

        # Should return (patch_size, MaskedOlmoEarthSample, location_query_patch_size)
        assert len(mock_batch) == 3
        patch_size, sample, location_query_patch_size = mock_batch
        assert location_query_patch_size is None
        assert patch_size == 1
        assert isinstance(sample, MaskedOlmoEarthSample)

    def test_get_mock_batch_shape_arguments(
        self, tmp_path: Path, setup_h5py_dir: Path
    ) -> None:
        """Patch size, timesteps and location query patch size as requested."""
        import functools

        training_modalities = [Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name]
        dataset = OlmoEarthDataset(
            h5py_dir=setup_h5py_dir,
            training_modalities=training_modalities,
            dtype=np.float32,
        )
        dataset.prepare()
        masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
        dataloader = OlmoEarthDataLoader(
            dataset=dataset,
            work_dir=tmp_path,
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[6],
            token_budget=1000000,
            seed=42,
            collator=functools.partial(
                collate_single_masked_batched,
                transform=None,
                masking_strategy=masking_strategy,
            ),
            num_masked_views=1,
            masking_strategy=masking_strategy,
            max_location_queries=512,
        )

        patch_size, sample, location_query_patch_size = dataloader.get_mock_batch(
            4, 1, 2
        )
        assert (patch_size, location_query_patch_size) == (4, 2)
        assert sample.sentinel2_l2a.shape[1:4] == (24, 24, 1)
        assert dataloader.get_mock_batch(8)[-1] == 8
        _, sample, _ = dataloader.get_mock_batch(4, 1, 4, 3)
        assert sample.sentinel2_l2a.shape[1:4] == (12, 12, 1)
        _, sample, _ = dataloader.get_mock_batch(4, 3)
        assert sample.sentinel2_l2a.shape[3] == 3
        # num_timesteps is a cap: 1,500 tokens fit 10 timesteps of these modalities
        # (4 band sets) on the 6x6 grid.
        _, sample, _ = dataloader.get_mock_batch(4, 12)
        assert sample.sentinel2_l2a.shape[3] == 10

    def test_get_mock_batch_double_masked(
        self, tmp_path: Path, setup_h5py_dir: Path
    ) -> None:
        """Test get_mock_batch returns correct format for double masked mode."""
        import functools

        training_modalities = [
            Modality.SENTINEL2_L2A.name,
            Modality.SENTINEL1.name,
            Modality.WORLDCOVER.name,
        ]
        dataset = OlmoEarthDataset(
            h5py_dir=setup_h5py_dir,
            training_modalities=training_modalities,
            dtype=np.float32,
        )
        dataset.prepare()

        masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()

        # Use batched collator (as the config.build() method does)
        collator = functools.partial(
            collate_double_masked_batched,
            transform=None,
            masking_strategy=masking_strategy,
            masking_strategy_b=None,
        )

        dataloader = OlmoEarthDataLoader(
            dataset=dataset,
            work_dir=tmp_path,
            global_batch_size=2,
            min_patch_size=1,
            max_patch_size=1,
            sampled_hw_p_list=[8],
            token_budget=1000000,
            seed=42,
            collator=collator,
            num_masked_views=2,
            masking_strategy=masking_strategy,
        )

        mock_batch = dataloader.get_mock_batch()

        # Should return (patch_size, MaskedOlmoEarthSample, MaskedOlmoEarthSample,
        # location_query_patch_size)
        assert len(mock_batch) == 4
        patch_size, sample_a, sample_b, location_query_patch_size = mock_batch
        assert location_query_patch_size is None
        assert patch_size == 1
        assert isinstance(sample_a, MaskedOlmoEarthSample)
        assert isinstance(sample_b, MaskedOlmoEarthSample)


class TestCollateSingleMaskedBatched:
    """Tests for collate_single_masked_batched function."""

    def test_collate_single_masked_batched_applies_masking(self) -> None:
        """Test that collate_single_masked_batched applies masking to the batch."""
        # Create raw OlmoEarthSamples (numpy arrays, as they come from the dataset)
        sample1 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32),
            latlon=np.array([0.5, 0.5], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )
        sample2 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32) * 2,
            latlon=np.array([0.6, 0.6], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )

        masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()

        batch = [(1, sample1), (1, sample2)]
        patch_size, collated = collate_single_masked_batched(
            batch, transform=None, masking_strategy=masking_strategy
        )

        assert patch_size == 1
        assert isinstance(collated, MaskedOlmoEarthSample)
        assert collated.sentinel2_l2a is not None
        assert collated.sentinel2_l2a_mask is not None
        # Batch dimension should be present
        assert collated.sentinel2_l2a.shape[0] == 2
        assert collated.sentinel2_l2a_mask.shape[0] == 2
        assert collated.latlon is not None
        assert collated.latlon.shape == (2, 2)

    def test_collate_single_masked_batched_with_transform(self) -> None:
        """Test that collate_single_masked_batched applies transform before masking."""
        from olmoearth_pretrain.data.transform import TransformConfig

        sample1 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32),
            latlon=np.array([0.5, 0.5], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )
        sample2 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32) * 2,
            latlon=np.array([0.6, 0.6], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )

        transform = TransformConfig(transform_type="no_transform").build()
        masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()

        batch = [(1, sample1), (1, sample2)]
        patch_size, collated = collate_single_masked_batched(
            batch, transform=transform, masking_strategy=masking_strategy
        )

        assert patch_size == 1
        assert isinstance(collated, MaskedOlmoEarthSample)
        assert collated.sentinel2_l2a is not None
        assert collated.sentinel2_l2a_mask is not None


class TestCollateDoubleMaskedBatched:
    """Tests for collate_double_masked_batched function."""

    def test_collate_double_masked_batched_applies_two_masks(self) -> None:
        """Test that collate_double_masked_batched applies two independent masks."""
        sample1 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32),
            latlon=np.array([0.5, 0.5], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )
        sample2 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32) * 2,
            latlon=np.array([0.6, 0.6], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )

        masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()

        batch = [(1, sample1), (1, sample2)]
        patch_size, collated_a, collated_b = collate_double_masked_batched(
            batch,
            transform=None,
            masking_strategy=masking_strategy,
            masking_strategy_b=None,  # Uses same strategy
        )

        assert patch_size == 1
        assert isinstance(collated_a, MaskedOlmoEarthSample)
        assert isinstance(collated_b, MaskedOlmoEarthSample)
        assert collated_a.sentinel2_l2a is not None
        assert collated_b.sentinel2_l2a is not None
        assert collated_a.sentinel2_l2a_mask is not None
        assert collated_b.sentinel2_l2a_mask is not None
        # Batch dimension should be present
        assert collated_a.sentinel2_l2a.shape[0] == 2
        assert collated_b.sentinel2_l2a.shape[0] == 2
        # The two masks should be different (independent random sampling)
        assert not torch.equal(
            collated_a.sentinel2_l2a_mask, collated_b.sentinel2_l2a_mask
        )

    def test_collate_double_masked_batched_different_strategies(self) -> None:
        """Test that collate_double_masked_batched can use different strategies."""
        sample1 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32),
            latlon=np.array([0.5, 0.5], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )
        sample2 = OlmoEarthSample(
            sentinel2_l2a=np.ones((8, 8, 12, 13), dtype=np.float32) * 2,
            latlon=np.array([0.6, 0.6], dtype=np.float32),
            timestamps=np.array([[1, 1, 2020] for _ in range(12)], dtype=np.int32),
        )

        masking_strategy_a = MaskingConfig(
            strategy_config={"type": "random", "encode_ratio": 0.3, "decode_ratio": 0.7}
        ).build()
        masking_strategy_b = MaskingConfig(
            strategy_config={"type": "random", "encode_ratio": 0.7, "decode_ratio": 0.3}
        ).build()

        batch = [(1, sample1), (1, sample2)]
        patch_size, collated_a, collated_b = collate_double_masked_batched(
            batch,
            transform=None,
            masking_strategy=masking_strategy_a,
            masking_strategy_b=masking_strategy_b,
        )

        assert patch_size == 1
        assert isinstance(collated_a, MaskedOlmoEarthSample)
        assert isinstance(collated_b, MaskedOlmoEarthSample)
        assert collated_a.sentinel2_l2a_mask is not None
        assert collated_b.sentinel2_l2a_mask is not None


def _build_two_worker_loader(
    work_dir: Path,
    h5py_dir: Path,
    *,
    persistent: bool,
    strategy_config: dict[str, Any],
    global_batch_size: int = 8,
    **loader_kwargs: Any,
) -> OlmoEarthDataLoader:
    """Build a 2-worker loader over 100 samples: 12 global batches of 8 per epoch."""
    dataset = OlmoEarthDataset(
        h5py_dir=h5py_dir,
        training_modalities=[Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name],
        dtype=np.float32,
    )
    dataset.prepare()
    masking_strategy = MaskingConfig(strategy_config=strategy_config).build()
    collator = functools.partial(
        collate_single_masked_batched, transform=None, masking_strategy=masking_strategy
    )
    return OlmoEarthDataLoader(
        dataset=dataset,
        work_dir=work_dir,
        global_batch_size=global_batch_size,
        dp_world_size=1,
        dp_rank=0,
        fs_local_rank=0,
        seed=0,
        shuffle=True,
        num_workers=2,
        persistent_workers=persistent,
        collator=collator,
        target_device_type="cpu",
        token_budget=1500,
        min_patch_size=1,
        max_patch_size=4,
        sampled_hw_p_list=[2, 4, 6],
        masking_strategy=masking_strategy,
        num_masked_views=1,
        **loader_kwargs,
    )


def _persistent_worker_pids(dl: OlmoEarthDataLoader) -> list[int]:
    """PIDs of the workers of the torch DataLoader that ``dl`` reuses, if any."""
    loader = dl._persistent_loader
    iterator = getattr(loader, "_iterator", None) if loader is not None else None
    return sorted(w.pid for w in iterator._workers) if iterator is not None else []


def _run_epochs(
    work_dir: Path,
    h5py_dir: Path,
    *,
    persistent: bool,
    num_epochs: int,
    strategy_config: dict[str, Any],
) -> tuple[list[list[tuple]], list[list[int]]]:
    """Iterate a 2-worker loader for several epochs the way the trainer does.

    Returns the batches of every epoch and the worker PIDs seen in each epoch.
    """
    dl = _build_two_worker_loader(
        work_dir, h5py_dir, persistent=persistent, strategy_config=strategy_config
    )
    torch.manual_seed(1234)  # worker base seeds come from the main CPU generator
    epochs: list[list[tuple]] = []
    pids: list[list[int]] = []
    for epoch in range(1, num_epochs + 1):
        dl.reshuffle(epoch)
        epochs.append(list(dl))
        pids.append(_persistent_worker_pids(dl))
        dl.reset()
    dl._persistent_loader = None  # stop the workers now, not at garbage collection
    return epochs, pids


def _assert_batches_equal(batch_a: tuple, batch_b: tuple) -> None:
    assert len(batch_a) == len(batch_b)
    for item_a, item_b in zip(batch_a, batch_b):
        if isinstance(item_a, MaskedOlmoEarthSample):
            for field_a, field_b in zip(item_a, item_b):
                if field_a is None or field_b is None:
                    assert field_a is None and field_b is None
                else:
                    assert torch.equal(
                        torch.as_tensor(field_a), torch.as_tensor(field_b)
                    )
        else:
            assert item_a == item_b


def _batch_shape(batch: tuple) -> tuple:
    """What the loader's shape generators drew for a batch.

    Patch size, height, width and number of timesteps, and the location-query patch
    size.
    """
    patch_size, sample, location_query_patch_size = batch
    _b, height, width, timesteps, _c = sample.sentinel2_l2a.shape
    return (patch_size, height, width, timesteps, location_query_patch_size)


def _mask_value_counts(batch: tuple) -> list[int]:
    """How many Sentinel-2 mask entries of a batch hold each mask value."""
    mask = batch[1].sentinel2_l2a_mask.flatten().long()
    return torch.bincount(mask, minlength=len(MaskValue)).tolist()


# random_increasing keeps a count of the batches it has masked: with 6 steps it goes
# from encoding most tokens to encoding few over the 6 batches a worker masks per
# epoch, so the number of encoded tokens shows where the count stands.
@pytest.mark.parametrize(
    "strategy_config",
    [
        {"type": "random"},
        {
            "type": "random_increasing",
            "initial_encode_ratio": 0.9,
            "final_encode_ratio": 0.1,
            "initial_decode_ratio": 0.1,
            "final_decode_ratio": 0.9,
            "steps": 6,
        },
    ],
    ids=["random", "random_increasing"],
)
def test_persistent_workers_reuse_processes_and_keep_epoch_shapes(
    tmp_path: Path, setup_h5py_dir_100_samples: Path, strategy_config: dict[str, Any]
) -> None:
    """Reusing one torch DataLoader across epochs keeps the same worker processes.

    Every epoch yields as many batches, with the same per-batch shapes, as a fresh
    loader built for that epoch (the previous behaviour, still used when workers
    are not persistent), and a masking strategy that counts batches starts over
    each epoch. Crops and mask positions are not compared: a reused worker's
    global RNGs carry on from the previous epoch.
    """
    num_epochs = 3
    fresh, _ = _run_epochs(
        tmp_path / "fresh",
        setup_h5py_dir_100_samples,
        persistent=False,
        num_epochs=num_epochs,
        strategy_config=strategy_config,
    )
    reused, pids = _run_epochs(
        tmp_path / "reused",
        setup_h5py_dir_100_samples,
        persistent=True,
        num_epochs=num_epochs,
        strategy_config=strategy_config,
    )

    # Workers were started once and survived every epoch boundary.
    assert len(pids[0]) == 2
    assert all(epoch_pids == pids[0] for epoch_pids in pids)

    # 100 samples in global batches of 8, the tail dropped.
    assert [len(e) for e in reused] == [12] * num_epochs
    assert [len(e) for e in fresh] == [12] * num_epochs

    fresh_shapes = [[_batch_shape(b) for b in epoch] for epoch in fresh]
    reused_shapes = [[_batch_shape(b) for b in epoch] for epoch in reused]
    assert reused_shapes == fresh_shapes
    # Each epoch draws its own shapes, so the comparison above is not vacuous.
    assert all(len(set(epoch_shapes)) > 1 for epoch_shapes in reused_shapes)
    assert reused_shapes[0] != reused_shapes[1] != reused_shapes[2]

    # A reused worker does not replay an earlier epoch's crops and masks.
    for epoch_a, epoch_b in zip(reused, reused[1:]):
        for batch_a, batch_b in zip(epoch_a, epoch_b):
            with pytest.raises(AssertionError):
                _assert_batches_equal(batch_a, batch_b)

    # The masking strategy restarts each epoch, as in a freshly spawned worker.
    fresh_counts = [[_mask_value_counts(b) for b in epoch] for epoch in fresh]
    reused_counts = [[_mask_value_counts(b) for b in epoch] for epoch in reused]
    assert reused_counts == fresh_counts
    if strategy_config["type"] == "random_increasing":
        online = MaskValue.ONLINE_ENCODER.value
        for epoch in reused:
            first, last = epoch[0][1], epoch[-1][1]
            assert (first.sentinel2_l2a_mask == online).float().mean() > 0.7
            assert (last.sentinel2_l2a_mask == online).float().mean() < 0.2


def test_persistent_workers_stay_in_step_with_the_loader(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """Reused workers are at the epoch and offset of the loader in the main process.

    A reused worker works out the next epoch by itself, which is right when the
    previous epoch was read to its end and the next one follows it -- including
    after a resume part-way through an epoch. When the loader is driven any other
    way, new workers must be started rather than yield another epoch's batches.
    """
    dl = _build_two_worker_loader(
        tmp_path / "reused",
        setup_h5py_dir_100_samples,
        persistent=True,
        strategy_config={"type": "random"},
    )

    def iterate(num_batches: int | None = None) -> tuple[list[tuple], list[int]]:
        """Shapes of the next ``num_batches`` batches (default: all) and worker PIDs."""
        iterator = iter(dl)
        batches = list(iterator) if num_batches is None else []
        batches += [next(iterator) for _ in range(num_batches or 0)]
        iterator.close()
        return [_batch_shape(b) for b in batches], _persistent_worker_pids(dl)

    # A run resumed part-way through epoch 2: the rest of it, then all of epoch 3
    # from the same workers.
    dl.load_state_dict({**dl.state_dict(), "epoch": 2, "batches_processed": 5})
    dl.reshuffle(2)
    resumed, resumed_pids = iterate()
    dl.reset()
    dl.reshuffle(3)
    third, third_pids = iterate()
    dl.reset()
    assert len(resumed) == 7 and len(third) == 12
    assert len(resumed_pids) == 2 and third_pids == resumed_pids

    # Epoch 4 abandoned after 3 batches and iterated again from where it stopped:
    # new workers yield the rest of it, and go on to epoch 5.
    dl.reshuffle(4)
    fourth_start, fourth_start_pids = iterate(3)
    assert dl.batches_processed == 3
    fourth_rest, fourth_rest_pids = iterate()
    dl.reset()
    dl.reshuffle(5)
    fifth, fifth_pids = iterate()
    dl.reset()
    assert len(fourth_start) == 3 and len(fourth_rest) == 9 and len(fifth) == 12
    assert fourth_start_pids == resumed_pids
    assert not set(fourth_rest_pids) & set(resumed_pids)
    assert fifth_pids == fourth_rest_pids

    # An epoch that does not follow the previous one also gets new workers.
    dl.reshuffle(8)
    eighth, eighth_pids = iterate()
    assert len(eighth) == 12
    assert not set(eighth_pids) & set(fifth_pids)
    dl._persistent_loader = None  # stop the workers now, not at garbage collection

    # The epochs that reused workers yielded are the ones a fresh loader yields.
    fresh = _build_two_worker_loader(
        tmp_path / "fresh",
        setup_h5py_dir_100_samples,
        persistent=False,
        strategy_config={"type": "random"},
    )
    for epoch, reused_shapes in ((3, third), (5, fifth)):
        fresh.reshuffle(epoch)
        assert reused_shapes == [_batch_shape(b) for b in fresh]
        fresh.reset()
    # Epochs draw different shapes, so the comparison tells them apart.
    assert third != fifth != eighth != third


def test_process_exits_with_persistent_workers_alive(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """A process that stops mid-epoch with the reused loader's workers alive exits.

    Nothing stops the workers before multiprocessing's exit-time terminate+join,
    which blocks forever on a worker that ignores SIGTERM.
    """
    script = textwrap.dedent(
        f"""
        import functools
        from pathlib import Path

        import numpy as np

        from olmoearth_pretrain.data.collate import collate_single_masked_batched
        from olmoearth_pretrain.data.constants import Modality
        from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoader
        from olmoearth_pretrain.data.dataset import OlmoEarthDataset
        from olmoearth_pretrain.train.masking import MaskingConfig

        if __name__ == "__main__":
            dataset = OlmoEarthDataset(
                h5py_dir=Path({str(setup_h5py_dir_100_samples)!r}),
                training_modalities=[Modality.SENTINEL2_L2A.name],
                dtype=np.float32,
            )
            dataset.prepare()
            masking = MaskingConfig(strategy_config={{"type": "random"}}).build()
            dl = OlmoEarthDataLoader(
                dataset=dataset,
                work_dir=Path({str(tmp_path)!r}),
                global_batch_size=8,
                num_workers=2,
                persistent_workers=True,
                collator=functools.partial(
                    collate_single_masked_batched,
                    transform=None,
                    masking_strategy=masking,
                ),
                target_device_type="cpu",
                token_budget=1500,
                min_patch_size=1,
                max_patch_size=4,
                sampled_hw_p_list=[2, 4],
                masking_strategy=masking,
            )
            dl.reshuffle(1)
            next(iter(dl))  # stop mid-epoch, like a run ending at max_duration
            print("ITERATED", flush=True)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "ITERATED" in result.stdout


def _persistent_loader_script(h5py_dir: Path, work_dir: Path, body: str) -> str:
    """A script that starts a 2-worker reused loader as ``dl`` and runs ``body``.

    ``body`` runs once the first batch is in and every worker has moved to its own
    process group (it does that in its init, which can come after the first batch).
    """
    head = textwrap.dedent(
        f"""
        import functools
        import os
        import signal
        import time
        from pathlib import Path

        import numpy as np

        from olmoearth_pretrain.data.collate import collate_single_masked_batched
        from olmoearth_pretrain.data.constants import Modality
        from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoader
        from olmoearth_pretrain.data.dataset import OlmoEarthDataset
        from olmoearth_pretrain.train.masking import MaskingConfig

        if __name__ == "__main__":
            dataset = OlmoEarthDataset(
                h5py_dir=Path({str(h5py_dir)!r}),
                training_modalities=[Modality.SENTINEL2_L2A.name],
                dtype=np.float32,
            )
            dataset.prepare()
            masking = MaskingConfig(strategy_config={{"type": "random"}}).build()
            dl = OlmoEarthDataLoader(
                dataset=dataset,
                work_dir=Path({str(work_dir)!r}),
                global_batch_size=8,
                num_workers=2,
                persistent_workers=True,
                collator=functools.partial(
                    collate_single_masked_batched,
                    transform=None,
                    masking_strategy=masking,
                ),
                target_device_type="cpu",
                token_budget=1500,
                min_patch_size=1,
                max_patch_size=4,
                sampled_hw_p_list=[2, 4],
                masking_strategy=masking,
            )
            dl.reshuffle(1)
            iterator = iter(dl)
            next(iterator)
            workers = dl._persistent_loader._iterator._workers
            deadline = time.monotonic() + 60
            while not all(os.getpgid(w.pid) == w.pid for w in workers):
                assert time.monotonic() < deadline, "workers never left the group: " + repr(
                    [(w.pid, os.getpgid(w.pid), w.is_alive(), w.exitcode) for w in workers]
                )
                time.sleep(0.05)
        """
    )
    return head + textwrap.indent(textwrap.dedent(body), "    ")


def _start_in_own_session(script: str) -> subprocess.Popen:
    """Run ``script`` in a session of its own, like a rank under torchrun."""
    return subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def _wait_for_file(path: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 120
    while not path.exists() and process.poll() is None:
        assert time.monotonic() < deadline, f"{path.name} never appeared"
        time.sleep(0.05)


@pytest.mark.skipif(not hasattr(os, "setpgid"), reason="needs process groups")
def test_sigterm_to_the_process_group_does_not_reach_workers(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """A SIGTERM sent to the loader's process group reaches only the main process.

    torchrun starts each rank in a session of its own and signals the rank's
    process group on preemption. The workers must live on (a dead worker makes
    torch raise in the main process) and still yield the rest of the epoch, and
    the process must then exit with them alive.
    """
    ready_file = tmp_path / "ready"
    body = f"""
        received = []
        signal.signal(signal.SIGTERM, lambda signum, frame: received.append(signum))
        Path({str(ready_file)!r}).touch()
        deadline = time.monotonic() + 60
        while not received and time.monotonic() < deadline:
            time.sleep(0.05)
        assert received == [signal.SIGTERM], received
        print("SIGTERM", flush=True)
        # 12 batches an epoch: more than were prefetched when the signal came.
        assert len(list(iterator)) == 11
        assert len(workers) == 2 and all(w.is_alive() for w in workers)
        print("ITERATED", flush=True)
    """
    process = _start_in_own_session(
        _persistent_loader_script(setup_h5py_dir_100_samples, tmp_path, body)
    )
    try:
        _wait_for_file(ready_file, process)
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=120)
    finally:
        if process.poll() is None:
            process.kill()
            # Not communicate(): a worker left alive would hold its pipes open.
            process.wait(timeout=30)
    assert process.returncode == 0, stderr
    assert "SIGTERM" in stdout and "ITERATED" in stdout


def _process_alive(pid: int) -> bool:
    """Whether ``pid`` is a live (not zombie) process, read from /proc."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return False
    return "\nState:\tZ" not in status


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="parent-death signal is Linux-only"
)
def test_workers_die_with_a_killed_rank(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """Workers outside the rank's process group still die when the rank is SIGKILLed.

    torchrun's SIGKILL goes to the rank's group, which the workers have left. A
    worker whose parent dies blocks at exit forever, so the kernel must kill it.
    """
    pids_file = tmp_path / "worker_pids"
    body = f"""
        Path({str(pids_file)!r}).write_text(" ".join(str(w.pid) for w in workers))
        time.sleep(300)
    """
    process = _start_in_own_session(
        _persistent_loader_script(setup_h5py_dir_100_samples, tmp_path, body)
    )
    worker_pids: list[int] = []
    try:
        _wait_for_file(pids_file, process)
        assert process.poll() is None, process.communicate(timeout=30)[1]
        worker_pids = [int(pid) for pid in pids_file.read_text().split()]
        assert len(worker_pids) == 2
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)
        deadline = time.monotonic() + 30
        while any(_process_alive(pid) for pid in worker_pids):
            assert time.monotonic() < deadline, "a worker outlived its rank"
            time.sleep(0.1)
    finally:
        for pid in worker_pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)


def test_fresh_loader_after_reused_workers(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """Switching to in-memory indices after a reused epoch starts fresh workers.

    In-memory indices cannot reach reused workers, so the loader builds a fresh
    torch loader, whose workers get a pickled copy of this loader: the reused one,
    with its live iterator, must be dropped first.
    """
    dl = _build_two_worker_loader(
        tmp_path,
        setup_h5py_dir_100_samples,
        persistent=True,
        strategy_config={"type": "random"},
    )
    dl.reshuffle(1)
    assert len(list(dl)) == 12
    assert dl._persistent_loader is not None
    dl.reset()
    dl.reshuffle(2, in_memory=True)
    assert len(list(dl)) == 12
    assert dl._persistent_loader is None


def _epochs_of(dl: OlmoEarthDataLoader, epochs: list[int]) -> tuple[list, list]:
    """Iterate whole epochs the way the trainer does: batches and worker PIDs per epoch."""
    torch.manual_seed(1234)  # worker base seeds come from the main CPU generator
    batches, pids = [], []
    for epoch in epochs:
        dl.reshuffle(epoch)
        batches.append(list(dl))
        pids.append(_persistent_worker_pids(dl))
        dl.reset()
    return batches, pids


def test_prefetch_across_epochs_yields_the_same_batches(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """Workers that run across epoch boundaries give the batches of stopping workers.

    Exactly the batches of workers that stop at each boundary, in the same order, from
    the same processes.

    Global batches of 9 make 11 batches an epoch, so one of the 2 workers has a batch
    more than the other: it reaches the next epoch first, and its batches must wait
    until the epoch they belong to.
    """

    def build(work_dir: Path, prefetch_across_epochs: bool) -> OlmoEarthDataLoader:
        return _build_two_worker_loader(
            work_dir,
            setup_h5py_dir_100_samples,
            persistent=True,
            strategy_config={"type": "random"},
            global_batch_size=9,
            prefetch_across_epochs=prefetch_across_epochs,
        )

    stop = build(tmp_path / "stop", prefetch_across_epochs=False)
    reference, _ = _epochs_of(stop, [1, 2, 3])
    stop._drop_persistent_loader()

    run = build(tmp_path / "run", prefetch_across_epochs=True)
    batches, pids = _epochs_of(run, [1, 2, 3])
    assert [len(e) for e in batches] == [11, 11, 11]
    for epoch_ref, epoch in zip(reference, batches, strict=True):
        for batch_ref, batch in zip(epoch_ref, epoch, strict=True):
            _assert_batches_equal(batch_ref, batch)
    assert len(pids[0]) == 2 and pids[0] == pids[1] == pids[2]
    run._drop_persistent_loader()


def test_prefetch_across_epochs_resumes_and_restarts(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """A resumed epoch carries on into the next; an abandoned one restarts.

    A resume part-way through an epoch carries on into the next epoch on the same
    workers; an epoch abandoned part-way gets new workers when iterated again.
    """
    dl = _build_two_worker_loader(
        tmp_path / "run",
        setup_h5py_dir_100_samples,
        persistent=True,
        strategy_config={"type": "random"},
        prefetch_across_epochs=True,
    )
    dl.load_state_dict({**dl.state_dict(), "epoch": 2, "batches_processed": 5})
    dl.reshuffle(2)
    resumed = list(dl)
    resumed_pids = _persistent_worker_pids(dl)
    dl.reset()
    dl.reshuffle(3)
    third = list(dl)
    assert len(resumed) == 7 and len(third) == 12
    assert _persistent_worker_pids(dl) == resumed_pids
    dl.reset()

    # Epoch 4 abandoned after 3 batches and iterated again from where it stopped:
    # new workers yield the rest of it (their shape generators restart, as on any
    # resume), then carry on into epoch 5.
    dl.reshuffle(4)
    iterator = iter(dl)
    first_three = [next(iterator) for _ in range(3)]
    iterator.close()
    rest = list(dl)
    restarted_pids = _persistent_worker_pids(dl)
    dl.reset()
    dl.reshuffle(5)
    fifth = list(dl)
    assert len(first_three) == 3 and len(rest) == 9 and len(fifth) == 12
    assert not set(restarted_pids) & set(resumed_pids)
    assert _persistent_worker_pids(dl) == restarted_pids
    dl._drop_persistent_loader()

    # Whole epochs have the shapes of a loader that stops its workers each epoch.
    fresh = _build_two_worker_loader(
        tmp_path / "fresh",
        setup_h5py_dir_100_samples,
        persistent=False,
        strategy_config={"type": "random"},
    )
    for epoch, batches in ((3, third), (5, fifth)):
        fresh.reshuffle(epoch)
        assert [_batch_shape(b) for b in batches] == [_batch_shape(b) for b in fresh]
        fresh.reset()


def test_independent_shape_seeds(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """Independent seeds give every (epoch, worker) its own shape sequence.

    With summed seeds, worker i of epoch e repeats worker i + 1 of epoch e - 1.
    """

    def draws(dl: OlmoEarthDataLoader, epoch: int) -> list[list[int]]:
        dl.reshuffle(epoch)
        rngs = _IterableDatasetWrapper(dl)._build_shape_rngs()
        return [rng.integers(0, 1 << 30, size=8).tolist() for rng in rngs]

    summed = _build_two_worker_loader(
        tmp_path / "summed",
        setup_h5py_dir_100_samples,
        persistent=True,
        strategy_config={"type": "random"},
    )
    assert draws(summed, 2)[0] == draws(summed, 1)[1]

    independent = _build_two_worker_loader(
        tmp_path / "independent",
        setup_h5py_dir_100_samples,
        persistent=True,
        strategy_config={"type": "random"},
        independent_shape_seeds=True,
    )
    seqs = [tuple(d) for epoch in (1, 2, 3) for d in draws(independent, epoch)]
    assert len(set(seqs)) == len(seqs)
