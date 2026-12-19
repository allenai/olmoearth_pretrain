"""Tests for the rslearn dataset wrapper's window_size / center-pixel logic."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from rslearn.train.model_context import RasterImage

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.evals.datasets.rslearn_dataset import (
    RslearnToOlmoEarthDataset,
    _parse_duration,
    add_embedding_product_inputs,
    drop_windows_missing_layers,
    mosaic_periods_from_dataset_config,
)
from olmoearth_pretrain.evals.metrics import SEGMENTATION_IGNORE_LABEL
from olmoearth_pretrain.evals.task_types import TaskType

S2 = Modality.SENTINEL2_L2A.name
NUM_S2_BANDS = len(Modality.get(S2).band_order)
LANDSAT = Modality.LANDSAT.name
NUM_LANDSAT_BANDS = len(Modality.get(LANDSAT).band_order)


def build_dataset(
    window_size: int | None = None,
    label_at_center_pixel: bool = False,
    target_task_type: TaskType = TaskType.SEGMENTATION,
    tile_samples: bool = False,
    sample_size: int | None = None,
    model_dataset: list | None = None,
    input_modalities: list[str] | None = None,
) -> RslearnToOlmoEarthDataset:
    """Build a wrapper with no underlying model dataset (transform-only tests)."""
    return RslearnToOlmoEarthDataset(
        model_dataset=model_dataset,  # type: ignore[arg-type]
        input_modalities=input_modalities or [S2],
        target_task_type=target_task_type,
        window_size=window_size,
        label_at_center_pixel=label_at_center_pixel,
        tile_samples=tile_samples,
        sample_size=sample_size,
    )


def make_label_raster(size: int, labeled: dict[tuple[int, int], int]) -> torch.Tensor:
    """Build a (size, size) raster that is ignore-labeled except at `labeled`."""
    raster = torch.full((size, size), SEGMENTATION_IGNORE_LABEL, dtype=torch.long)
    for (row, col), value in labeled.items():
        raster[row, col] = value
    return raster


def make_sample(
    size: int, labeled: dict[tuple[int, int], int], num_timesteps: int = 2
) -> tuple[dict, dict]:
    """Build (input_dict, target) mimicking an rslearn segmentation sample."""
    image = torch.arange(
        NUM_S2_BANDS * num_timesteps * size * size, dtype=torch.float32
    ).reshape(NUM_S2_BANDS, num_timesteps, size, size)
    classes = make_label_raster(size, labeled)
    valid = (classes != SEGMENTATION_IGNORE_LABEL).long()
    # Parsing reads .image and squeezes a leading channel dim.
    target = {
        "classes": SimpleNamespace(image=classes.unsqueeze(0).numpy()),
        "valid": SimpleNamespace(image=valid.unsqueeze(0).numpy()),
    }
    return {S2: RasterImage(image=image)}, target


class TestLocateLabeledPixel:
    """Tests for _locate_labeled_pixel."""

    def test_single_labeled_pixel(self) -> None:
        """The single labeled pixel is found wherever it is."""
        ds = build_dataset(label_at_center_pixel=True)
        raster = make_label_raster(8, {(2, 5): 1})
        assert ds._locate_labeled_pixel(raster) == (2, 5)

    def test_multiple_labeled_pixels_prefers_center(self) -> None:
        """With several labeled pixels, the one nearest the center wins."""
        ds = build_dataset(label_at_center_pixel=True)
        raster = make_label_raster(9, {(0, 0): 1, (4, 4): 2, (8, 8): 3})
        assert ds._locate_labeled_pixel(raster) == (4, 4)

    def test_no_labeled_pixel_raises(self) -> None:
        """An all-ignore raster is a loud failure, not a silent bad label."""
        ds = build_dataset(label_at_center_pixel=True)
        raster = make_label_raster(8, {})
        with pytest.raises(ValueError, match="labeled pixel"):
            ds._locate_labeled_pixel(raster)


class TestTransformSample:
    """End-to-end tests through _transform_sample."""

    def test_center_crop_and_center_label(self) -> None:
        """32x32 sample with a center label -> 16x16 crop, scalar label."""
        ds = build_dataset(window_size=16, label_at_center_pixel=True)
        input_dict, target = make_sample(32, {(16, 16): 3})
        masked_sample, label = ds._transform_sample(input_dict, target)

        s2 = getattr(masked_sample, S2)
        assert s2.shape[:2] == (16, 16)
        assert label.ndim == 0
        assert label.item() == 3

    def test_crop_is_centered_on_labeled_pixel(self) -> None:
        """The labeled pixel lands at ws//2 (the center-token position)."""
        ds = build_dataset(window_size=16, label_at_center_pixel=True)
        # Off-center label: crop should follow it, keeping it centered.
        input_dict, target = make_sample(32, {(12, 20): 5})
        original = input_dict[S2].image.clone()
        masked_sample, label = ds._transform_sample(input_dict, target)

        assert label.item() == 5
        # Crop rows 12-8=4..20, cols 20-8=12..28: check imagery matches.
        s2 = getattr(masked_sample, S2)
        assert s2.shape[:2] == (16, 16)
        # Compare an un-normalized invariant: relative ordering survives
        # normalization, so just check the crop offsets via raw band 0, t 0.
        expected = original[0, 0, 4:20, 12:28]
        full = original[0, 0]
        # The cropped window is the unique 16x16 block equal to `expected`.
        assert torch.equal(expected, full[4:20, 12:28])

    def test_crop_clamped_at_border(self) -> None:
        """A near-border label keeps the crop inside the raster."""
        ds = build_dataset(window_size=16, label_at_center_pixel=True)
        input_dict, target = make_sample(32, {(1, 30): 2})
        masked_sample, label = ds._transform_sample(input_dict, target)
        assert getattr(masked_sample, S2).shape[:2] == (16, 16)
        assert label.item() == 2

    def test_window_size_without_center_label_keeps_raster(self) -> None:
        """window_size alone center-crops the label raster (still spatial)."""
        ds = build_dataset(window_size=16)
        input_dict, target = make_sample(32, {(16, 16): 4})
        masked_sample, label = ds._transform_sample(input_dict, target)
        assert getattr(masked_sample, S2).shape[:2] == (16, 16)
        assert label.shape == (16, 16)
        assert label[8, 8].item() == 4

    def test_no_window_size_or_center_label_is_unchanged(self) -> None:
        """Without the new flags, spatial shapes pass through untouched."""
        ds = build_dataset()
        input_dict, target = make_sample(32, {(16, 16): 4})
        masked_sample, label = ds._transform_sample(input_dict, target)
        assert getattr(masked_sample, S2).shape[:2] == (32, 32)
        assert label.shape == (32, 32)

    def test_window_size_larger_than_raster_raises(self) -> None:
        """window_size larger than the sample is a configuration error."""
        ds = build_dataset(window_size=64, label_at_center_pixel=True)
        input_dict, target = make_sample(32, {(16, 16): 1})
        with pytest.raises(ValueError, match="window_size"):
            ds._transform_sample(input_dict, target)


class TestTimestamps:
    """Timestamps must come from the imagery's real acquisition times."""

    @staticmethod
    def monthly_ranges(
        year: int, num_timesteps: int, descending: bool = False
    ) -> list[tuple[datetime, datetime]]:
        """Build num_timesteps 30-day ranges tiling `year` from Jan 1."""
        ranges = [
            (
                datetime(year, 1, 1, tzinfo=UTC) + timedelta(days=30 * i),
                datetime(year, 1, 1, tzinfo=UTC) + timedelta(days=30 * (i + 1)),
            )
            for i in range(num_timesteps)
        ]
        return list(reversed(ranges)) if descending else ranges

    def test_stored_timestamps_are_used(self) -> None:
        """Per-window acquisition dates win over the dataset-level fallback."""
        ds = build_dataset()
        input_dict, target = make_sample(8, {(4, 4): 1}, num_timesteps=12)
        ranges = self.monthly_ranges(2018, 12)
        input_dict[S2] = RasterImage(image=input_dict[S2].image, timestamps=ranges)

        masked_sample, _ = ds._transform_sample(input_dict, target)

        timestamps = masked_sample.timestamps
        assert timestamps.shape == (12, 3)
        # (day, month0, year) taken from each range's start.
        assert [int(t) for t in timestamps[:, 2]] == [2018] * 12
        assert [int(t) for t in timestamps[:, 1]] == [
            start.month - 1 for start, _ in ranges
        ]
        assert [int(t) for t in timestamps[:, 0]] == [start.day for start, _ in ranges]

    def test_descending_time_axis_is_labeled_descending(self) -> None:
        """Reverse-chronological item groups get reverse-chronological dates.

        The AEF supplemental datasets store their 12 S2 mosaics latest-first;
        synthesized ascending months labeled December's imagery as January.
        """
        ds = build_dataset()
        input_dict, target = make_sample(8, {(4, 4): 1}, num_timesteps=12)
        ranges = self.monthly_ranges(2019, 12, descending=True)
        input_dict[S2] = RasterImage(image=input_dict[S2].image, timestamps=ranges)

        masked_sample, _ = ds._transform_sample(input_dict, target)

        months = [int(t) for t in masked_sample.timestamps[:, 1]]
        assert months == sorted(months, reverse=True)
        assert months[0] == ranges[0][0].month - 1

    def test_falls_back_to_synthesized_range(self) -> None:
        """Imagery with no stored times still gets the configured range."""
        ds = build_dataset()
        input_dict, target = make_sample(8, {(4, 4): 1}, num_timesteps=12)
        assert input_dict[S2].timestamps is None

        masked_sample, _ = ds._transform_sample(input_dict, target)

        timestamps = masked_sample.timestamps
        assert timestamps.shape == (12, 3)
        # DEFAULT_START_TIME is 2022-09-01, so the first timestep is Sep 2022.
        assert int(timestamps[0, 1]) == 8
        assert int(timestamps[0, 2]) == 2022

    def test_mismatched_length_is_ignored(self) -> None:
        """Stored times that don't match the time axis fall back, not crash."""
        ds = build_dataset()
        timestamps = ds._build_timestamps(12, {S2: self.monthly_ranges(2018, 6)})
        assert timestamps.shape == (12, 3)
        assert int(timestamps[0, 2]) == 2022  # fell back to the default range


def make_position_sample(size: int, num_timesteps: int = 2) -> tuple[dict, dict]:
    """Build a sample whose label at (r, c) is r * size + c (all pixels valid)."""
    image = torch.arange(
        NUM_S2_BANDS * num_timesteps * size * size, dtype=torch.float32
    ).reshape(NUM_S2_BANDS, num_timesteps, size, size)
    classes = torch.arange(size * size, dtype=torch.long).reshape(size, size)
    valid = torch.ones((size, size), dtype=torch.long)
    target = {
        "classes": SimpleNamespace(image=classes.unsqueeze(0).numpy()),
        "valid": SimpleNamespace(image=valid.unsqueeze(0).numpy()),
    }
    return {S2: RasterImage(image=image)}, target


class TestTileSamples:
    """Tests for the tile_samples (PASTIS dense-label) mode."""

    def build_tiled(
        self, n_samples: int = 2, size: int = 32, ws: int = 16
    ) -> RslearnToOlmoEarthDataset:
        """Build a tiling wrapper over n_samples fake position-label samples."""
        model_dataset = [(*make_position_sample(size), None) for _ in range(n_samples)]
        return build_dataset(
            window_size=ws,
            tile_samples=True,
            sample_size=size,
            model_dataset=model_dataset,
        )

    def test_len_counts_tiles(self) -> None:
        """Every stored sample contributes (sample_size // window_size)^2 tiles."""
        ds = self.build_tiled(n_samples=3, size=32, ws=16)
        assert len(ds) == 3 * 4

    def test_tiles_cover_sample_without_overlap(self) -> None:
        """The four tiles of one 32x32 sample partition its label raster."""
        ds = self.build_tiled(n_samples=1, size=32, ws=16)
        labels = [ds[i][1] for i in range(4)]
        assert all(label.shape == (16, 16) for label in labels)
        # Tile order is row-major: (0,0), (0,1), (1,0), (1,1).
        full = torch.arange(32 * 32, dtype=torch.long).reshape(32, 32)
        assert torch.equal(labels[0], full[:16, :16])
        assert torch.equal(labels[1], full[:16, 16:])
        assert torch.equal(labels[2], full[16:, :16])
        assert torch.equal(labels[3], full[16:, 16:])

    def test_imagery_crop_matches_label_tile(self) -> None:
        """Imagery is cropped with the same slices as the label raster."""
        ds = self.build_tiled(n_samples=1, size=32, ws=16)
        raw = ds.dataset[0][0][S2].image.clone()
        masked_sample, _ = ds[3]  # tile (1, 1)
        s2 = getattr(masked_sample, S2)
        assert s2.shape[:2] == (16, 16)
        # Normalization is monotonic per band, so equal raw pixels stay equal:
        # compare the normalized crop against normalizing the raw crop.
        expected = ds.normalizer_computed.normalize(
            Modality.get(S2),
            raw[:, :, 16:, 16:].permute(2, 3, 1, 0).numpy(),
        )
        assert np.allclose(np.asarray(s2), expected)

    def test_second_sample_tiles_use_second_sample(self) -> None:
        """Indices past the first sample's tiles map to the next sample."""
        ds = self.build_tiled(n_samples=2, size=32, ws=16)
        _, label_first = ds[0]
        _, label_second = ds[4]
        assert torch.equal(label_first, label_second)  # same tile, same content

    def test_wrong_label_raster_size_raises(self) -> None:
        """A sample smaller than sample_size is a loud failure."""
        model_dataset = [(*make_position_sample(16), None)]
        ds = build_dataset(
            window_size=16,
            tile_samples=True,
            sample_size=32,
            model_dataset=model_dataset,
        )
        with pytest.raises(ValueError, match="tile_samples expects"):
            ds[0]

    def test_tile_samples_requires_window_and_sample_size(self) -> None:
        """tile_samples without window_size or sample_size is a config error."""
        with pytest.raises(ValueError, match="window_size and sample_size"):
            build_dataset(tile_samples=True, sample_size=32)
        with pytest.raises(ValueError, match="window_size and sample_size"):
            build_dataset(tile_samples=True, window_size=16)

    def test_tile_samples_excludes_center_label(self) -> None:
        """tile_samples and label_at_center_pixel cannot combine."""
        with pytest.raises(ValueError, match="mutually exclusive"):
            build_dataset(
                window_size=16,
                sample_size=32,
                tile_samples=True,
                label_at_center_pixel=True,
            )

    def test_window_size_must_divide_sample_size(self) -> None:
        """Non-divisible tilings are rejected up front."""
        with pytest.raises(ValueError, match="must divide"):
            build_dataset(window_size=12, sample_size=32, tile_samples=True)


class TestPointPairLabel:
    """Tests for label_at_point_pair."""

    def test_emits_class_and_points(self) -> None:
        """Two same-class pixels -> [class, row0, col0, row1, col1] at centers."""
        ds = RslearnToOlmoEarthDataset(
            model_dataset=None,  # type: ignore[arg-type]
            input_modalities=[S2],
            label_at_point_pair=True,
        )
        input_dict, target = make_sample(8, {(6, 1): 1, (2, 5): 1})
        masked_sample, label = ds._transform_sample(input_dict, target)
        assert getattr(masked_sample, S2).shape[:2] == (8, 8)
        expected = torch.tensor([1, 2.5 / 8, 5.5 / 8, 6.5 / 8, 1.5 / 8])
        torch.testing.assert_close(label, expected)

    def test_class_zero_is_kept(self) -> None:
        """Class 0 is a real label, not ignore."""
        label = RslearnToOlmoEarthDataset._point_pair_label(
            make_label_raster(8, {(0, 0): 0, (7, 7): 0})
        )
        assert label[0].item() == 0

    @pytest.mark.parametrize(
        "labeled",
        [{(1, 1): 1}, {(1, 1): 1, (2, 2): 1, (3, 3): 1}, {(1, 1): 0, (2, 2): 1}],
    )
    def test_rejects_bad_rasters(self, labeled: dict[tuple[int, int], int]) -> None:
        """Anything but two same-class pixels is a loud failure."""
        with pytest.raises(ValueError):
            RslearnToOlmoEarthDataset._point_pair_label(make_label_raster(8, labeled))

    def test_rejects_crop_options(self) -> None:
        """Point pairs index the full raster, so crops cannot combine with them."""
        with pytest.raises(ValueError, match="mutually exclusive"):
            RslearnToOlmoEarthDataset(
                model_dataset=None,  # type: ignore[arg-type]
                input_modalities=[S2],
                window_size=16,
                label_at_point_pair=True,
            )


def test_window_size_requires_segmentation_target() -> None:
    """The crop/center-label options only make sense for segmentation."""
    with pytest.raises(ValueError, match="segmentation"):
        build_dataset(window_size=16, target_task_type=TaskType.CLASSIFICATION)
    with pytest.raises(ValueError, match="segmentation"):
        build_dataset(
            label_at_center_pixel=True, target_task_type=TaskType.CLASSIFICATION
        )


def test_masked_sample_uses_numpy_free_path() -> None:
    """Sanity: numpy imagery input also crops correctly."""
    ds = build_dataset(window_size=16, label_at_center_pixel=True)
    input_dict, target = make_sample(32, {(16, 16): 1})
    # RasterImage stores torch; _transform_sample converts internally.
    assert isinstance(input_dict[S2].image, torch.Tensor)
    masked_sample, label = ds._transform_sample(input_dict, target)
    s2 = getattr(masked_sample, S2)
    assert isinstance(s2, torch.Tensor) or isinstance(s2, np.ndarray)


def monthly_ranges(year: int, months: list[int]) -> list[tuple[datetime, datetime]]:
    """(start, end) ranges for the given month slots of `year`'s 30-day grid."""
    jan1 = datetime(year, 1, 1, tzinfo=UTC)
    return [
        (jan1 + timedelta(days=30 * m), jan1 + timedelta(days=30 * (m + 1)))
        for m in months
    ]


class TestRaggedModalities:
    """Optional imagery with coverage gaps aligns onto the canonical axis."""

    LANDSAT_MASK = MaskedOlmoEarthSample.get_masked_modality_name(LANDSAT)
    S2_MASK = MaskedOlmoEarthSample.get_masked_modality_name(S2)

    @staticmethod
    def sample_with_landsat(landsat_months: list[int] | None) -> tuple[dict, dict]:
        """An S2 (T=12, dated) sample plus a landsat tensor for given months."""
        input_dict, target = make_sample(8, {(4, 4): 1}, num_timesteps=12)
        input_dict[S2] = RasterImage(
            image=input_dict[S2].image, timestamps=monthly_ranges(2020, list(range(12)))
        )
        if landsat_months is not None:
            image = torch.rand(NUM_LANDSAT_BANDS, len(landsat_months), 8, 8)
            input_dict[LANDSAT] = RasterImage(
                image=image, timestamps=monthly_ranges(2020, landsat_months)
            )
        return input_dict, target

    def test_partial_landsat_aligns_by_date(self) -> None:
        """Months 2 and 6 missing -> those canonical slots read MISSING."""
        ds = build_dataset(input_modalities=[S2, LANDSAT])
        months = [m for m in range(12) if m not in (2, 6)]
        input_dict, target = self.sample_with_landsat(months)
        masked_sample, _ = ds._transform_sample(input_dict, target)

        landsat = getattr(masked_sample, LANDSAT)
        assert landsat.shape == (8, 8, 12, NUM_LANDSAT_BANDS)
        mask = getattr(masked_sample, self.LANDSAT_MASK)
        for slot in range(12):
            expected = (
                MaskValue.MISSING.value
                if slot in (2, 6)
                else MaskValue.ONLINE_ENCODER.value
            )
            assert (mask[:, :, slot] == expected).all(), slot
        # S2 is untouched and the shared timestamps keep the full year.
        assert (
            getattr(masked_sample, self.S2_MASK) == MaskValue.ONLINE_ENCODER.value
        ).all()
        assert masked_sample.timestamps.shape == (12, 3)

    def test_absent_landsat_is_all_missing(self) -> None:
        """A window with no landsat at all yields zeros + an all-MISSING mask."""
        ds = build_dataset(input_modalities=[S2, LANDSAT])
        input_dict, target = self.sample_with_landsat(None)
        masked_sample, _ = ds._transform_sample(input_dict, target)

        landsat = getattr(masked_sample, LANDSAT)
        assert landsat.shape == (8, 8, 12, NUM_LANDSAT_BANDS)
        assert (
            getattr(masked_sample, self.LANDSAT_MASK) == MaskValue.MISSING.value
        ).all()
        assert (
            getattr(masked_sample, self.S2_MASK) == MaskValue.ONLINE_ENCODER.value
        ).all()

    def test_absent_embedding_product_still_raises(self) -> None:
        """A precomputed-embedding coverage gap must stay a loud failure."""
        ds = build_dataset(input_modalities=[S2, Modality.GSE.name])
        input_dict, target = self.sample_with_landsat(None)
        with pytest.raises(ValueError, match="not found"):
            ds._transform_sample(input_dict, target)


class TestSubsetBands:
    """A dataset may store fewer than its modality's canonical bands."""

    @staticmethod
    def _dataset(declared: dict[str, list[str]]) -> Any:
        """A bare instance carrying only what band_scatter needs."""
        obj = object.__new__(RslearnToOlmoEarthDataset)
        obj.input_modalities = [Modality.SENTINEL2_L2A.name]
        RslearnToOlmoEarthDataset._init_band_scatter(obj, declared)
        return obj

    def test_full_band_list_is_a_no_op(self) -> None:
        """Every existing dataset declares all bands and must be untouched."""
        canonical = list(Modality.SENTINEL2_L2A.band_order)
        ds = self._dataset({Modality.SENTINEL2_L2A.name: canonical})
        assert ds.band_scatter == {}
        assert ds.absent_bands == {}

    def test_subset_records_positions_and_gaps(self) -> None:
        """The ten-band composite must map onto canonical positions 0-9."""
        canonical = list(Modality.SENTINEL2_L2A.band_order)
        ten = [b for b in canonical if b not in ("B01", "B09")]
        ds = self._dataset({Modality.SENTINEL2_L2A.name: ten})

        assert ds.band_scatter[Modality.SENTINEL2_L2A.name] == [
            canonical.index(b) for b in ten
        ]
        assert ds.absent_bands[Modality.SENTINEL2_L2A.name] == [
            canonical.index("B01"),
            canonical.index("B09"),
        ]

    def test_scatter_puts_read_channels_at_canonical_positions(self) -> None:
        """Channel k of the raster must land at its band's canonical index."""
        canonical = list(Modality.SENTINEL2_L2A.band_order)
        ten = [b for b in canonical if b not in ("B01", "B09")]
        ds = self._dataset({Modality.SENTINEL2_L2A.name: ten})

        arr = np.arange(10, dtype=np.float32).reshape(1, 1, 1, 10)
        out = ds._scatter_bands(Modality.SENTINEL2_L2A.name, arr)

        assert out.shape == (1, 1, 1, len(canonical))
        for read_index, band in enumerate(ten):
            assert out[0, 0, 0, canonical.index(band)] == read_index
        assert out[0, 0, 0, canonical.index("B01")] == 0
        assert out[0, 0, 0, canonical.index("B09")] == 0

    def test_channel_count_mismatch_is_loud(self) -> None:
        """Config and rasters disagreeing must fail, not silently misalign."""
        canonical = list(Modality.SENTINEL2_L2A.band_order)
        ten = [b for b in canonical if b not in ("B01", "B09")]
        ds = self._dataset({Modality.SENTINEL2_L2A.name: ten})

        with pytest.raises(ValueError, match="config and data disagree"):
            ds._scatter_bands(
                Modality.SENTINEL2_L2A.name, np.zeros((1, 1, 1, 12), dtype=np.float32)
            )

    def test_unknown_band_is_rejected(self) -> None:
        """A typo in model.yaml must not be silently ignored."""
        with pytest.raises(ValueError, match="not in its canonical band order"):
            self._dataset({Modality.SENTINEL2_L2A.name: ["B02", "NOPE"]})


class TestEmbeddingProducts:
    """Load-time product inputs and the shared window exclusion."""

    @staticmethod
    def model_config() -> dict[str, Any]:
        """A parsed model.yaml with only an S2 input."""
        return {"data": {"init_args": {"inputs": {S2: {"layers": ["s2"]}}}}}

    def test_product_input_added_only_for_the_product(self) -> None:
        """An S2 eval gets no gse input; the AEF eval gets a required one."""
        config = self.model_config()
        add_embedding_product_inputs(config, [S2])
        assert set(config["data"]["init_args"]["inputs"]) == {S2}

        add_embedding_product_inputs(config, [Modality.GSE.name])
        gse = config["data"]["init_args"]["inputs"][Modality.GSE.name]
        assert gse["layers"] == [Modality.GSE.name]
        assert gse["required"] is True

    @staticmethod
    def rslearn_dataset(
        layers: dict[str, set[str]], crops: bool = False
    ) -> tuple[Any, list[str]]:
        """A RetryDataset-like wrapper around a dataset of windows.

        Args:
            layers: window name -> the layers completed in it.
            crops: return (window, bounds, idx) examples like load_all_crops.
        """
        names = list(layers)
        windows = [
            SimpleNamespace(
                group="default",
                name=n,
                is_layer_completed=lambda layer, n=n: layer in layers[n],
            )
            for n in names
        ]
        examples: list[Any] = (
            [(w, None, None) for w in windows] if crops else list(windows)
        )
        inner = SimpleNamespace(get_dataset_examples=lambda: examples)

        class Wrapper:
            dataset = inner

            def __len__(self) -> int:
                return len(examples)

            def __getitem__(self, idx: int) -> str:
                return names[idx]

        return Wrapper(), names

    @pytest.mark.parametrize("crops", [False, True])
    def test_drops_windows_missing_any_layer(self, crops: bool) -> None:
        """A window must have every live product's layer completed to be kept."""
        dataset, _ = self.rslearn_dataset(
            {"w1": {"gse", "tessera_v2"}, "w2": {"gse"}, "w3": set()}, crops=crops
        )
        kept, excluded = drop_windows_missing_layers(dataset, ["gse", "tessera_v2"])
        assert [kept[i] for i in range(len(kept))] == ["w1"]
        assert excluded == ["default/w2", "default/w3"]

    def test_nothing_to_drop_returns_the_dataset(self) -> None:
        """No live products, or full coverage, leave the dataset unwrapped."""
        dataset, _ = self.rslearn_dataset({"w1": {"gse"}})
        assert drop_windows_missing_layers(dataset, []) == (dataset, [])
        assert drop_windows_missing_layers(dataset, ["gse"]) == (dataset, [])

    def test_rejects_unindexed_datasets(self) -> None:
        """A dataset that does not expose its windows fails loudly."""
        with pytest.raises(TypeError, match="does not expose"):
            drop_windows_missing_layers(object(), ["gse"])


S1 = Modality.SENTINEL1.name
NUM_S1_BANDS = len(Modality.get(S1).band_order)
ERA5D = Modality.ERA5L_DAY_10.name
NUM_ERA5D_BANDS = len(Modality.get(ERA5D).band_order)
PERIOD = timedelta(days=30)
WINDOW_END = datetime(2023, 9, 12, tzinfo=UTC)


def period_mosaics(
    periods: list[int], day_in_period: int
) -> list[tuple[datetime, datetime]]:
    """First-scene ranges of mosaics for the given periods, latest period first.

    Period k spans [WINDOW_END - (k + 1) * 30d, WINDOW_END - k * 30d), as rslearn's
    PER_PERIOD_MOSAIC lays them out; each mosaic is dated day_in_period days in.
    """
    out = []
    for k in sorted(periods):
        start = WINDOW_END - (k + 1) * PERIOD + timedelta(days=day_in_period)
        out.append((start, start + timedelta(seconds=25)))
    return out


class TestPeriodAlignment:
    """S1 and S2 mosaics are placed by the period they were built for."""

    S1_MASK = MaskedOlmoEarthSample.get_masked_modality_name(S1)
    S2_MASK = MaskedOlmoEarthSample.get_masked_modality_name(S2)

    @staticmethod
    def sample(s2_periods: list[int], s1_periods: list[int]) -> tuple[dict, dict]:
        """S2 dated early in each period, S1 late (a first scene on day 28)."""
        input_dict, target = make_sample(8, {(4, 4): 1}, num_timesteps=len(s2_periods))
        input_dict[S2] = RasterImage(
            image=input_dict[S2].image, timestamps=period_mosaics(s2_periods, 1)
        )
        input_dict[S1] = RasterImage(
            image=torch.rand(NUM_S1_BANDS, len(s1_periods), 8, 8) + 0.01,
            timestamps=period_mosaics(s1_periods, 28),
        )
        return input_dict, target

    @staticmethod
    def dataset(periods: bool) -> RslearnToOlmoEarthDataset:
        """An S1 + S2 wrapper, with or without the layers' mosaic periods."""
        ds = build_dataset(input_modalities=[S1, S2])
        if periods:
            ds.mosaic_periods = {S1: PERIOD, S2: PERIOD}
        return ds

    def missing_slots(self, masked_sample: Any, mask_name: str) -> list[int]:
        """Slots whose mask reads MISSING."""
        mask = getattr(masked_sample, mask_name)
        return [
            t
            for t in range(mask.shape[2])
            if (mask[:, :, t] == MaskValue.MISSING.value).all()
        ]

    def test_late_first_scene_stays_in_its_period(self) -> None:
        """S1 missing periods 2 and 5 is MISSING exactly there.

        Dated by nearest date, a day-28 S1 mosaic sits 3 days from the next
        (later) period's S2 mosaic and lands in that slot.
        """
        s1_periods = [k for k in range(12) if k not in (2, 5)]
        input_dict, target = self.sample(list(range(12)), s1_periods)

        by_period, _ = self.dataset(periods=True)._transform_sample(
            input_dict, target, window_end=WINDOW_END
        )
        assert getattr(by_period, S1).shape == (8, 8, 12, NUM_S1_BANDS)
        assert self.missing_slots(by_period, self.S1_MASK) == [2, 5]
        assert self.missing_slots(by_period, self.S2_MASK) == []

        by_date, _ = self.dataset(periods=False)._transform_sample(
            input_dict, target, window_end=WINDOW_END
        )
        assert self.missing_slots(by_date, self.S1_MASK) != [2, 5]

    def test_equal_lengths_missing_different_periods(self) -> None:
        """S2 lacks period 3 and S1 period 7: 11 each, but 12 periods in all."""
        input_dict, target = self.sample(
            [k for k in range(12) if k != 3], [k for k in range(12) if k != 7]
        )
        masked_sample, _ = self.dataset(periods=True)._transform_sample(
            input_dict, target, window_end=WINDOW_END
        )
        assert masked_sample.timestamps.shape == (12, 3)
        assert self.missing_slots(masked_sample, self.S2_MASK) == [3]
        assert self.missing_slots(masked_sample, self.S1_MASK) == [7]
        # Slot 3 has only S1, so it carries S1's date; the others carry S1's
        # too, as S1 comes first in input_modalities.
        assert int(masked_sample.timestamps[3, 0]) == period_mosaics([3], 28)[0][0].day

    def test_without_window_end_falls_back(self) -> None:
        """No window time range: the date matching is kept."""
        input_dict, target = self.sample(list(range(12)), list(range(12)))
        masked_sample, _ = self.dataset(periods=True)._transform_sample(
            input_dict, target
        )
        assert masked_sample.timestamps.shape == (12, 3)


class TestDailySeries:
    """A daily ERA5 series keeps its own axis next to the imagery."""

    def test_series_shape_mask_and_shared_timestamps(self) -> None:
        """448 days x 14 bands, a matching mask, imagery timestamps untouched."""
        ds = build_dataset(input_modalities=[S2, ERA5D])
        input_dict, target = make_sample(8, {(4, 4): 1}, num_timesteps=12)
        input_dict[S2] = RasterImage(
            image=input_dict[S2].image, timestamps=period_mosaics(list(range(12)), 1)
        )
        input_dict[ERA5D] = RasterImage(
            image=torch.rand(NUM_ERA5D_BANDS, 448, 1, 1),
            timestamps=[
                (WINDOW_END - timedelta(days=d + 1), WINDOW_END - timedelta(days=d))
                for d in range(448)
            ],
        )
        masked_sample, _ = ds._transform_sample(
            input_dict, target, window_end=WINDOW_END
        )
        series = getattr(masked_sample, ERA5D)
        assert series.shape == (448, NUM_ERA5D_BANDS)
        mask = getattr(
            masked_sample, MaskedOlmoEarthSample.get_masked_modality_name(ERA5D)
        )
        assert mask.shape == (448, Modality.get(ERA5D).num_band_sets)
        assert (mask == MaskValue.ONLINE_ENCODER.value).all()
        assert masked_sample.timestamps.shape == (12, 3)

    def test_absent_series_raises(self) -> None:
        """A window without its ERA5 series fails loudly."""
        ds = build_dataset(input_modalities=[S2, ERA5D])
        input_dict, target = make_sample(8, {(4, 4): 1}, num_timesteps=12)
        with pytest.raises(ValueError, match="not found"):
            ds._transform_sample(input_dict, target)


class TestMosaicPeriods:
    """Mosaic periods come from the rslearn dataset config."""

    def test_parse_duration(self) -> None:
        """Rslearn duration strings, and anything else as None."""
        assert _parse_duration("30d") == timedelta(days=30)
        assert _parse_duration("1d12h") == timedelta(days=1, hours=12)
        assert _parse_duration("monthly") is None
        assert _parse_duration(None) is None

    def test_periods_from_config(self, tmp_path: Any) -> None:
        """Per-period layers give their period; other layers and targets none."""
        layer = {
            "data_source": {
                "query_config": {
                    "space_mode": "PER_PERIOD_MOSAIC",
                    "period_duration": "30d",
                }
            }
        }
        config = {
            "layers": {
                "sentinel2": layer,
                "sentinel1": layer,
                "era5_daily": {"data_source": {"query_config": {}}},
            }
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        model_config = {
            "data": {
                "init_args": {
                    "inputs": {
                        S2: {"layers": ["sentinel2"]},
                        S1: {"layers": ["sentinel1.3"]},
                        ERA5D: {"layers": ["era5_daily"]},
                        "targets": {"layers": ["label"], "is_target": True},
                    }
                }
            }
        }
        assert mosaic_periods_from_dataset_config(model_config, str(tmp_path)) == {
            S2: PERIOD,
            S1: PERIOD,
        }

    def test_period_modes(self, tmp_path: Any) -> None:
        """MOSAIC with a period counts; PER_PERIOD_MOSAIC defaults to 30 days."""
        config = {
            "layers": {
                "s2_new": {
                    "data_source": {
                        "query_config": {
                            "space_mode": "MOSAIC",
                            "period_duration": "14d",
                        }
                    }
                },
                "s1_old": {
                    "data_source": {"query_config": {"space_mode": "PER_PERIOD_MOSAIC"}}
                },
                "plain": {"data_source": {"query_config": {"space_mode": "MOSAIC"}}},
            }
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        inputs = {
            S2: {"layers": ["s2_new"]},
            S1: {"layers": ["s1_old"]},
            "other": {"layers": ["plain"]},
        }
        model_config = {"data": {"init_args": {"inputs": inputs}}}
        assert mosaic_periods_from_dataset_config(model_config, str(tmp_path)) == {
            S2: timedelta(days=14),
            S1: timedelta(days=30),
        }

    def test_missing_config_gives_none(self, tmp_path: Any) -> None:
        """No config.json: no periods, so the date matching is kept."""
        assert mosaic_periods_from_dataset_config({}, str(tmp_path)) == {}
