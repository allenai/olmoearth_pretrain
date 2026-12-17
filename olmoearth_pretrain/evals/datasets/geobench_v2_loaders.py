"""Custom dataloaders for GeoBench v2, replacing the GeoBenchV2 package dependency.

Each dataset class reads directly from .tortilla files via tacoreader + rasterio/h5py
and returns raw (un-normalized) tensors in the same dict-key format expected by
_sample_to_olmoearth / _extract_label in geobench_v2_dataset.py.
"""

from __future__ import annotations

import calendar
import os
from typing import Any

import numpy as np
import rasterio
import tacoreader
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _raster_f32(row: Any, idx: int) -> torch.Tensor:
    """Read rasterio subfile → float32 (C, H, W)."""
    with rasterio.open(row.read(idx)) as src:
        return torch.from_numpy(src.read().astype(np.float32))


def _raster_i64(row: Any, idx: int) -> torch.Tensor:
    """Read rasterio subfile → int64 (C, H, W)."""
    with rasterio.open(row.read(idx)) as src:
        return torch.from_numpy(src.read().astype(np.int64))


def _resize(x: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    """Resize a (C, H, W) tensor to (size, size)."""
    return F.interpolate(
        x.unsqueeze(0),
        size=(size, size),
        mode=mode,
        align_corners=False if mode == "bilinear" else None,
    ).squeeze(0)


class _BaseGeobenchDataset(Dataset):
    """Loads a .tortilla index, filters by split, provides helpers."""

    TORTILLA: list[str]
    band_order: Any  # consumed by _sample_to_olmoearth

    def __init__(self, root: str, split: str) -> None:
        """Load tortilla file(s) and filter rows to the requested split."""
        names = list(self.TORTILLA)
        paths = [os.path.join(root, n) for n in names]
        df = tacoreader.load(paths)
        if split in ("val", "valid"):
            split = "validation"
        self._df = df[df["tortilla:data_split"] == split].reset_index(drop=True)

    def __len__(self) -> int:
        """Return number of samples in the split."""
        return len(self._df)


class BurnScarsDataset(_BaseGeobenchDataset):
    """HLS Burn Scars: 6-band S2 → segmentation (0=bg, 1=burn; -1=no-data ignored)."""

    TORTILLA = ["geobench_burn_scars.tortilla"]
    band_order = {"s2": ["B02", "B03", "B04", "B8A", "B11", "B12"]}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        image = _raster_f32(row, 0)
        mask = _raster_i64(row, 1).squeeze(0)
        return {"image": image, "mask": mask}


# N/A→-1 (ignored), rock→0, glacier→1, ocean/ice melange→2
_CAFFE_CLASS_MAP = torch.tensor([-1, 0, 1, 2])


class CaFFeDataset(_BaseGeobenchDataset):
    """Calving Front: grayscale → segmentation (3 classes + ignore)."""

    TORTILLA = ["geobench_caffe.tortilla"]
    band_order = ["gray"]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        image = _raster_f32(row, 0)
        mask = _CAFFE_CLASS_MAP[_raster_i64(row, 1).squeeze(0)]
        return {"image": image, "mask": mask}


class CloudSen12Dataset(_BaseGeobenchDataset):
    """CloudSen12: 12-band S2 → cloud segmentation (4 classes)."""

    TORTILLA = ["geobench_cloudsen12.tortilla"]
    # tortilla has 14 bands (12 S2 + B10 cirrus + cloud prob); truncation to 12 happens in _sample_to_olmoearth
    band_order = {
        "s2": [
            "B01",
            "B02",
            "B03",
            "B04",
            "B05",
            "B06",
            "B07",
            "B08",
            "B8A",
            "B09",
            "B11",
            "B12",
        ]
    }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        image = _raster_f32(row, 0)  # (14, H, W)
        mask = _raster_i64(row, 1).squeeze(0)
        return {"image": image, "mask": mask}


class SpaceNet7Dataset(_BaseGeobenchDataset):
    """SpaceNet7: 4-band PlanetScope (RGBN) → building segmentation."""

    TORTILLA = ["geobench_spacenet7.tortilla"]
    band_order = {"s2": ["red", "green", "blue", "nir"]}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        image = _raster_f32(row, 0)
        mask = _raster_i64(row, 1).squeeze(0) + 1  # shift: background → class 1
        return {"image": image, "mask": mask}


class SpaceNet2Dataset(_BaseGeobenchDataset):
    """SpaceNet2: WorldView-2 (8-band) + panchromatic (1-band) → building seg."""

    TORTILLA = ["geobench_spacenet2.tortilla"]
    band_order = {
        "worldview": [
            "coastal",
            "blue",
            "green",
            "yellow",
            "red",
            "red_edge",
            "nir1",
            "nir2",
        ],
        "pan": ["pan"],
    }
    TARGET_SIZE = 512  # raw tiles are 650×650; resize to match config height_width

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        image_worldview = _raster_f32(row, 0)
        image_pan = _raster_f32(row, 1)
        mask = _raster_i64(row, 2).squeeze(0) + 1  # shift: background → class 1

        if image_worldview.shape[-1] != self.TARGET_SIZE:
            image_worldview = _resize(image_worldview, self.TARGET_SIZE)
            image_pan = _resize(image_pan, self.TARGET_SIZE)
            mask = (
                _resize(mask.unsqueeze(0).float(), self.TARGET_SIZE, mode="nearest")
                .squeeze(0)
                .long()
            )

        return {
            "image_worldview": image_worldview,
            "image_pan": image_pan,
            "mask": mask,
        }


_TREESATAI_CLASSES = [
    "Abies",
    "Acer",
    "Alnus",
    "Betula",
    "Cleared",
    "Fagus",
    "Fraxinus",
    "Larix",
    "Picea",
    "Pinus",
    "Populus",
    "Prunus",
    "Pseudotsuga",
    "Quercus",
    "Tilia",
]
_TREESATAI_L2I = {c: i for i, c in enumerate(_TREESATAI_CLASSES)}


_BENV2_LABELS = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
]
_BENV2_L2I = {c: i for i, c in enumerate(_BENV2_LABELS)}


class TreeSatAIDataset(_BaseGeobenchDataset):
    """TreeSatAI: aerial (4-band) + S1 (3-band) + S2 (12-band) → 15-class multi-label."""

    TORTILLA = ["geobench_treesatai.tortilla"]
    band_order = {
        "aerial": ["red", "green", "blue", "nir"],
        "s1": ["vv", "vh", "vv/vh"],
        "s2": [
            "B02",
            "B03",
            "B04",
            "B08",
            "B05",
            "B06",
            "B07",
            "B8A",
            "B11",
            "B12",
            "B01",
            "B09",
        ],
    }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row_df = self._df.iloc[idx]
        row = self._df.read(idx)
        image_aerial = _raster_f32(row, 0)
        image_s1 = _raster_f32(row, 1)
        image_s2 = _raster_f32(row, 2)
        label = torch.zeros(len(_TREESATAI_CLASSES), dtype=torch.long)
        for name in row_df["species_labels"]:
            if name in _TREESATAI_L2I:
                label[_TREESATAI_L2I[name]] = 1
        return {
            "image_aerial": image_aerial,
            "image_s1": image_s1,
            "image_s2": image_s2,
            "label": label,
        }


class BENV2Dataset(_BaseGeobenchDataset):
    """BigEarthNet V2: S1 (2-band) + S2 (12-band) → 19-class multi-label."""

    TORTILLA = ["geobench_benv2.tortilla"]
    band_order = {
        "s1": ["VV", "VH"],
        "s2": [
            "B01",
            "B02",
            "B03",
            "B04",
            "B05",
            "B06",
            "B07",
            "B08",
            "B8A",
            "B09",
            "B11",
            "B12",
        ],
    }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row_df = self._df.iloc[idx]
        row = self._df.read(idx)
        image_s1 = _raster_f32(row, 0)
        image_s2 = _raster_f32(row, 1)
        label = torch.zeros(len(_BENV2_LABELS), dtype=torch.long)
        for name in row_df["labels"]:
            label[_BENV2_L2I[name]] = 1
        return {"image_s1": image_s1, "image_s2": image_s2, "label": label}


# No Water→0, Permanent Water→1, Flood→2, No Data/Invalid→-1 (ignored)
_KURO_SIWO_CLASS_MAP = torch.tensor([0, 1, 2, -1])


class KuroSiwoDataset(_BaseGeobenchDataset):
    """KuroSiwo: SAR (pre/post) + DEM → flood segmentation (3 classes + ignore)."""

    TORTILLA = ["geobench_kuro_siwo.tortilla"]
    band_order = {"sar": ["vv", "vh"], "dem": ["dem"]}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        # items: [0]=pre_1 SAR, [1]=pre_2 SAR, [2]=post SAR, [3]=DEM, [4]=mask
        image_pre_1 = _raster_f32(row, 0).nan_to_num(0.0)
        image_pre_2 = _raster_f32(row, 1).nan_to_num(0.0)
        image_post = _raster_f32(row, 2).nan_to_num(0.0)
        # nan_to_num handles float NaN from SRTM water nodata; clamp removes
        # SRTM int16 nodata sentinels (-32768) stored as float.
        image_dem = _raster_f32(row, 3).nan_to_num(0.0).clamp(min=-500.0)
        mask = _KURO_SIWO_CLASS_MAP[_raster_i64(row, 4).squeeze(0)]
        return {
            "image_pre_1": image_pre_1,
            "image_pre_2": image_pre_2,
            "image_post": image_post,
            "image_dem": image_dem,
            "mask": mask,
        }


# BioMassters stores one image per month of a Sep-Aug year; S2 months are often
# missing (cloud cover, winter darkness).
BIOMASSTERS_MONTHS = [9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8]
_MONTH_NAMES = {calendar.month_name[m]: m for m in range(1, 13)}


class BioMasstersDataset(_BaseGeobenchDataset):
    """BioMassters: monthly S1 (4-band) + S2 (10-band) time series → AGB regression.

    GEO-Bench-2 uses 7 timestamps: the first seven stored images of each
    modality. S1 covers all 12 months, but S2 is often missing, so its first
    seven images can run past March. We take the first ``NUM_TIME_STEPS``
    months (Sep-Aug order) that have an S2 image, which selects the same S2
    images, and read S1 at those months so both share one month axis, as
    (C, T, H, W). With fewer than seven S2 images, the earliest remaining
    months are added; their S2 is zero-filled and flagged False in
    ``s2_present`` (likewise ``s1_present``).
    """

    NUM_TIME_STEPS = 7

    TORTILLA = [
        "geobench_biomassters.0000.part.tortilla",
        "geobench_biomassters.0001.part.tortilla",
        "geobench_biomassters.0002.part.tortilla",
        "geobench_biomassters.0003.part.tortilla",
        "geobench_biomassters.0004.part.tortilla",
        "geobench_biomassters.0005.part.tortilla",
        "geobench_biomassters.0006.part.tortilla",
    ]
    band_order = {
        "s1": ["VV_asc", "VH_asc", "VV_desc", "VH_desc"],
        "s2": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
    }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        months = self._months_with_s2(row)
        image_s1, s1_present = self._monthly(row, "S1", months, num_bands=4)
        image_s1 = image_s1.nan_to_num(0.0)
        image_s1[image_s1 == -9999] = 0.0
        # S2 files may have 11 bands; keep 10
        image_s2, s2_present = self._monthly(row, "S2", months, num_bands=10)
        agbm_idx = row[row["modality"] == "AGBM"].index[0]
        mask = _raster_f32(row, agbm_idx).squeeze(0)
        return {
            "image_s1": image_s1,
            "image_s2": image_s2,
            "s1_present": s1_present,
            "s2_present": s2_present,
            "months": torch.tensor(months),
            "mask": mask,
        }

    @classmethod
    def _months_with_s2(cls, row: Any) -> list[int]:
        """First NUM_TIME_STEPS months with an S2 image, padded with the earliest others."""
        s2 = {_MONTH_NAMES[m] for m in row[row["modality"] == "S2"]["month"]}
        chosen = [m for m in BIOMASSTERS_MONTHS if m in s2][: cls.NUM_TIME_STEPS]
        rest = [m for m in BIOMASSTERS_MONTHS if m not in chosen]
        chosen += rest[: cls.NUM_TIME_STEPS - len(chosen)]
        return sorted(chosen, key=BIOMASSTERS_MONTHS.index)

    @staticmethod
    def _monthly(
        row: Any, modality: str, months: list[int], num_bands: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack one modality's monthly images on the given month axis → (C, T, H, W)."""
        sub = row[row["modality"] == modality]
        by_month = {_MONTH_NAMES[m]: i for i, m in zip(sub.index, sub["month"])}
        steps: list[torch.Tensor | None] = [
            _raster_f32(row, by_month[m])[:num_bands] if m in by_month else None
            for m in months
        ]
        shape = next((s.shape for s in steps if s is not None), (num_bands, 256, 256))
        present = torch.tensor([s is not None for s in steps])
        stacked = torch.stack(
            [s if s is not None else torch.zeros(shape) for s in steps], dim=1
        )
        return stacked, present


class FotwDataset(_BaseGeobenchDataset):
    """Fields of The World: bi-temporal 4-band RGBN → field boundary segmentation (3 classes)."""

    TORTILLA = ["geobench_fotw.tortilla"]
    # subfiles: [0]=image_a (RGBN), [1]=image_b (RGBN), [2]=instance map, [3]=semantic mask
    band_order = {"s2": ["red", "green", "blue", "nir"]}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        image = _raster_f32(row, 0)  # image_a: (4, H, W) RGBN uint16
        mask = _raster_i64(row, 3).squeeze(0)  # semantic mask
        # GeoBench2 m-fotw is 3 classes (0=bg, 1=field, 2=field-boundary); its
        # official pixel stats cover only ~94% of pixels. The remaining value 3
        # is unlabeled/out-of-AOI, so map it to the ignore index (matching the
        # nodata convention used for caffe/kuro_siwo) instead of feeding an
        # out-of-range target to the (num_classes=3) cross-entropy loss.
        mask[mask > 2] = -1  # SEGMENTATION_IGNORE_LABEL
        return {"image": image, "mask": mask}


class Flair2Dataset(_BaseGeobenchDataset):
    """FLAIR-2: 5-band aerial (RGBN + elevation) → 19-class land-cover segmentation."""

    TORTILLA = ["geobench_flair2.tortilla"]
    band_order = ["red", "green", "blue", "nir", "elevation"]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Load sample at idx."""
        row = self._df.read(idx)
        image = _raster_f32(row, 0)
        # Raw labels are 1-indexed (1–19); shift to 0-indexed then clamp classes
        # 13–19 into class 12 ("other"), matching GeoBench2's 13-class encoding.
        mask = (_raster_i64(row, 1).squeeze(0) - 1).clamp(max=12)
        return {"image": image, "mask": mask}


SLUG_TO_DATASET: dict[str, type[_BaseGeobenchDataset]] = {
    "benv2": BENV2Dataset,
    "biomassters": BioMasstersDataset,
    "burn_scars": BurnScarsDataset,
    "caffe": CaFFeDataset,
    "cloudsen12": CloudSen12Dataset,
    "flair2": Flair2Dataset,
    "fotw": FotwDataset,
    "kuro_siwo": KuroSiwoDataset,
    "spacenet2": SpaceNet2Dataset,
    "spacenet7": SpaceNet7Dataset,
    "treesatai": TreeSatAIDataset,
}
