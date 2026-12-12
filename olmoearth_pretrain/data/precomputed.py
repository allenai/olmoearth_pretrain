"""Per-sample modality arrays computed outside the H5 files (e.g. BlueTopo depth)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from upath import UPath

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality

INDEX_FILE = "idx.npy"
VALUES_FILE = "values.npy"


@dataclass
class PrecomputedModalityConfig(Config):
    """A static spatial modality stored as arrays alongside an H5 dataset.

    path holds idx.npy (sorted, unique H5 sample indices [M]) and values.npy ([M, H, W]
    or [M, H, W, C], on each sample's grid for the modality). Samples not in idx.npy
    are treated as missing the modality.

    Args:
        path: Directory with idx.npy and values.npy.
        scale: Stored values are multiplied by this (e.g. 0.1 for decimetres to metres).
        nodata: Stored value marking an unlabelled pixel, if any. NaN is allowed (a
            pixel is unlabelled if any of its channels is NaN).
        fill_value: Value written to unlabelled pixels. MISSING_VALUE suits pixel-level
            losses that skip missing pixels (the supervision head). As a latent-MIM
            target, use a value outside the data range instead: token masks only look
            at one pixel per patch, so MISSING_VALUE would reach the encoder.
        min_valid_fraction: Samples with a smaller fraction of labelled pixels are
            treated as missing the modality.
    """

    path: str
    scale: float = 1.0
    nodata: float | None = None
    fill_value: float = MISSING_VALUE
    min_valid_fraction: float = 0.0


class PrecomputedModality:
    """Lazily memory-maps a PrecomputedModalityConfig's arrays and looks up samples."""

    def __init__(self, name: str, config: PrecomputedModalityConfig) -> None:
        """Check the modality can be precomputed; the arrays are opened on first use."""
        spec = Modality.get(name)
        if not spec.is_spatial or spec.is_multitemporal:
            raise ValueError(f"Precomputed modality {name} must be spatial and static")
        self.spec = spec
        self.config = config
        self._arrays: tuple[np.ndarray, np.ndarray] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop the opened arrays so dataloader workers don't receive copies of them."""
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def _load(self) -> tuple[np.ndarray, np.ndarray]:
        root = UPath(self.config.path)
        idx = np.load(root / INDEX_FILE)
        values = np.load(root / VALUES_FILE, mmap_mode="r")
        name = self.spec.name
        if idx.ndim != 1 or len(idx) != len(values):
            raise ValueError(
                f"{name}: {INDEX_FILE} has shape {idx.shape} but {VALUES_FILE} has "
                f"{len(values)} samples"
            )
        if len(idx) > 1 and not np.all(np.diff(idx) > 0):
            raise ValueError(f"{name}: {INDEX_FILE} must be sorted and unique")
        num_bands = 1 if values.ndim == 3 else values.shape[-1]
        if values.ndim not in (3, 4) or num_bands != self.spec.num_bands:
            raise ValueError(
                f"{name}: {VALUES_FILE} has shape {values.shape}, expected "
                f"[M, H, W] or [M, H, W, {self.spec.num_bands}]"
            )
        return idx, values

    def get(self, index: int, height: int, width: int) -> np.ndarray | None:
        """Values [H, W, 1, C] for H5 sample index, or None if it has no labels.

        height and width are the sample's grid at this modality's resolution.
        """
        if self._arrays is None:
            self._arrays = self._load()
        idx, values = self._arrays
        pos = int(np.searchsorted(idx, index))
        if pos == len(idx) or idx[pos] != index:
            return None
        v = np.asarray(values[pos])
        if v.ndim == 2:
            v = v[:, :, None]
        if v.shape[:2] != (height, width):
            raise ValueError(
                f"{self.spec.name}: sample {index} has shape {v.shape[:2]}, expected "
                f"{(height, width)}"
            )
        cfg = self.config
        valid = np.ones(v.shape[:2], dtype=bool)
        if cfg.nodata is not None and np.isnan(cfg.nodata):
            valid = ~np.isnan(v).any(axis=-1)
        elif cfg.nodata is not None:
            valid = (v != cfg.nodata).all(axis=-1)
        if valid.mean() < cfg.min_valid_fraction or not valid.any():
            return None
        out = np.where(
            valid[:, :, None], v.astype(np.float32) * cfg.scale, cfg.fill_value
        )
        return out[:, :, None, :]
