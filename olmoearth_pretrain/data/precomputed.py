"""Per-sample modality arrays computed outside the H5 files (e.g. BlueTopo depth)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, NamedTuple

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
        path: Local directory with idx.npy and values.npy (C order, as np.save writes).
        scale: Stored values are multiplied by this (e.g. 0.1 for decimetres to metres).
        nodata: Stored value marking an unlabelled pixel, if any.
        fill_value: Value written to unlabelled pixels. MISSING_VALUE suits pixel-level
            losses that skip missing pixels (the supervision head). As a latent-MIM
            target, use a value outside the data range instead: token masks only look
            at one pixel per patch, so MISSING_VALUE would reach the encoder.
        min_valid_fraction: Samples with a smaller fraction of labelled pixels are
            treated as missing the modality.
        sample_index_map_file: Optional .npy [N] giving, for each sample index of the
            H5 dataset being read, the sample index idx.npy uses for it (-1 = none).
            For a store built against another H5 conversion of the same samples.
    """

    path: str
    scale: float = 1.0
    nodata: float | None = None
    fill_value: float = MISSING_VALUE
    min_valid_fraction: float = 0.0
    sample_index_map_file: str | None = None


class _Store(NamedTuple):
    """An opened store: its sample index and where values.npy's rows are."""

    idx: np.ndarray
    index_map: np.ndarray | None
    fd: int
    offset: int
    row_shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def row_bytes(self) -> int:
        """Bytes per row of values.npy."""
        return int(np.prod(self.row_shape)) * self.dtype.itemsize


class PrecomputedModality:
    """Reads a PrecomputedModalityConfig's samples, one pread per sample.

    Rows are read with pread rather than through a memory map: on a network
    filesystem a page fault reads ahead far more than one row (on WEKA, random 2 MB
    rows were ~10x slower through a map), which starves the dataloader.
    """

    def __init__(self, name: str, config: PrecomputedModalityConfig) -> None:
        """Check the modality can be precomputed; the store is opened on first use."""
        spec = Modality.get(name)
        if not spec.is_spatial or spec.is_multitemporal:
            raise ValueError(f"Precomputed modality {name} must be spatial and static")
        self.spec = spec
        self.config = config
        self._store: _Store | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop the opened store so dataloader workers open their own."""
        state = self.__dict__.copy()
        state["_store"] = None
        return state

    def _open(self) -> _Store:
        root = UPath(self.config.path)
        name = self.spec.name
        if root.protocol not in ("", "file"):
            raise ValueError(f"{name}: precomputed stores must be local, got {root}")
        idx = np.load(root / INDEX_FILE)
        values_path = os.fspath(root / VALUES_FILE)
        # Only for the header: mapping the file reads none of its data.
        values = np.load(values_path, mmap_mode="r")
        shape, dtype, offset = values.shape, values.dtype, values.offset
        c_order = values.flags.c_contiguous
        del values
        if not c_order:
            raise ValueError(f"{name}: {VALUES_FILE} must be in C order")
        if idx.ndim != 1 or len(idx) != shape[0]:
            raise ValueError(
                f"{name}: {INDEX_FILE} has shape {idx.shape} but {VALUES_FILE} has "
                f"{shape[0]} samples"
            )
        if len(idx) > 1 and not np.all(np.diff(idx) > 0):
            raise ValueError(f"{name}: {INDEX_FILE} must be sorted and unique")
        num_bands = 1 if len(shape) == 3 else shape[-1]
        if len(shape) not in (3, 4) or num_bands != self.spec.num_bands:
            raise ValueError(
                f"{name}: {VALUES_FILE} has shape {shape}, expected "
                f"[M, H, W] or [M, H, W, {self.spec.num_bands}]"
            )
        index_map = None
        if self.config.sample_index_map_file is not None:
            index_map = np.load(self.config.sample_index_map_file)
            if index_map.ndim != 1:
                raise ValueError(f"{name}: sample_index_map_file must be 1-D")
        fd = os.open(values_path, os.O_RDONLY)
        return _Store(idx, index_map, fd, offset, tuple(shape[1:]), dtype)

    def _read_row(self, store: _Store, pos: int) -> np.ndarray:
        row_bytes = store.row_bytes
        buf = os.pread(store.fd, row_bytes, store.offset + pos * row_bytes)
        if len(buf) != row_bytes:
            raise OSError(f"{self.spec.name}: short read of row {pos}")
        return np.frombuffer(buf, dtype=store.dtype).reshape(store.row_shape)

    def get(self, index: int, height: int, width: int) -> np.ndarray | None:
        """Values [H, W, 1, C] for H5 sample index, or None if it has no labels.

        height and width are the sample's grid at this modality's resolution.
        """
        if self._store is None:
            self._store = self._open()
        store = self._store
        if store.index_map is not None:
            if index >= len(store.index_map) or store.index_map[index] < 0:
                return None
            index = int(store.index_map[index])
        pos = int(np.searchsorted(store.idx, index))
        if pos == len(store.idx) or store.idx[pos] != index:
            return None
        v = self._read_row(store, pos)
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
