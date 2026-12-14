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
    """

    path: str
    scale: float = 1.0
    nodata: float | None = None
    fill_value: float = MISSING_VALUE
    min_valid_fraction: float = 0.0


class _Store(NamedTuple):
    """An opened store: its sample index and where values.npy's rows are."""

    idx: np.ndarray
    fd: int
    offset: int
    row_shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def row_bytes(self) -> int:
        """Bytes per row of values.npy."""
        return int(np.prod(self.row_shape)) * self.dtype.itemsize


def _read_npy_header(path: str) -> tuple[tuple[int, ...], np.dtype, bool, int]:
    """Shape, dtype, Fortran order and data offset of a .npy file."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(f)
        return shape, dtype, fortran_order, f.tell()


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
        shape, dtype, fortran_order, offset = _read_npy_header(values_path)
        if fortran_order:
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
        fd = os.open(values_path, os.O_RDONLY)
        store = _Store(idx, fd, offset, tuple(shape[1:]), dtype)
        if os.fstat(fd).st_size < offset + shape[0] * store.row_bytes:
            os.close(fd)
            raise ValueError(f"{name}: {VALUES_FILE} is shorter than its header says")
        return store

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
