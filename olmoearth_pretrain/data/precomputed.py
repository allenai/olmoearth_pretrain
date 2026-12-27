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
        fd = os.open(values_path, os.O_RDONLY)
        return _Store(idx, fd, offset, tuple(shape[1:]), dtype)

    def _read_row(self, store: _Store, pos: int) -> np.ndarray:
        row_bytes = store.row_bytes
        buf = os.pread(store.fd, row_bytes, store.offset + pos * row_bytes)
        if len(buf) != row_bytes:
            raise OSError(f"{self.spec.name}: short read of row {pos}")
        return np.frombuffer(buf, dtype=store.dtype).reshape(store.row_shape)

    def _read_image_rows(
        self, store: _Store, pos: int, start: int, stop: int
    ) -> np.ndarray:
        """Image rows ``start:stop`` of sample ``pos`` (one pread: rows are contiguous)."""
        width_bytes = store.row_bytes // store.row_shape[0]
        n = (stop - start) * width_bytes
        buf = os.pread(
            store.fd, n, store.offset + pos * store.row_bytes + start * width_bytes
        )
        if len(buf) != n:
            raise OSError(f"{self.spec.name}: short read of row {pos}")
        return np.frombuffer(buf, dtype=store.dtype).reshape(
            (stop - start, *store.row_shape[1:])
        )

    def locate(self, index: int, height: int, width: int) -> StoredCrop | None:
        """A lazy ``StoredCrop`` of H5 sample index (nothing read yet), or None.

        For ``min_valid_fraction == 0`` only: a sample whose pixels are all unlabelled
        is not detected here and decodes to all ``fill_value`` instead of being missing.
        Cropping the result and then calling ``read`` reads only the cropped rows.
        """
        if self.config.min_valid_fraction > 0:
            raise ValueError("locate needs min_valid_fraction == 0")
        if self._store is None:
            self._store = self._open()
        store = self._store
        pos = int(np.searchsorted(store.idx, index))
        if pos == len(store.idx) or store.idx[pos] != index:
            return None
        if store.row_shape[:2] != (height, width):
            raise ValueError(
                f"{self.spec.name}: sample {index} has shape {store.row_shape[:2]}, "
                f"expected {(height, width)}"
            )
        return StoredCrop(self, pos, slice(0, height), slice(0, width))

    def get_stored(self, index: int, height: int, width: int) -> np.ndarray | None:
        """Stored values [H, W, 1, C] (store dtype) for H5 sample index, or None.

        None if the sample is not in the store or has too few labelled pixels.
        height and width are the sample's grid at this modality's resolution.
        ``decode`` turns the result (or any crop of it) into float32 values; the
        dataset crops first, so only the crop is converted.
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
        valid = self._valid(v)
        if valid.mean() < self.config.min_valid_fraction or not valid.any():
            return None
        return v[:, :, None, :]

    def _valid(self, v: np.ndarray) -> np.ndarray:
        """Labelled-pixel mask over the leading spatial axes of stored values."""
        nodata = self.config.nodata
        if nodata is None:
            return np.ones(v.shape[:-1], dtype=bool)
        if np.isnan(nodata):
            return ~np.isnan(v).any(axis=-1)
        return (v != nodata).all(axis=-1)

    def decode(self, stored: np.ndarray) -> np.ndarray:
        """Float32 values of stored values: scaled, unlabelled pixels = fill_value."""
        cfg = self.config
        out = stored.astype(np.float32)
        if cfg.scale != 1.0:
            out *= np.float32(cfg.scale)
        if cfg.nodata is not None:
            invalid = ~self._valid(stored)
            if invalid.any():
                out[invalid] = cfg.fill_value
        return out

    def get(self, index: int, height: int, width: int) -> np.ndarray | None:
        """Values [H, W, 1, C] for H5 sample index, or None if it has no labels.

        height and width are the sample's grid at this modality's resolution.
        """
        stored = self.get_stored(index, height, width)
        return None if stored is None else self.decode(stored)


class StoredCrop:
    """A precomputed sample not read yet: the store row and the crop taken so far.

    Supports the ``x[rows, cols]`` slicing the dataset's subsetting applies to static
    spatial modalities and ``shape`` ([h, w, 1, C]); ``read`` then reads only the
    cropped image rows, so a crop of a 128 x 128 x 128 int8 tile reads ``h / 128`` of
    its 2 MB.
    """

    def __init__(
        self, modality: PrecomputedModality, pos: int, rows: slice, cols: slice
    ) -> None:
        """Crop ``rows`` x ``cols`` (unit-step slices with explicit bounds) of row pos."""
        self.modality = modality
        self.pos = pos
        self.rows = rows
        self.cols = cols

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """[h, w, 1, C] of the crop."""
        store = self.modality._store
        assert store is not None
        num_bands = 1 if len(store.row_shape) == 2 else store.row_shape[-1]
        return (
            self.rows.stop - self.rows.start,
            self.cols.stop - self.cols.start,
            1,
            num_bands,
        )

    @staticmethod
    def _compose(outer: slice, inner: slice) -> slice:
        start, stop, step = inner.indices(outer.stop - outer.start)
        if step != 1:
            raise ValueError("StoredCrop supports unit-step slices only")
        return slice(outer.start + start, outer.start + max(start, stop))

    def __getitem__(self, key: Any) -> StoredCrop:
        """The crop ``self[rows, cols]`` (trailing full slices are allowed)."""
        if not isinstance(key, tuple):
            key = (key,)
        if not all(isinstance(k, slice) for k in key) or len(key) > 4:
            raise TypeError(f"StoredCrop supports slices only, got {key!r}")
        for k in key[2:]:
            if k != slice(None):
                raise ValueError("StoredCrop crops the spatial axes only")
        rows = self._compose(self.rows, key[0])
        cols = self._compose(self.cols, key[1]) if len(key) > 1 else self.cols
        return StoredCrop(self.modality, self.pos, rows, cols)

    def read(self) -> np.ndarray:
        """Stored values [h, w, 1, C] of the crop (store dtype)."""
        store = self.modality._store
        assert store is not None
        v = self.modality._read_image_rows(
            store, self.pos, self.rows.start, self.rows.stop
        )
        if v.ndim == 2:
            v = v[:, :, None]
        return v[:, self.cols, None, :]
