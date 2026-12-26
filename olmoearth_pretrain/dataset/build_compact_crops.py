"""Build a compact crop set (see olmoearth_pretrain.data.compact_dataset).

For each of ``--num-rows`` H5 samples, taken in a seeded random order, read ONE
``--crop-px`` window at a seeded random position of the tile (only the H5 chunks the
window touches are decompressed) and write it, uncompressed, into one array per
modality. Rows are written in parallel chunks; each finished chunk leaves a part file,
so an interrupted build resumes where it stopped. ``finalize`` (run automatically at
the end) gathers the parts into the index arrays and writes meta.json.

Example::

    python -m olmoearth_pretrain.dataset.build_compact_crops --source SRC_H5_DIR
        --out OUT_DIR --num-rows 650000 --crop-px 32 --workers 64

Opt-in (default off; without them the build is the one before they existed):

* ``--plan-file PLAN.npz``: the rows' source samples (``source_index``) and windows
  (``crop_hw``, top-left pixels in the tile) come from this file instead of the seeded
  draw (e.g. windows chosen from the labels, ``scripts/fast_recipe/build_eucrop.py``).
* ``--sub-out DIR --sub-crop-px P``: from the same reads, also write a second set of
  ``P`` px windows (the plan's ``sub_crop_hw``, each inside its row's window), row for
  row (needs ``--plan-file``). Its ``meta.json`` names the main set (``sub_of``).
* ``--raw-side NAME``: also store the crop of the H5 dataset ``NAME`` (a single-band
  static map that is not a modality, e.g. ``eurocrops``) in its source dtype as
  ``raw_side/NAME.npy`` ``(rows, crop, crop, 1, 1)`` with ``raw_side/NAME_present.npy``
  (in both sets). It is not a modality: loaders do not read it; side-layer builders
  derive training-only labels from it.
* A plan file with ``source_dirs`` (H5 sample directories) and ``source_set`` (per row,
  an index into ``source_dirs``) reads each row from its own source (e.g. several H5
  pools of 128 px samples, ``scripts/fast_recipe/build_tropics.py``); ``source_index``
  is then the sample index within that source. ``--source`` must be one of the
  ``source_dirs``; ``meta.json`` lists them (``sources``) and the set's ``plan.npz``
  keeps ``source_set``.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import socket
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Any

import h5py

# hdf5 plugin is needed to decompress the data for certain compression types
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd

from olmoearth_pretrain.data.compact_dataset import (
    FORMAT_VERSION,
    INDEX_ARRAYS,
    INDEX_DIRNAME,
    META_FNAME,
    _npy_data_offset,
    modality_fname,
)
from olmoearth_pretrain.data.constants import MAX_SEQUENCE_LENGTH, Modality
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py

logger = logging.getLogger(__name__)

PLAN_FNAME = "plan.npz"
PARTS_DIRNAME = "parts"
RAW_SIDE_DIRNAME = "raw_side"

# The v1.3 training modalities: the encoded multitemporal ones and the decode-only maps.
DEFAULT_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
    Modality.WORLDCOVER.name,
    Modality.SRTM.name,
    Modality.OPENSTREETMAP_RASTER.name,
    Modality.WRI_CANOPY_HEIGHT_MAP.name,
    Modality.CDL.name,
    Modality.WORLDCEREAL.name,
]
# Dtypes of the source H5 arrays.
SOURCE_DTYPES = {
    Modality.SENTINEL2_L2A.name: "uint16",
    Modality.SENTINEL1.name: "float32",
    Modality.LANDSAT.name: "uint16",
    Modality.WORLDCOVER.name: "uint8",
    Modality.SRTM.name: "int32",
    Modality.OPENSTREETMAP_RASTER.name: "uint8",
    Modality.WRI_CANOPY_HEIGHT_MAP.name: "uint8",
    Modality.CDL.name: "uint8",
    Modality.WORLDCEREAL.name: "float32",
}
# Narrower stored dtypes. Each value is checked to convert back exactly (rows that do
# not are marked invalid), except float16, whose rounding error is recorded instead.
# Source dtypes of the H5 datasets --raw-side may store (others: float32).
RAW_SIDE_DTYPES = {"eurocrops": "uint16", "open_set": "uint16"}
DEFAULT_STORAGE_DTYPES = {
    Modality.SENTINEL1.name: "float16",
    Modality.SRTM.name: "int16",
    Modality.WORLDCEREAL.name: "int8",
}


@dataclass
class _ModalityLayout:
    name: str
    num_timesteps: int
    num_bands: int
    storage_dtype: np.dtype
    source_dtype: np.dtype

    @property
    def multitemporal(self) -> bool:
        return self.num_timesteps > 1


def _layouts(
    modalities: list[str], storage_dtypes: dict[str, str]
) -> list[_ModalityLayout]:
    layouts = []
    for name in modalities:
        spec = Modality.get(name)
        if spec.image_tile_size_factor != 1:
            raise ValueError(f"{name}: only base-resolution modalities are supported")
        if not (spec.is_spacetime_varying or spec.is_space_only_varying):
            raise ValueError(f"{name}: only spatial modalities are supported")
        source = np.dtype(SOURCE_DTYPES.get(name, "float32"))
        layouts.append(
            _ModalityLayout(
                name=name,
                num_timesteps=MAX_SEQUENCE_LENGTH if spec.is_spacetime_varying else 1,
                num_bands=spec.num_bands,
                storage_dtype=np.dtype(storage_dtypes.get(name, source)),
                source_dtype=source,
            )
        )
    return layouts


# What the workers need to build a chunk; set in each worker by _init_worker.
_JOB: dict[str, Any] = {}


def _init_worker(job: dict[str, Any]) -> None:
    _JOB.update(job)


def _convert(
    data: np.ndarray, layout: _ModalityLayout, stats: dict[str, Any]
) -> np.ndarray | None:
    """Data in the stored dtype, or None if it does not convert back exactly."""
    if data.dtype != layout.source_dtype:
        stats["dtype_mismatch"][layout.name] = (
            stats["dtype_mismatch"].get(layout.name, 0) + 1
        )
    out = data.astype(layout.storage_dtype)
    if layout.storage_dtype == data.dtype:
        return out
    if layout.storage_dtype == np.float16:
        back = out.astype(np.float32)
        source = data.astype(np.float32)
        if not np.array_equal(np.isfinite(back), np.isfinite(source)):
            return None
        finite = np.isfinite(source)
        if finite.any():
            err = float(np.abs(back[finite] - source[finite]).max())
            stats["f16_max_abs_err"] = max(stats["f16_max_abs_err"], err)
        return out
    if not np.array_equal(out.astype(data.dtype), data):
        return None
    return out


def _read_sample(
    path: str,
    k: int,
    crop_h: int,
    crop_w: int,
    bufs: dict[str, np.ndarray],
    index: dict[str, np.ndarray],
    stats: dict[str, Any],
    raw: dict[str, np.ndarray] | None = None,
    raw_present: dict[str, np.ndarray] | None = None,
) -> str | None:
    """Read one sample's crop into row k of the chunk buffers; an error string if invalid.

    ``raw`` / ``raw_present`` (``--raw-side``): buffers for the crops of further H5
    datasets, stored as they are.
    """
    crop_px: int = _JOB["crop_px"]
    tile_px: int = _JOB["tile_px"]
    layouts: list[_ModalityLayout] = _JOB["layouts"]
    multitemporal: list[str] = _JOB["multitemporal"]
    error: str | None = None
    with h5py.File(path, "r") as h5file:
        timestamps = h5file["timestamps"][()]
        num_timestamps = timestamps.shape[0]
        if num_timestamps > MAX_SEQUENCE_LENGTH or num_timestamps == 0:
            return f"{num_timestamps} timestamps"
        index["timestamps"][k, :num_timestamps] = timestamps
        index["num_timestamps"][k] = num_timestamps
        if "latlon" in h5file:
            index["latlon"][k] = h5file["latlon"][()]
        else:
            error = "no latlon"
        group_name = ConvertToH5py.missing_timesteps_mask_group_name
        mask_group = h5file[group_name] if group_name in h5file else None
        masks: dict[str, np.ndarray] = {}
        for j, name in enumerate(multitemporal):
            if mask_group is not None and name in mask_group:
                mask = mask_group[name][()].astype(bool)
                if mask.shape[0] != num_timestamps:
                    return f"{name} mask length {mask.shape[0]} != {num_timestamps}"
                masks[name] = mask
                index["has_mask"][k, j] = True
                index["masks"][k, j, :num_timestamps] = mask
        for i, layout in enumerate(layouts):
            if layout.name not in h5file:
                continue
            dataset = h5file[layout.name]
            if dataset.shape[:2] != (tile_px, tile_px):
                return f"{layout.name} shape {dataset.shape}"
            if dataset.shape[3] != layout.num_bands:
                return f"{layout.name} shape {dataset.shape}"
            data = dataset[crop_h : crop_h + crop_px, crop_w : crop_w + crop_px]
            converted = _convert(data, layout, stats)
            if converted is None:
                return f"{layout.name} not exact in {layout.storage_dtype}"
            index["present"][k, i] = True
            num_steps = data.shape[2]
            if not layout.multitemporal:
                if num_steps != 1:
                    return f"{layout.name} has {num_steps} timesteps"
                bufs[layout.name][k] = converted
                continue
            j = multitemporal.index(layout.name)
            if layout.name in masks:
                mask = masks[layout.name]
                if mask.all() and len(mask) == MAX_SEQUENCE_LENGTH:
                    # The H5 reader uses such data as is, so it must have 12 steps.
                    if num_steps != MAX_SEQUENCE_LENGTH:
                        return f"{layout.name}: full mask but {num_steps} timesteps"
                if int(mask.sum()) != num_steps:
                    stats["mask_count_mismatch"] += 1
                # OlmoEarthDataset._fill_missing_timesteps, on the uncropped timeline.
                present_slots = np.flatnonzero(mask)
                num_to_copy = min(len(present_slots), num_steps)
                slots = present_slots[:num_to_copy]
                bufs[layout.name][k][:, :, slots] = converted[:, :, :num_to_copy]
                index["filled"][k, j, slots] = True
            else:
                # Without a mask the H5 reader uses the data as is.
                if num_steps != MAX_SEQUENCE_LENGTH:
                    return f"{layout.name}: no mask and {num_steps} timesteps"
                bufs[layout.name][k] = converted
                index["filled"][k, j, :] = True
        for name in raw or {}:
            assert raw is not None and raw_present is not None
            if name not in h5file:
                continue
            dataset = h5file[name]
            if dataset.shape[:2] != (tile_px, tile_px) or dataset.shape[2:] != (1, 1):
                return f"raw side {name} shape {dataset.shape}"
            raw[name][k] = dataset[crop_h : crop_h + crop_px, crop_w : crop_w + crop_px]
            raw_present[name][k] = True
    return error


def _empty_index(num: int, num_modalities: int, num_mt: int) -> dict[str, np.ndarray]:
    t = MAX_SEQUENCE_LENGTH
    return {
        "present": np.zeros((num, num_modalities), dtype=bool),
        "timestamps": np.zeros((num, t, 3), dtype=np.int32),
        "num_timestamps": np.zeros((num,), dtype=np.int8),
        "has_mask": np.zeros((num, num_mt), dtype=bool),
        "masks": np.zeros((num, num_mt, t), dtype=bool),
        "filled": np.zeros((num, num_mt, t), dtype=bool),
        "latlon": np.zeros((num, 2), dtype=np.float32),
        "source_index": np.zeros((num,), dtype=np.int64),
        "crop_hw": np.zeros((num, 2), dtype=np.int16),
        "valid": np.ones((num,), dtype=bool),
    }


def _pwrite_rows(path: str, data: np.ndarray, start: int) -> None:
    """Write ``data`` as rows ``start ..`` of the .npy file at ``path``."""
    offset, _, _ = _npy_data_offset(path)
    row_bytes = data[0].nbytes
    fd = os.open(path, os.O_WRONLY)
    try:
        view = memoryview(np.ascontiguousarray(data)).cast("B")
        pos = 0
        while pos < len(view):
            pos += os.pwrite(fd, view[pos:], offset + start * row_bytes + pos)
    finally:
        os.close(fd)


def _build_chunk(bounds: tuple[int, int]) -> dict[str, Any]:
    """Build rows [start, stop): read, write the arrays, save the part file."""
    start, stop = bounds
    started = time.time()
    out_dir: str = _JOB["out_dir"]
    crop_px: int = _JOB["crop_px"]
    layouts: list[_ModalityLayout] = _JOB["layouts"]
    source_index: np.ndarray = _JOB["source_index"]
    crop_hw: np.ndarray = _JOB["crop_hw"]
    sources: list[str] | None = _JOB.get("sources")
    source_set: np.ndarray | None = _JOB.get("source_set")
    raw_side: dict[str, np.dtype] = _JOB.get("raw_side") or {}
    num = stop - start
    bufs = {
        layout.name: np.zeros(
            (num, crop_px, crop_px, layout.num_timesteps, layout.num_bands),
            dtype=layout.storage_dtype,
        )
        for layout in layouts
    }
    raw = {
        name: np.zeros((num, crop_px, crop_px, 1, 1), dtype=dtype)
        for name, dtype in raw_side.items()
    }
    raw_present = {name: np.zeros(num, dtype=bool) for name in raw_side}
    index = _empty_index(num, len(layouts), len(_JOB["multitemporal"]))
    stats: dict[str, Any] = {
        "f16_max_abs_err": 0.0,
        "mask_count_mismatch": 0,
        "dtype_mismatch": {},
    }
    errors = []
    for k in range(num):
        row = start + k
        src = int(source_index[row])
        index["source_index"][k] = src
        index["crop_hw"][k] = crop_hw[row]
        source_dir = (
            _JOB["source"] if sources is None else sources[int(source_set[row])]
        )
        path = os.path.join(
            source_dir, ConvertToH5py.sample_file_pattern.format(index=src)
        )
        error = None
        for attempt in range(3):
            try:
                error = _read_sample(
                    path,
                    k,
                    int(crop_hw[row, 0]),
                    int(crop_hw[row, 1]),
                    bufs,
                    index,
                    stats,
                    **({"raw": raw, "raw_present": raw_present} if raw_side else {}),
                )
                break
            except Exception as e:  # noqa: BLE001 - recorded per row
                error = f"{type(e).__name__}: {e}"
                time.sleep(1 + attempt)
        if error is not None:
            index["valid"][k] = False
            errors.append({"row": row, "source_index": src, "error": error})
    write_started = time.time()
    sets = [(out_dir, crop_px, bufs, raw, index)]
    sub = _JOB.get("sub")
    if sub is not None:
        # The sub-window set, sliced from the same reads (the window is inside).
        sub_px: int = sub["crop_px"]
        sub_hw: np.ndarray = sub["crop_hw"][start:stop]
        dh = sub_hw[:, 0].astype(np.int64) - crop_hw[start:stop, 0]
        dw = sub_hw[:, 1].astype(np.int64) - crop_hw[start:stop, 1]

        def window(a: np.ndarray, k: int) -> np.ndarray:
            return a[k, dh[k] : dh[k] + sub_px, dw[k] : dw[k] + sub_px]

        sub_bufs = {
            name: np.stack([window(a, k) for k in range(num)])
            for name, a in bufs.items()
        }
        sub_raw = {
            name: np.stack([window(a, k) for k in range(num)])
            for name, a in raw.items()
        }
        sub_index = {key: value.copy() for key, value in index.items()}
        sub_index["crop_hw"] = sub_hw.astype(np.int16)
        sets.append((sub["out_dir"], sub_px, sub_bufs, sub_raw, sub_index))
    for set_dir, _, set_bufs, set_raw, set_index in sets:
        for layout in layouts:
            _pwrite_rows(
                os.path.join(set_dir, modality_fname(layout.name)),
                set_bufs[layout.name],
                start,
            )
        for name, data in set_raw.items():
            _pwrite_rows(
                os.path.join(set_dir, RAW_SIDE_DIRNAME, f"{name}.npy"), data, start
            )
        part = os.path.join(set_dir, PARTS_DIRNAME, f"{start:09d}.npz")
        tmp = part + f".tmp{os.getpid()}.npz"
        extra = {f"raw_present_{name}": v for name, v in raw_present.items()}
        np.savez(tmp, start=start, stop=stop, **set_index, **extra)
        os.replace(tmp, part)
    return {
        "start": start,
        "stop": stop,
        "errors": errors,
        "stats": stats,
        "read_s": write_started - started,
        "write_s": time.time() - write_started,
    }


def plan(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """The source sample of each row and its crop's top-left pixel (seeded).

    With one window per sample, the rows are a seeded permutation of the samples and
    each row draws its window. With ``--windows-per-sample K > 1``, every sample gets
    K independent windows (one draw per (sample, window) pair) and the rows are a
    seeded permutation of the pairs. Either way any prefix of the rows is a uniform
    random subset.
    """
    if getattr(args, "plan_file", None):
        source_index, crop_hw, _ = plan_from_file(args)
        return source_index, crop_hw
    path = os.path.join(args.out, PLAN_FNAME)
    windows = args.windows_per_sample
    if os.path.exists(path):
        saved = np.load(path)
        if (
            int(saved["seed"]) != args.seed
            or int(saved["crop_px"]) != args.crop_px
            or int(saved.get("windows_per_sample", 1)) != windows
            or (
                args.num_rows is not None
                and len(saved["source_index"]) != args.num_rows
            )
        ):
            raise ValueError(f"{path} was made with other arguments")
        return saved["source_index"], saved["crop_hw"]
    metadata = pd.read_csv(
        os.path.join(args.source, ConvertToH5py.sample_metadata_fname)
    )
    num_source = len(metadata)
    rng = np.random.default_rng(args.seed)
    max_window = args.tile_px - args.crop_px + 1
    extra: dict[str, np.ndarray] = {}
    if windows == 1:
        order = rng.permutation(num_source)
        num_rows = args.num_rows if args.num_rows is not None else num_source
        source_index = order[:num_rows].astype(np.int64)
        crop_hw = rng.integers(0, max_window, size=(num_rows, 2)).astype(np.int16)
    else:
        num_pairs = num_source * windows
        # Pair p is window p % windows of sample p // windows.
        pair_crop_hw = rng.integers(0, max_window, size=(num_pairs, 2)).astype(np.int16)
        order = rng.permutation(num_pairs)
        num_rows = args.num_rows if args.num_rows is not None else num_pairs
        pair_index = order[:num_rows].astype(np.int64)
        source_index = pair_index // windows
        crop_hw = pair_crop_hw[pair_index]
        extra["pair_index"] = pair_index
    np.savez(
        path,
        seed=args.seed,
        crop_px=args.crop_px,
        num_source=num_source,
        windows_per_sample=windows,
        source_index=source_index,
        crop_hw=crop_hw,
        **extra,
    )
    return source_index, crop_hw


def plan_from_file(
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``--plan-file``: rows, windows (and sub windows) from the file, checked.

    Saves the plan as the set's ``plan.npz`` (and the sub set's, with its windows as
    ``crop_hw``); a resumed build must name the same file contents.
    """
    with np.load(args.plan_file) as f:
        saved = {key: f[key] for key in f.files}
    source_index = saved["source_index"].astype(np.int64)
    crop_hw = saved["crop_hw"].astype(np.int16)
    n = len(source_index)
    if crop_hw.shape != (n, 2):
        raise ValueError(f"{args.plan_file}: crop_hw shape {crop_hw.shape}")
    if "crop_px" in saved and int(saved["crop_px"]) != args.crop_px:
        raise ValueError(
            f"{args.plan_file} is for {int(saved['crop_px'])} px, not {args.crop_px}"
        )
    max_window = args.tile_px - args.crop_px
    if crop_hw.min() < 0 or crop_hw.max() > max_window:
        raise ValueError(f"{args.plan_file}: a window is outside the tile")
    if args.num_rows is not None and args.num_rows != n:
        raise ValueError(f"{args.plan_file} has {n} rows, not {args.num_rows}")
    sub_hw = None
    if args.sub_out:
        if "sub_crop_hw" not in saved:
            raise ValueError(f"--sub-out needs sub_crop_hw in {args.plan_file}")
        sub_hw = saved["sub_crop_hw"].astype(np.int16)
        if "sub_crop_px" in saved and int(saved["sub_crop_px"]) != args.sub_crop_px:
            raise ValueError(f"{args.plan_file}: sub_crop_px is not {args.sub_crop_px}")
        rel = sub_hw.astype(np.int64) - crop_hw
        if (
            sub_hw.shape != (n, 2)
            or rel.min() < 0
            or (rel.max() > args.crop_px - args.sub_crop_px)
        ):
            raise ValueError(f"{args.plan_file}: a sub window is outside its window")
    multi = {}
    if "source_dirs" in saved:
        dirs = [str(d) for d in saved["source_dirs"]]
        source_set = saved["source_set"].astype(np.int64)
        if (
            source_set.shape != (n,)
            or source_set.min() < 0
            or source_set.max() >= len(dirs)
        ):
            raise ValueError(f"{args.plan_file}: bad source_set")
        if os.path.abspath(args.source) not in [os.path.abspath(d) for d in dirs]:
            raise ValueError(f"--source is not one of {args.plan_file}'s source_dirs")
        multi = dict(source_dirs=np.array(dirs), source_set=source_set)
    for out, hw, px in [(args.out, crop_hw, args.crop_px)] + (
        [(args.sub_out, sub_hw, args.sub_crop_px)] if args.sub_out else []
    ):
        path = os.path.join(out, PLAN_FNAME)
        content = dict(
            **multi,
            plan_file=os.path.abspath(args.plan_file),
            crop_px=px,
            num_source=int(saved.get("num_source", -1)),
            windows_per_sample=1,
            seed=int(saved.get("seed", -1)),
            source_index=source_index,
            crop_hw=hw,
        )
        if os.path.exists(path):
            with np.load(path) as old:
                if not (
                    np.array_equal(old["source_index"], source_index)
                    and np.array_equal(old["crop_hw"], hw)
                    and int(old["crop_px"]) == px
                    and (
                        not multi
                        or np.array_equal(old["source_set"], multi["source_set"])
                    )
                ):
                    raise ValueError(f"{path} was made with another plan")
        else:
            os.makedirs(out, exist_ok=True)
            np.savez(path, **content)
    return source_index, crop_hw, sub_hw


def _create_arrays(
    out: str,
    num_rows: int,
    crop_px: int,
    layouts: list[_ModalityLayout],
    raw_side: dict[str, np.dtype],
) -> None:
    """The set's (and raw side) .npy files, made empty, or checked when they exist."""
    files = [
        (
            os.path.join(out, modality_fname(layout.name)),
            (num_rows, crop_px, crop_px, layout.num_timesteps, layout.num_bands),
            layout.storage_dtype,
        )
        for layout in layouts
    ]
    if raw_side:
        os.makedirs(os.path.join(out, RAW_SIDE_DIRNAME), exist_ok=True)
    files += [
        (
            os.path.join(out, RAW_SIDE_DIRNAME, f"{name}.npy"),
            (num_rows, crop_px, crop_px, 1, 1),
            np.dtype(dtype),
        )
        for name, dtype in raw_side.items()
    ]
    for path, shape, dtype in files:
        if os.path.exists(path):
            _, existing_shape, existing_dtype = _npy_data_offset(path)
            if existing_shape != shape or existing_dtype != dtype:
                raise ValueError(
                    f"{path} exists with {existing_shape} {existing_dtype}"
                )
            continue
        array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        del array


def build(args: argparse.Namespace) -> None:
    """Build (or resume) the set, then finalize it."""
    if args.sub_out and not args.plan_file:
        raise ValueError("--sub-out needs --plan-file (the sub windows)")
    os.makedirs(os.path.join(args.out, PARTS_DIRNAME), exist_ok=True)
    if args.sub_out:
        os.makedirs(os.path.join(args.sub_out, PARTS_DIRNAME), exist_ok=True)
    storage_dtypes = dict(DEFAULT_STORAGE_DTYPES)
    for item in args.storage_dtype or []:
        name, dtype = item.split("=")
        storage_dtypes[name] = dtype
    layouts = _layouts(args.modalities, storage_dtypes)
    raw_side = {
        name: np.dtype(RAW_SIDE_DTYPES.get(name, "float32"))
        for name in (args.raw_side or [])
    }
    sub_hw = None
    sources = source_set = None
    if args.plan_file:
        source_index, crop_hw, sub_hw = plan_from_file(args)
        with np.load(os.path.join(args.out, PLAN_FNAME)) as saved:
            if "source_dirs" in saved:
                sources = [str(d) for d in saved["source_dirs"]]
                source_set = saved["source_set"].astype(np.int64)
    else:
        source_index, crop_hw = plan(args)
    num_rows = len(source_index)
    _create_arrays(args.out, num_rows, args.crop_px, layouts, raw_side)
    if args.sub_out:
        _create_arrays(args.sub_out, num_rows, args.sub_crop_px, layouts, raw_side)
    job = dict(
        out_dir=args.out,
        source=args.source,
        crop_px=args.crop_px,
        tile_px=args.tile_px,
        layouts=layouts,
        multitemporal=[layout.name for layout in layouts if layout.multitemporal],
        source_index=source_index,
        crop_hw=crop_hw,
    )
    if raw_side:
        job["raw_side"] = raw_side
    if sources is not None:
        job["sources"] = sources
        job["source_set"] = source_set
    if args.sub_out:
        job["sub"] = dict(
            out_dir=args.sub_out, crop_px=args.sub_crop_px, crop_hw=sub_hw
        )
    done = {
        int(name.split(".")[0])
        for name in os.listdir(os.path.join(args.out, PARTS_DIRNAME))
        if name.endswith(".npz") and ".tmp" not in name
    }
    if args.sub_out:
        # A chunk is done when both sets have its part file.
        done &= {
            int(name.split(".")[0])
            for name in os.listdir(os.path.join(args.sub_out, PARTS_DIRNAME))
            if name.endswith(".npz") and ".tmp" not in name
        }
    chunks = [
        (start, min(start + args.chunk_rows, num_rows))
        for start in range(0, num_rows, args.chunk_rows)
        if start not in done
    ]
    logger.info(f"{len(chunks)} chunks to build ({len(done)} done), {num_rows} rows")
    started = time.time()
    rows_done = 0
    log_path = os.path.join(args.out, "build_log.jsonl")
    # spawn: the parent may have threads (torch is imported), which fork does not mix
    # well with.
    with (
        mp.get_context("spawn").Pool(
            args.workers, initializer=_init_worker, initargs=(job,)
        ) as pool,
        open(log_path, "a") as log,
    ):
        for i, result in enumerate(pool.imap_unordered(_build_chunk, chunks)):
            rows_done += result["stop"] - result["start"]
            log.write(json.dumps(result) + "\n")
            if i % 20 == 0 or i == len(chunks) - 1:
                elapsed = time.time() - started
                log.flush()
                logger.info(
                    f"{rows_done}/{sum(b - a for a, b in chunks)} rows, "
                    f"{rows_done / max(elapsed, 1e-9):.0f} rows/s, {elapsed:.0f} s"
                )
    build_seconds = time.time() - started
    finalize(args, layouts, build_seconds)
    if args.sub_out:
        finalize(
            args,
            layouts,
            build_seconds,
            out=args.sub_out,
            crop_px=args.sub_crop_px,
            log_dir=args.out,
            sub_of=args.out,
        )


def finalize(
    args: argparse.Namespace,
    layouts: list[_ModalityLayout],
    build_seconds: float,
    out: str | None = None,
    crop_px: int | None = None,
    log_dir: str | None = None,
    sub_of: str | None = None,
) -> None:
    """Gather the part files into the index arrays and write meta.json.

    ``out`` / ``crop_px`` (default ``--out`` / ``--crop-px``): the set to finalize (the
    sub-window set of ``--sub-out``, whose build log is the main set's, ``log_dir``).
    """
    out = args.out if out is None else out
    crop_px = args.crop_px if crop_px is None else crop_px
    log_dir = out if log_dir is None else log_dir
    if args.plan_file:
        with np.load(os.path.join(out, PLAN_FNAME)) as saved:
            source_index = saved["source_index"]
    else:
        source_index, _ = plan(args)
    num_rows = len(source_index)
    multitemporal = [layout.name for layout in layouts if layout.multitemporal]
    index = _empty_index(num_rows, len(layouts), len(multitemporal))
    raw_names = list(args.raw_side or [])
    raw_present = {name: np.zeros(num_rows, dtype=bool) for name in raw_names}
    parts_dir = os.path.join(out, PARTS_DIRNAME)
    covered = np.zeros(num_rows, dtype=bool)
    for name in sorted(os.listdir(parts_dir)):
        if not name.endswith(".npz") or ".tmp" in name:
            continue
        with np.load(os.path.join(parts_dir, name)) as part:
            start, stop = int(part["start"]), int(part["stop"])
            for key in INDEX_ARRAYS:
                index[key][start:stop] = part[key]
            for raw_name in raw_names:
                raw_present[raw_name][start:stop] = part[f"raw_present_{raw_name}"]
            covered[start:stop] = True
    if not covered.all():
        raise RuntimeError(f"{(~covered).sum()} rows have no part file")
    if not np.array_equal(index["source_index"], source_index):
        raise RuntimeError("part files do not match the plan")
    os.makedirs(os.path.join(out, INDEX_DIRNAME), exist_ok=True)
    for key in INDEX_ARRAYS:
        np.save(os.path.join(out, INDEX_DIRNAME, f"{key}.npy"), index[key])
    for raw_name in raw_names:
        np.save(
            os.path.join(out, RAW_SIDE_DIRNAME, f"{raw_name}_present.npy"),
            raw_present[raw_name],
        )

    errors: list[dict[str, Any]] = []
    f16_max_abs_err = 0.0
    mask_count_mismatch = 0
    dtype_mismatch: dict[str, int] = {}
    read_s = write_s = 0.0
    log_path = os.path.join(log_dir, "build_log.jsonl")
    seen = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                result = json.loads(line)
                if result["start"] in seen:
                    continue
                seen.add(result["start"])
                errors.extend(result["errors"])
                f16_max_abs_err = max(
                    f16_max_abs_err, result["stats"]["f16_max_abs_err"]
                )
                mask_count_mismatch += result["stats"]["mask_count_mismatch"]
                for name, count in result["stats"]["dtype_mismatch"].items():
                    dtype_mismatch[name] = dtype_mismatch.get(name, 0) + count
                read_s += result["read_s"]
                write_s += result["write_s"]
    with open(os.path.join(out, "errors.jsonl"), "w") as f:
        for error in errors:
            f.write(json.dumps(error) + "\n")

    bytes_per_row = {
        layout.name: crop_px**2
        * layout.num_timesteps
        * layout.num_bands
        * layout.storage_dtype.itemsize
        for layout in layouts
    }
    meta = {
        "format_version": FORMAT_VERSION,
        "build_id": uuid.uuid4().hex,
        "crop_px": crop_px,
        "tile_px": args.tile_px,
        "num_rows": num_rows,
        "num_valid_rows": int(index["valid"].sum()),
        "source": args.source,
        "seed": None if args.plan_file else args.seed,
        "windows_per_sample": args.windows_per_sample,
        "modalities": [
            {
                "name": layout.name,
                "shape_per_row": [
                    crop_px,
                    crop_px,
                    layout.num_timesteps,
                    layout.num_bands,
                ],
                "storage_dtype": layout.storage_dtype.name,
                "source_dtype": layout.source_dtype.name,
                "bytes_per_row": bytes_per_row[layout.name],
                "rows_present": int(index["present"][:, i].sum()),
            }
            for i, layout in enumerate(layouts)
        ],
        "multitemporal_modalities": multitemporal,
        "bytes_per_row": sum(bytes_per_row.values()),
        "total_bytes": sum(bytes_per_row.values()) * num_rows,
        "build": {
            "seconds": build_seconds,
            "worker_read_seconds": read_s,
            "worker_write_seconds": write_s,
            "workers": args.workers,
            "host": socket.gethostname(),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": " ".join(sys.argv),
            "git_commit": args.git_commit,
        },
        "checks": {
            "invalid_rows": len(errors),
            "float16_max_abs_err_raw": f16_max_abs_err,
            "mask_count_mismatch": mask_count_mismatch,
            "dtype_mismatch": dtype_mismatch,
        },
    }
    if args.plan_file:
        meta["plan_file"] = os.path.abspath(args.plan_file)
        with np.load(os.path.join(out, PLAN_FNAME)) as saved:
            if "source_dirs" in saved:
                meta["sources"] = [str(d) for d in saved["source_dirs"]]
                meta["rows_per_source"] = np.bincount(
                    saved["source_set"], minlength=len(saved["source_dirs"])
                ).tolist()
    if sub_of is not None:
        meta["sub_of"] = os.path.abspath(sub_of)
    if raw_names:
        meta["raw_side"] = {
            name: {
                "file": f"{RAW_SIDE_DIRNAME}/{name}.npy",
                "dtype": RAW_SIDE_DTYPES.get(name, "float32"),
                "rows_present": int(raw_present[name].sum()),
            }
            for name in raw_names
        }
    with open(os.path.join(out, META_FNAME), "w") as f:
        json.dump(meta, f, indent=1)
    logger.info(f"wrote {out}: {json.dumps(meta['checks'])}")


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True, help="H5 sample directory")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--num-rows", type=int, default=None, help="default: all")
    parser.add_argument("--crop-px", type=int, default=32)
    parser.add_argument("--tile-px", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument(
        "--windows-per-sample",
        type=int,
        default=1,
        help="independent windows per sample; rows permute the (sample, window) pairs",
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk-rows", type=int, default=256)
    parser.add_argument("--modalities", nargs="+", default=DEFAULT_MODALITIES)
    parser.add_argument(
        "--storage-dtype",
        action="append",
        help="override a stored dtype, e.g. --storage-dtype srtm=int32",
    )
    parser.add_argument("--git-commit", default=None, help="recorded in meta.json")
    parser.add_argument(
        "--plan-file",
        default=None,
        help="npz with source_index and crop_hw (and sub_crop_hw) instead of the draw",
    )
    parser.add_argument(
        "--sub-out", default=None, help="also write the plan's sub windows here"
    )
    parser.add_argument("--sub-crop-px", type=int, default=32)
    parser.add_argument(
        "--raw-side",
        action="append",
        help="also store this single-band H5 dataset's crop (raw_side/<name>.npy)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    build(args)


if __name__ == "__main__":
    main()
