#!/usr/bin/env python3
r"""Build CDL crop labels in the shared EUCROP legend: CDL-DENSE and E-US-A (CPU, model-free).

``research/v2_levers/crops_canada_pastis/report.md`` (fast-recipe folder) lever #2 and
its leakage review (``research/v2_levers.md``, critic section 4, "Build 2. CDL-DENSE
v2"): the Canada crop evals are decided by rare classes (barley, oats, canola, potatoes,
berries, pulses, tree fruit, vegetables) that the main sets' random windows barely hold.
The USDA NASS Cropland Data Layer of the US samples holds them; this script maps its
**crop codes** (1-61, 66-77, 204-254) into the EuroCrops legend
(:mod:`olmoearth_pretrain.train.lean.eucrop_legend`, ``cdl_tables``) so the existing
shared ``eucrop`` head learns from both sources. CDL's non-crop classes (176 and 62-65,
111-195: NLCD-derived), double crops and generic codes are 255 (ignore).

Two products, both side layers in the ``eucrop`` format of ``build_eucrop.py``
(``(N, crop, crop, 1, 3)`` uint8: fine class, coarse group, edge = 255; ``valid.npy``,
``stats/eucrop_px.npz``, ``eval_distance_km.npz``, ``meta.json``):

* **CDL-DENSE** (``pass1`` .. ``layers``, the priority): crop-dense 32 px windows of the
  main (#705, ``osm_sampling_h5_20261219``) H5 set's CONUS samples as a new extra-row set
  (``build_compact_crops --plan-file``) with its side layer. 32 px only: a 64 px set
  would cost 4x the bytes per row on disk and in every job's node-local cache.
* **E-US-A** (``mainlayers``, a rider): a side layer for every row of a main compact set
  (``fr_c32``, ``fr_c64``) from the row's stored ``cdl`` crop; rows without CDL (outside
  the US) are 255 and invalid. Read with ``FR_EUCROP_DIR`` / ``FR_EUCROP_DIR_WIDE``.

The ``candidates`` H5 set (a May 2026 acquisition) stays out until its provenance is
confirmed (``pass1`` / ``geometry`` accept ``--src cand``; ``select`` reads only the
``--sources`` given, default ``main``).

Masks (every product; from the 128 px H5 sample footprint, which holds the row's window;
ground distance, box to box, to every window of every split of each eval):

* within ``CANADA_KM`` (10 km) of a Canada crops window (coarse and fine, catalog and
  year-aligned): the row is invalid (all channels);
* within ``KEEPOUT_KM`` (2 km) of a window of LCMAP land use, GLANCE, Descals, Ethiopia
  crops, Africa crop mask or PASTIS: the row is invalid;
* within ``KEEPOUT_KM`` of a US-trees window: only annual crop codes keep a label; every
  perennial code (the tree crops 66, 67, 70, 71, 74, 75, 76, 210, 218, 220, 223 among
  them) is 255. The waiver for annual codes: US trees' label space is tree genera, which
  annual crop labels cannot reveal;
* m-eurosat has no geolocation (its patches carry placeholder transforms): no keep-out;
* the CDL year's growing season (April-September) covered by fewer than
  ``MIN_SEASON_MONTHS`` months of the row's timeline: invalid (the CDL is the map of the
  window's year, ``10_cdl.csv``);
* CDL-DENSE refuses samples that are rows of the main sets (``fr_c32``, ``fr_c64``: no
  duplicate rows).

Eval windows (``evalgeo``): the Canada windows from the eval datasets' own
``metadata.json``, every eval's windows (both copies) as rings from
``research/eucrop_audit/v2b/eval_geometry_v2b.json``, and ``eval_windows.json`` (PASTIS
and the rest), merged per eval.

Steps (each writes into ``--work`` and refuses to redo a finished step):

1. ``evalgeo`` -> ``eval_boxes.npz``.
2. ``pass1 --src main``: every CONUS sample's ``timestamps`` and ``cdl`` (one small
   read) -> ``main_pass1.npz`` and the 128 px CDL tiles ``main_cdl.npy``.
3. ``geometry --src main``: footprints (the #705 grid, ``h5_sample_grid.npz``), CDL year
   (``10_cdl.csv``), season coverage, eval distances, main-set membership ->
   ``main_geo.npz``.
4. ``select``: rarity weights from the eligible tiles; per sample the 32 px window with
   the largest rarity-weighted crop score among windows with >= ``TIER_A_PX`` (50%)
   labelled pixels (``--tiers AB``: else >= ``TIER_B_PX``, 25%); priority = score x
   ``NORTH_BOOST`` north of ``NORTH_LAT`` (used by ``--target``). Rows in a seeded random
   order -> ``plan32_main.npz``; the counts before and after each mask -> ``select.json``.
5. ``build_compact_crops --plan-file plan32_main.npz --crop-px 32`` (the CDL is a stored
   modality holding raw CDL codes: no raw side).
6. ``layers --src main --set name=<set>:<side>``: the side layer of the built set.
7. ``mainlayers --set name=<set>:<side>``: E-US-A.
8. ``mergestats --out F --part <side>:<step share> ...``: class counts for class
   balancing over several labelled sets (``FR_EUCROP_STATS``).
9. ``rowsgeo --out F --set name=<set>:<side>:<eusa|main>``: one record per labelled row
   (source sample, years, window and footprint lon/lat, distances) for the leakage audit.

Runs in the repo venv (numpy, pandas, h5py + hdf5plugin, pyproj, scipy); the legend module
is loaded from its file, so the workers do not import torch.

Usage::

    build_cdl_dense.py evalgeo --work W
    build_cdl_dense.py pass1 --work W --src main --procs 48
    build_cdl_dense.py geometry --work W --src main
    build_cdl_dense.py select --work W --procs 48
    python -m olmoearth_pretrain.dataset.build_compact_crops --source <main H5> \
        --plan-file W/plan32_main.npz --out fr_cd32 --crop-px 32 --tile-px 128 \
        --workers 60 --chunk-rows 128
    build_cdl_dense.py layers --work W --src main --set fr_cd32=<set>:<set>_eucrop
    build_cdl_dense.py mainlayers --work W --set fr_c32=<fr_c32>:<side> ...
"""

from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import math
import os
import socket
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from typing import Any

import numpy as np

FAST = "/weka/dfive-default/josiah/fast_recipe"
MAIN_SOURCE = (
    "/weka/dfive-default/helios/dataset/osm_sampling_h5_20261219/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_"
    "worldcover_worldpop_wri_canopy_height_map/1139100"
)
CAND_SOURCE = (
    "/weka/dfive-default/helios/dataset/candidates/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_1/"
    "cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_"
    "worldcover_wri_canopy_height_map/693942"
)
SOURCES = {"main": MAIN_SOURCE, "cand": CAND_SOURCE}
MAIN_GRID = f"{FAST}/research/eurolu_data/h5_sample_grid.npz"
CDL_CSV = {
    "main": "/weka/dfive-default/helios/dataset/osm_sampling/10_cdl.csv",
    "cand": "/weka/dfive-default/helios/dataset/candidates/10_cdl.csv",
}
EVAL_WINDOWS = f"{FAST}/research/big_levers_data/label_maps/data/eval_windows.json"
EVAL_GEOMETRY_V2B = f"{FAST}/research/eucrop_audit/v2b/eval_geometry_v2b.json"
EVAL_ROOT = "/weka/dfive-default/olmoearth/eval_datasets"
CANADA_EVALS = (
    "canada_crops_coarse_year_aligned",
    "canada_crops_coarse",
    "canada_crops_fine_year_aligned",
    "canada_crops_fine",
)
US_TREES = "us_trees"
# Evals whose 2 km keep-out invalidates the whole row.
KEEPOUT_EVALS = (
    "lcmap_lu",
    "glance",
    "descals",
    "ethiopia_crops",
    "africa_crop_mask",
    "pastis",
)
NO_GEOLOCATION = {"m-eurosat": "no geolocation, keep-out not applied"}
MAIN_SETS = (f"{FAST}/datasets/fr_c32", f"{FAST}/datasets/fr_c64")
FORMAT_VERSION = 1
LAYER = "eucrop"
CANADA_KM = 10.0
KEEPOUT_KM = 2.0
EXACT_KM = 25.0
CONUS = (24.0, 50.0, -125.5, -66.0)  # lat0, lat1, lon0, lon1 (bounding box)
SAMPLE_PX = 128
GRID_TILE_PX = 256
PIXEL_M = 10.0
EARTH_KM = 6371.0088
SEASON_MONTHS = tuple(range(3, 9))  # April .. September (H5 months are 0-based)
MIN_SEASON_MONTHS = 4
PLAN_PX = 32
TIER_A_PX = 512  # labelled pixels of the 32 px window (50%)
TIER_B_PX = 256  # (25%)
NORTH_LAT = 41.5
NORTH_BOOST = 1.5
RARITY_CLIP = (0.2, 10.0)
SEED = 20261227
FOOTPRINT_TOL_KM = 1.5
US_TREES_WAIVER = (
    "within 2 km of a US-trees window only annual CDL crop codes keep a label: US "
    "trees' label space is tree genera, not annual crops; every perennial code (the "
    "tree crops 66, 67, 70, 71, 74, 75, 76, 210, 218, 220, 223 of rule L4 among them, "
    "plus other orchards, vines, berries and perennial forage) is 255 there"
)


def load_legend() -> Any:
    """``olmoearth_pretrain/train/lean/eucrop_legend.py``, loaded without the package."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(
        here, "..", "..", "olmoearth_pretrain", "train", "lean", "eucrop_legend.py"
    )
    spec = importlib.util.spec_from_file_location("eucrop_legend", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_json(path: str, obj: Any) -> None:
    """Write ``obj`` as JSON (atomically)."""
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(x: Any) -> Any:
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def refuse_existing(path: str) -> None:
    """Refuse an output that exists (no step is redone, no set overwritten)."""
    if os.path.exists(path) and (not os.path.isdir(path) or os.listdir(path)):
        raise SystemExit(f"{path} exists")


# --------------------------------------------------------------------------- geometry


def unit_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Points on the unit sphere."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def km_of_chord(chord: np.ndarray) -> np.ndarray:
    """Great-circle km of a unit-sphere chord."""
    return 2.0 * EARTH_KM * np.arcsin(np.clip(np.asarray(chord, float) / 2.0, 0.0, 1.0))


def chord_of_km(km: np.ndarray | float) -> np.ndarray:
    """Unit-sphere chord of a great-circle distance in km."""
    return 2.0 * np.sin(np.minimum(np.asarray(km, float) / EARTH_KM, math.pi) / 2.0)


def boxes_lonlat(
    epsg: np.ndarray, x0: np.ndarray, y0: np.ndarray, size: np.ndarray | int
) -> dict[str, np.ndarray]:
    """Centre and ``[n, 4]`` corner lon/lat of ``size`` px squares at pixel (x0, y0).

    Pixels are 10 m of the UTM zone; pixel row = -northing / 10 (rslearn's convention).
    Corners NW, NE, SE, SW.
    """
    from pyproj import Transformer

    n = len(epsg)
    size = np.broadcast_to(np.asarray(size, np.float64), (n,))
    x0 = np.asarray(x0, np.float64)
    y0 = np.asarray(y0, np.float64)
    out = {
        "lon": np.zeros(n),
        "lat": np.zeros(n),
        "corners_lon": np.zeros((n, 4)),
        "corners_lat": np.zeros((n, 4)),
    }
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{int(e)}", "EPSG:4326", always_xy=True)
        s = size[m]
        lo, la = tr.transform((x0[m] + s / 2) * PIXEL_M, -(y0[m] + s / 2) * PIXEL_M)
        out["lon"][m], out["lat"][m] = lo, la
        for k, (dx, dy) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
            lo, la = tr.transform(
                (x0[m] + dx * s) * PIXEL_M, -(y0[m] + dy * s) * PIXEL_M
            )
            out["corners_lon"][m, k], out["corners_lat"][m, k] = lo, la
    return out


def _gap(a0, a1, b0, b1):  # noqa: ANN001, ANN202
    """Per axis: the closest coordinates of ``[a0, a1]`` and ``[b0, b1]``, overlap."""
    overlap = (b1 >= a0) & (b0 <= a1)
    mid = (np.maximum(a0, b0) + np.minimum(a1, b1)) / 2.0
    a = np.where(overlap, mid, np.where(b1 < a0, a0, a1))
    b = np.where(overlap, mid, np.where(b1 < a0, b1, b0))
    return a, b, overlap


def box_distance_km(
    epsg: np.ndarray,
    box_m: np.ndarray,
    win_corners_lon: np.ndarray,
    win_corners_lat: np.ndarray,
) -> np.ndarray:
    """Ground km between pairs of boxes, 0 where they overlap.

    ``box_m``: ``[n, 4]`` (east0, north0, east1, north1) metres in ``epsg`` (per pair);
    the other box by its corners' lon/lat ``[n, 4]``, boxed in the first one's zone (a
    slight over-estimate of a box from another zone, so the distance errs short). The
    distance is the WGS84 geodesic between the two boxes' closest points. As
    ``build_eval_distance.py`` (``josiah/fr-evalmasks``).
    """
    from pyproj import Geod, Transformer

    out = np.zeros(len(epsg))
    geod = Geod(ellps="WGS84")
    for e in np.unique(epsg):
        m = np.flatnonzero(epsg == e)
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{int(e)}", always_xy=True)
        to_ll = Transformer.from_crs(f"EPSG:{int(e)}", "EPSG:4326", always_xy=True)
        ex, ny = to_utm.transform(
            win_corners_lon[m].ravel(), win_corners_lat[m].ravel()
        )
        ex = np.asarray(ex).reshape(-1, 4)
        ny = np.asarray(ny).reshape(-1, 4)
        box = box_m[m]
        rx, wx, ox = _gap(box[:, 0], box[:, 2], ex.min(1), ex.max(1))
        ry, wy, oy = _gap(box[:, 1], box[:, 3], ny.min(1), ny.max(1))
        apart = np.flatnonzero(~(ox & oy))
        if not len(apart):
            continue
        lon_r, lat_r = to_ll.transform(rx[apart], ry[apart])
        lon_w, lat_w = to_ll.transform(wx[apart], wy[apart])
        _, _, d = geod.inv(lon_r, lat_r, lon_w, lat_w)
        out[m[apart]] = np.asarray(d) / 1000.0
    return out


def nearest_box_km(
    fp: dict[str, Any],
    boxes: dict[str, np.ndarray],
    exact_km: float = EXACT_KM,
) -> tuple[np.ndarray, np.ndarray]:
    """Per footprint: km to the nearest box (exact up to ``exact_km``), and its index.

    ``fp``: ``epsg``, ``x0``, ``y0``, ``size`` (px), ``lat``, ``lon`` (centres);
    ``boxes``: ``lat``, ``lon``, ``corners_lon``, ``corners_lat``, ``half_diag_km``.
    Beyond ``exact_km`` the value is a lower bound above ``exact_km`` (index -1).
    Candidates come from a k-d tree of box centres: the nearest box is at most ``d1``
    (the nearest centre) away, and a box at least its centre distance minus both
    half-diagonals.
    """
    from scipy.spatial import cKDTree

    n = len(fp["lat"])
    size = np.broadcast_to(np.asarray(fp["size"], np.float64), (n,))
    if not len(boxes["lat"]):
        return np.full(n, np.inf, np.float32), np.full(n, -1, np.int64)
    fp_half = size * PIXEL_M * math.sqrt(2) / 2000.0
    extra = fp_half + float(np.max(boxes["half_diag_km"]))
    tree = cKDTree(unit_xyz(boxes["lat"], boxes["lon"]))
    pts = unit_xyz(fp["lat"], fp["lon"])
    d1 = km_of_chord(tree.query(pts, k=1)[0])
    out = np.maximum(d1 - extra, 0.0)
    arg = np.full(n, -1, np.int64)
    close = np.flatnonzero(d1 <= exact_km + extra)
    if not len(close):
        return out.astype(np.float32), arg
    radius = (d1[close] + extra[close]) * 1.01 + 0.05
    cand = tree.query_ball_point(pts[close], r=chord_of_km(radius))
    counts = np.array([len(c) for c in cand], np.int64)
    rows = np.repeat(close, counts)
    wins = np.fromiter((w for c in cand for w in c), np.int64, count=int(counts.sum()))
    x0 = np.asarray(fp["x0"], np.float64)[rows] * PIXEL_M
    y0 = np.asarray(fp["y0"], np.float64)[rows] * PIXEL_M
    span = size[rows] * PIXEL_M
    box = np.stack([x0, -(y0 + span), x0 + span, -y0], axis=1)
    dist = box_distance_km(
        np.asarray(fp["epsg"])[rows],
        box,
        boxes["corners_lon"][wins],
        boxes["corners_lat"][wins],
    )
    best = np.full(n, np.inf)
    order = np.lexsort((dist, rows))  # per row, smallest distance first
    first = np.ones(len(order), bool)
    first[1:] = rows[order][1:] != rows[order][:-1]
    pick = order[first]
    best[rows[pick]] = dist[pick]
    arg[rows[pick]] = wins[pick]
    out[close] = best[close]
    if not np.isfinite(out).all():
        raise RuntimeError("a footprint near a box got no candidate box")
    return out.astype(np.float32), arg


def conus_mask(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Inside the CONUS bounding box."""
    lat0, lat1, lon0, lon1 = CONUS
    return (lat > lat0) & (lat < lat1) & (lon > lon0) & (lon < lon1)


def season_months(
    timestamps: np.ndarray, num: np.ndarray, year: np.ndarray
) -> np.ndarray:
    """Per row: distinct April-September months of ``year`` in its timeline."""
    ts = np.asarray(timestamps)
    k = np.arange(ts.shape[1])[None, :] < np.asarray(num)[:, None]
    hit = k & (ts[:, :, 2] == np.asarray(year)[:, None])
    out = np.zeros(len(ts), np.int64)
    for m in SEASON_MONTHS:
        out += (hit & (ts[:, :, 1] == m)).any(1)
    return out


def majority_year(timestamps: np.ndarray, num: np.ndarray) -> np.ndarray:
    """Majority year of each row's stored timestamps (0 without any)."""
    out = np.zeros(len(timestamps), np.int64)
    for i, (t, k) in enumerate(zip(timestamps, num)):
        if k > 0:
            y = t[:k, 2].astype(np.int64)
            out[i] = int(np.bincount(y - y.min()).argmax() + y.min())
    return out


def eval_distances(work: str, fp: dict[str, Any]) -> dict[str, np.ndarray]:
    """Box-to-box km from each footprint to the nearest window of every eval group."""
    return {
        g: nearest_box_km(fp, load_boxes(work, g))[0]
        for g in ("canada", US_TREES, *KEEPOUT_EVALS)
    }


def mask_flags(dist: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``canada_ok``, ``keepout_ok`` (all row-level evals) and ``near_us_trees``."""
    return {
        "canada_ok": dist["canada"] > CANADA_KM,
        "keepout_ok": np.all([dist[g] > KEEPOUT_KM for g in KEEPOUT_EVALS], axis=0),
        "near_us_trees": dist[US_TREES] <= KEEPOUT_KM,
    }


# --------------------------------------------------------------------------- windows


def window_sums(values: np.ndarray, size: int) -> np.ndarray:
    """``[H - size + 1, W - size + 1]`` sums of every ``size`` window (integral image)."""
    integral = np.zeros((values.shape[0] + 1, values.shape[1] + 1), np.float64)
    integral[1:, 1:] = values.astype(np.float64).cumsum(0).cumsum(1)
    return (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )


def _argmax_near(
    score: np.ndarray, ok: np.ndarray, centre: tuple[float, float]
) -> tuple[int, int]:
    """Top-left of the best ``ok`` position, ties to the one nearest ``centre``."""
    hs, ws = np.meshgrid(
        np.arange(score.shape[0]), np.arange(score.shape[1]), indexing="ij"
    )
    dist = (hs - centre[0]) ** 2 + (ws - centre[1]) ** 2
    key = np.where(ok, score * 1e6 - dist, -np.inf)
    i, j = np.unravel_index(int(np.argmax(key)), key.shape)
    return int(i), int(j)


def choose_window(
    fine: np.ndarray, weight: np.ndarray, ignore: int = 255
) -> dict[str, Any] | None:
    """The 32 px window of a 128 px tile of fine classes (None: no window).

    The largest rarity-weighted score (``weight[class]`` summed over labelled pixels)
    among windows with >= ``TIER_A_PX`` labelled pixels (tier A), else >= ``TIER_B_PX``
    (tier B); ties to the window nearest the tile centre.
    """
    labelled = fine != ignore
    w = np.where(labelled, weight[np.where(labelled, fine, 0)], 0.0)
    n32 = window_sums(labelled, PLAN_PX)
    s32 = window_sums(w, PLAN_PX)
    mid = ((fine.shape[0] - PLAN_PX) / 2, (fine.shape[1] - PLAN_PX) / 2)
    for tier, px in (("A", TIER_A_PX), ("B", TIER_B_PX)):
        ok = n32 >= px
        if ok.any():
            h, w0 = _argmax_near(s32, ok, mid)
            return {
                "tier": tier,
                "h": h,
                "w": w0,
                "n": int(n32[h, w0]),
                "score": float(s32[h, w0]),
            }
    return None


# --------------------------------------------------------------------------- evalgeo


def _read_window_meta(path: str) -> tuple[str, list[float], float, float, str] | None:
    try:
        with open(path) as f:
            m = json.load(f)
    except FileNotFoundError:
        return None
    p = m["projection"]
    return (
        str(p["crs"]),
        [float(v) for v in m["bounds"]],
        float(p["x_resolution"]),
        float(p["y_resolution"]),
        str((m.get("options") or {}).get("split")),
    )


def _corners_from_bounds(
    crs: list[str], bounds: np.ndarray, xres: np.ndarray, yres: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``[n, 4]`` corner lon/lat of rslearn pixel-bound boxes (bounds x0, y0, x1, y1)."""
    from pyproj import Transformer

    n = len(crs)
    lon = np.zeros((n, 4))
    lat = np.zeros((n, 4))
    crs_arr = np.array(crs)
    for c in np.unique(crs_arr):
        m = crs_arr == c
        tr = Transformer.from_crs(str(c), "EPSG:4326", always_xy=True)
        b = bounds[m]
        xs = (b[:, 0] * xres[m], b[:, 2] * xres[m])
        ys = (b[:, 1] * yres[m], b[:, 3] * yres[m])
        for k, (i, j) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
            lon[m, k], lat[m, k] = tr.transform(xs[i], ys[j])
    return lon, lat


def boxes_from_corners(lon: np.ndarray, lat: np.ndarray) -> dict[str, np.ndarray]:
    """Boxes (centre, corners, half-diagonal km) from ``[n, 4]`` corner lon/lat.

    Exact duplicates (corners equal to 1e-5 degrees) are merged.
    """
    key = np.round(np.c_[lon, lat], 5)
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)
    lon, lat = lon[first], lat[first]
    clon, clat = lon.mean(1), lat.mean(1)
    centre = unit_xyz(clat, clon)
    half = np.zeros(len(lon))
    for k in range(4):
        half = np.maximum(
            half,
            km_of_chord(
                np.linalg.norm(unit_xyz(lat[:, k], lon[:, k]) - centre, axis=1)
            ),
        )
    return {
        "lon": clon,
        "lat": clat,
        "corners_lon": lon,
        "corners_lat": lat,
        "half_diag_km": half,
    }


def step_evalgeo(args: argparse.Namespace) -> None:
    """Eval window boxes per group: Canada (4 datasets), US trees, each keep-out eval."""
    path = os.path.join(args.work, "eval_boxes.npz")
    refuse_existing(path)
    started = time.time()
    corners: dict[str, list[tuple[np.ndarray, np.ndarray]]] = collections.defaultdict(
        list
    )
    summary: dict[str, Any] = {"sources": {}, "per_dataset": {}}
    # Canada: the eval datasets' own metadata (every window, every split).
    for ds in CANADA_EVALS:
        paths = sorted(
            glob.glob(os.path.join(EVAL_ROOT, ds, "windows", "*", "*", "metadata.json"))
        )
        with ThreadPoolExecutor(32) as ex:
            got = [g for g in ex.map(_read_window_meta, paths) if g is not None]
        lon, lat = _corners_from_bounds(
            [g[0] for g in got],
            np.array([g[1] for g in got]),
            np.array([g[2] for g in got]),
            np.array([g[3] for g in got]),
        )
        corners["canada"].append((lon, lat))
        summary["per_dataset"][f"{ds} (metadata.json)"] = {
            "windows": len(got),
            "splits": dict(collections.Counter(g[4] for g in got)),
        }
    summary["sources"]["canada_metadata"] = [
        os.path.join(EVAL_ROOT, d) for d in CANADA_EVALS
    ]
    # Every eval's rings (both copies) from the v2b audit geometry.
    with open(EVAL_GEOMETRY_V2B) as f:
        v2b = json.load(f)
    for key, recs in v2b.items():
        if not isinstance(recs, list):
            continue
        base = key.replace("_year_aligned", "")
        group = "canada" if base.startswith("canada_crops") else base
        if group in NO_GEOLOCATION:
            summary["per_dataset"][f"{key} (v2b)"] = NO_GEOLOCATION[group]
            continue
        rings = np.array([r["ring"][:4] for r in recs], np.float64)
        corners[group].append((rings[:, :, 0], rings[:, :, 1]))
        summary["per_dataset"][f"{key} (v2b)"] = {"windows": len(recs)}
    summary["sources"]["v2b"] = EVAL_GEOMETRY_V2B
    # eval_windows.json (PASTIS and the year-aligned copies of the rest).
    with open(EVAL_WINDOWS) as f:
        windows = json.load(f)
    for name, rows in windows.items():
        group = "canada" if name.startswith("canada_crops") else name
        b = np.array([r[6] for r in rows], np.float64)
        lon, lat = _corners_from_bounds(
            [str(r[5]) for r in rows],
            b,
            np.full(len(rows), PIXEL_M),
            np.full(len(rows), -PIXEL_M),
        )
        corners[group].append((lon, lat))
        summary["per_dataset"][f"{name} (eval_windows.json)"] = {"windows": len(rows)}
    summary["sources"]["eval_windows"] = EVAL_WINDOWS
    arrays = {}
    for group in ("canada", US_TREES, *KEEPOUT_EVALS):
        if group not in corners:
            raise ValueError(f"no windows for eval group {group}")
        boxes = boxes_from_corners(
            np.concatenate([c[0] for c in corners[group]]),
            np.concatenate([c[1] for c in corners[group]]),
        )
        for key, value in boxes.items():
            arrays[f"{group}_{key}"] = value
        summary[group] = {
            "distinct_boxes": len(boxes["lat"]),
            "half_diag_km_max": float(boxes["half_diag_km"].max()),
        }
    summary["no_geolocation"] = NO_GEOLOCATION
    np.savez(path, **arrays)
    summary["seconds"] = time.time() - started
    save_json(path.replace(".npz", ".json"), summary)
    print(json.dumps(summary, indent=1, default=_json_default))


def load_boxes(work: str, group: str) -> dict[str, np.ndarray]:
    """One eval group's boxes from ``eval_boxes.npz``."""
    with np.load(os.path.join(work, "eval_boxes.npz")) as f:
        return {
            key: f[f"{group}_{key}"]
            for key in ("lon", "lat", "corners_lon", "corners_lat", "half_diag_km")
        }


# --------------------------------------------------------------------------- pass 1

_P1: dict[str, Any] = {}


def _p1_init(source: str) -> None:
    import hdf5plugin  # noqa: F401  (zstd)

    _P1["source"] = source


def _p1_sample(item: tuple[int, int]) -> dict[str, Any]:
    import h5py

    pos, index = item
    path = os.path.join(_P1["source"], f"sample_{index}.h5")
    out: dict[str, Any] = {"pos": pos}
    for attempt in range(3):
        try:
            with h5py.File(path, "r") as f:
                out["timestamps"] = f["timestamps"][()]
                sid = f.attrs.get("sample_id")
                out["sample_id"] = int(sid) if sid is not None else -1
                out["cdl"] = f["cdl"][:, :, 0, 0] if "cdl" in f else None
            out.pop("error", None)
            return out
        except Exception as e:  # noqa: BLE001 - recorded per sample
            out["error"] = f"{type(e).__name__}: {e}"
            time.sleep(1 + attempt)
    return out


def step_pass1(args: argparse.Namespace) -> None:
    """Read every CONUS sample's timestamps and CDL tile."""
    src = args.src
    path = os.path.join(args.work, f"{src}_pass1.npz")
    refuse_existing(path)
    source = SOURCES[src]
    ll = np.load(os.path.join(source, "latlon_distribution.npy")).astype(np.float64)
    todo = np.flatnonzero(conus_mask(ll[:, 0], ll[:, 1]))
    if args.limit:
        rng = np.random.default_rng(args.seed)
        todo = np.sort(rng.choice(todo, size=min(args.limit, len(todo)), replace=False))
    n = len(todo)
    print(
        f"{src}: pass 1 over {n} CONUS samples with {args.procs} processes", flush=True
    )
    tiles = np.lib.format.open_memmap(
        os.path.join(args.work, f"{src}_cdl.npy"), mode="w+", dtype=np.uint8,
        shape=(n, SAMPLE_PX, SAMPLE_PX),
    )  # fmt: skip
    res = {
        "index": todo.astype(np.int64),
        "latlon": ll[todo].astype(np.float32),
        "ok": np.zeros(n, bool),
        "has_cdl": np.zeros(n, bool),
        "sample_id": np.full(n, -1, np.int64),
        "num_timestamps": np.zeros(n, np.int8),
        "timestamps": np.zeros((n, 12, 3), np.int32),
    }
    errors = []
    started = time.time()
    with get_context("fork").Pool(
        args.procs, initializer=_p1_init, initargs=(source,)
    ) as pool:
        for done, out in enumerate(
            pool.imap_unordered(
                _p1_sample, list(enumerate(todo.tolist())), chunksize=32
            )
        ):
            i = out["pos"]
            if "error" in out:
                errors.append({"index": int(todo[i]), "error": out["error"]})
                continue
            ts = out["timestamps"]
            k = min(len(ts), 12)
            res["ok"][i] = True
            res["timestamps"][i, :k] = ts[:k]
            res["num_timestamps"][i] = k
            res["sample_id"][i] = out["sample_id"]
            if out["cdl"] is not None:
                if out["cdl"].shape != (SAMPLE_PX, SAMPLE_PX):
                    errors.append(
                        {"index": int(todo[i]), "error": f"cdl {out['cdl'].shape}"}
                    )
                    continue
                res["has_cdl"][i] = True
                tiles[i] = out["cdl"]
            if done % 20000 == 0:
                el = time.time() - started
                print(f"{done}/{n} {done / max(el, 1e-9):.0f}/s {el:.0f}s", flush=True)
    tiles.flush()
    del tiles
    np.savez(path, **res)
    summary = {
        "source": source,
        "conus_samples": n,
        "errors": len(errors),
        "with_cdl": int(res["has_cdl"].sum()),
        "seconds": time.time() - started,
        "procs": args.procs,
    }
    with open(os.path.join(args.work, f"{src}_pass1_errors.jsonl"), "w") as f:
        for e in errors:
            f.write(json.dumps(e) + "\n")
    save_json(path.replace(".npz", ".json"), summary)
    print(json.dumps(summary, indent=1))


# --------------------------------------------------------------------------- geometry


def main_set_sources() -> np.ndarray:
    """Sample indices of the main sets' rows (``fr_c32`` and ``fr_c64``, all rows)."""
    return np.unique(
        np.concatenate(
            [np.load(os.path.join(d, "index", "source_index.npy")) for d in MAIN_SETS]
        )
    ).astype(np.int64)


def main_footprints(index: np.ndarray) -> dict[str, np.ndarray]:
    """Main H5 samples' UTM footprints (the #705 grid: 256 px tiles x 4 subtiles)."""
    g = np.load(MAIN_GRID)
    epsg = g["epsg"][index].astype(np.int64)
    sub = g["sub"][index].astype(np.int64)
    col = g["col"][index].astype(np.int64)
    row = g["row"][index].astype(np.int64)
    return {
        "epsg": epsg,
        "x0": col * GRID_TILE_PX + (sub % 2) * SAMPLE_PX,
        "y0": row * GRID_TILE_PX + (sub // 2) * SAMPLE_PX,
        "col": col,
        "row": row,
    }


def main_cdl_years(fp: dict[str, np.ndarray]) -> np.ndarray:
    """CDL year of each main sample's grid tile (``10_cdl.csv``; -1 if none)."""
    import pandas as pd

    c = pd.read_csv(CDL_CSV["main"])
    c["year"] = pd.to_datetime(c["start_time"]).dt.year
    c = c.drop_duplicates(["crs", "col", "row"])
    key = pd.DataFrame(
        {"crs": [f"EPSG:{e}" for e in fp["epsg"]], "col": fp["col"], "row": fp["row"]}
    )
    m = key.merge(
        c[["crs", "col", "row", "year"]], how="left", on=["crs", "col", "row"]
    )
    return m["year"].fillna(-1).to_numpy().astype(np.int64)


def cand_footprints(sample_id: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """``candidates`` samples' footprints and CDL years (``10_cdl.csv`` by sample_id)."""
    import pandas as pd

    c = pd.read_csv(CDL_CSV["cand"])
    c["year"] = pd.to_datetime(c["start_time"]).dt.year
    if c["sample_id"].duplicated().any():
        raise ValueError(f"{CDL_CSV['cand']}: duplicate sample_id")
    size_ok = (c.bounds_right - c.bounds_left == SAMPLE_PX) & (
        c.bounds_top - c.bounds_bottom == SAMPLE_PX
    )
    if not size_ok.all():
        raise ValueError(f"{CDL_CSV['cand']}: a window is not {SAMPLE_PX} px")
    m = pd.DataFrame({"sample_id": sample_id}).merge(c, how="left", on="sample_id")
    found = m["crs"].notna().to_numpy()
    epsg = np.array(
        [int(str(x).split(":")[1]) if isinstance(x, str) else 0 for x in m["crs"]]
    )
    # rslearn bounds are pixel (x0, y0, x1, y1) with y = -northing / 10: the CSV's
    # "bottom" is the window's first pixel row (its northern edge).
    return (
        {
            "epsg": epsg,
            "x0": m["bounds_left"].fillna(0).to_numpy().astype(np.int64),
            "y0": m["bounds_bottom"].fillna(0).to_numpy().astype(np.int64),
            "found": found,
        },
        np.where(found, m["year"].fillna(-1), -1).astype(np.int64),
    )


def step_geometry(args: argparse.Namespace) -> None:
    """Footprints, CDL years, season coverage, eval distances, main-set membership."""
    src = args.src
    path = os.path.join(args.work, f"{src}_geo.npz")
    refuse_existing(path)
    started = time.time()
    p1 = dict(np.load(os.path.join(args.work, f"{src}_pass1.npz")))
    sel = np.flatnonzero(p1["has_cdl"])
    index = p1["index"][sel]
    if src == "main":
        fp = main_footprints(index)
        cdl_year = main_cdl_years(fp)
        found = np.ones(len(sel), bool)
    else:
        fp, cdl_year = cand_footprints(p1["sample_id"][sel])
        found = fp["found"]
    geo = boxes_lonlat(
        np.where(found, fp["epsg"], 32615), fp["x0"], fp["y0"], SAMPLE_PX
    )
    stored = p1["latlon"][sel].astype(np.float64)
    off_km = (
        np.hypot(
            stored[:, 0] - geo["lat"],
            (stored[:, 1] - geo["lon"]) * np.cos(np.radians(geo["lat"])),
        )
        * 111.2
    )
    off_km[~found] = np.nan
    if np.nanmax(off_km) > FOOTPRINT_TOL_KM:
        raise ValueError(
            f"{src}: a footprint is {np.nanmax(off_km):.2f} km off its latlon"
        )
    fpd = {"epsg": fp["epsg"], "x0": fp["x0"], "y0": fp["y0"], "size": SAMPLE_PX,
           "lat": geo["lat"], "lon": geo["lon"]}  # fmt: skip
    dist = eval_distances(args.work, fpd)
    for value in dist.values():
        value[~found] = 0.0
    months = season_months(p1["timestamps"][sel], p1["num_timestamps"][sel], cdl_year)
    img_year = majority_year(p1["timestamps"][sel], p1["num_timestamps"][sel])
    if src == "main":
        in_main = np.isin(index, main_set_sources())
    else:
        in_main = np.zeros(len(sel), bool)  # candidates are not selected (provenance)
    np.savez(
        path,
        pass1_pos=sel,
        index=index,
        sample_id=p1["sample_id"][sel],
        found=found,
        epsg=fp["epsg"],
        x0=fp["x0"],
        y0=fp["y0"],
        lat=geo["lat"],
        lon=geo["lon"],
        corners_lon=geo["corners_lon"],
        corners_lat=geo["corners_lat"],
        latlon_offset_km=off_km,
        cdl_year=cdl_year,
        img_year=img_year,
        season_months=months,
        in_main_sets=in_main,
        **{f"dist_{k}_km": v for k, v in dist.items()},
    )
    flags = mask_flags(dist)
    year_ok = found & (cdl_year > 0) & (months >= MIN_SEASON_MONTHS)
    summary = {
        "src": src,
        "with_cdl": len(sel),
        "footprint_found": int(found.sum()),
        "latlon_offset_km_max": float(np.nanmax(off_km)),
        "cdl_year_counts": dict(collections.Counter(cdl_year.tolist())),
        "cdl_year_eq_img_year": int((cdl_year == img_year).sum()),
        "season_months_counts": dict(collections.Counter(months.tolist())),
        "year_ok": int(year_ok.sum()),
        "canada_within_km": {
            f"{k:g}": int(((dist["canada"] <= k) & found).sum()) for k in (2, 5, 10, 25)
        },
        "within_2km": {
            g: int(((dist[g] <= KEEPOUT_KM) & found).sum())
            for g in (US_TREES, *KEEPOUT_EVALS)
        },
        "keepout_any_2km": int((~flags["keepout_ok"] & found).sum()),
        "in_main_sets": int(in_main.sum()),
        "seconds": time.time() - started,
    }
    save_json(path.replace(".npz", ".json"), summary)
    print(json.dumps(summary, indent=1, default=_json_default))


# --------------------------------------------------------------------------- select

_W: dict[str, Any] = {}


def _w_init(
    tiles_path: str, lut: np.ndarray, lut_near: np.ndarray, weight: np.ndarray
) -> None:
    _W["tiles"] = np.load(tiles_path, mmap_mode="r")
    _W["lut"] = lut
    _W["lut_near"] = lut_near
    _W["weight"] = weight


def _w_fine(pos: int, near: bool) -> np.ndarray:
    return (_W["lut_near"] if near else _W["lut"])[np.asarray(_W["tiles"][pos])]


def _w_hist(item: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    positions, near = item
    k = len(_W["weight"])
    out = np.zeros((len(positions), k), np.int64)
    for j, (p, nr) in enumerate(zip(positions, near)):
        f = _w_fine(int(p), bool(nr))
        out[j] = np.bincount(f[f != 255].ravel(), minlength=k)[:k]
    return out


def _w_windows(item: tuple[np.ndarray, np.ndarray]) -> list[dict[str, Any] | None]:
    positions, near = item
    out = []
    k = len(_W["weight"])
    for p, nr in zip(positions, near):
        f = _w_fine(int(p), bool(nr))
        r = choose_window(f, _W["weight"])
        if r is not None:
            win = f[r["h"] : r["h"] + PLAN_PX, r["w"] : r["w"] + PLAN_PX]
            r["hist"] = np.bincount(win[win != 255], minlength=k)[:k]
        out.append(r)
    return out


def _pool_map(fn: Any, tiles: str, luts: tuple, weight: np.ndarray, pos: np.ndarray,
              near: np.ndarray, procs: int, per: int) -> list:  # fmt: skip
    parts = max(1, len(pos) // per)
    items = list(zip(np.array_split(pos, parts), np.array_split(near, parts)))
    with get_context("fork").Pool(
        procs, initializer=_w_init, initargs=(tiles, *luts, weight)
    ) as pool:
        return pool.map(fn, items)


def step_select(args: argparse.Namespace) -> None:
    """Eligible samples, rarity weights, windows, priority and the 32 px plan(s)."""
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    out_paths = {
        src: os.path.join(args.work, f"plan{PLAN_PX}_{src}.npz") for src in sources
    }
    for p in out_paths.values():
        refuse_existing(p)
    started = time.time()
    legend = load_legend()
    t = legend.cdl_tables()
    lut = t["fine"]
    lut_near = np.where(t["annual"], t["fine"], legend.IGNORE).astype(np.uint8)
    luts = (lut, lut_near)
    kf = len(legend.FINE_CLASSES)
    tiers = set(args.tiers)
    summary: dict[str, Any] = {
        "tiers": sorted(tiers),
        "seed": args.seed,
        "rules": rules_text(),
    }
    geo, elig, near = {}, {}, {}
    for src in sources:
        g = dict(np.load(os.path.join(args.work, f"{src}_geo.npz")))
        dist = {k: g[f"dist_{k}_km"] for k in ("canada", US_TREES, *KEEPOUT_EVALS)}
        f = mask_flags(dist)
        year_ok = (
            g["found"] & (g["cdl_year"] > 0) & (g["season_months"] >= MIN_SEASON_MONTHS)
        )
        geo[src] = g
        near[src] = f["near_us_trees"]
        elig[src] = year_ok & f["canada_ok"] & f["keepout_ok"] & ~g["in_main_sets"]
        summary[src] = {
            "steps": {
                "with_cdl": len(year_ok),
                "year_matched": int(year_ok.sum()),
                "and_outside_canada_10km": int((year_ok & f["canada_ok"]).sum()),
                "and_outside_keepout_2km": int(
                    (year_ok & f["canada_ok"] & f["keepout_ok"]).sum()
                ),
                "and_not_in_main_sets": int(elig[src].sum()),
            },
            "eligible_near_us_trees": int((elig[src] & near[src]).sum()),
        }
    # Rarity weights from the eligible tiles (the US-trees rule applied).
    px = np.zeros(kf)
    for src in sources:
        rows = np.flatnonzero(elig[src])
        tiles = os.path.join(args.work, f"{src}_cdl.npy")
        parts = _pool_map(_w_hist, tiles, luts, np.ones(kf), geo[src]["pass1_pos"][rows],
                          near[src][rows], args.procs, 512)  # fmt: skip
        if parts:
            px += np.concatenate(parts).sum(0)
    present = px > 0
    weight = np.ones(kf)
    weight[present] = np.sqrt(px[present].sum() / (present.sum() * px[present]))
    weight = np.clip(weight, *RARITY_CLIP)
    summary["rarity_weight"] = {
        n: float(w) for n, w in zip(legend.FINE_CLASSES, weight)
    }
    summary["eligible_tile_fine_px"] = {
        n: int(v) for n, v in zip(legend.FINE_CLASSES, px)
    }
    rng = np.random.default_rng(args.seed)
    for src in sources:
        g = geo[src]
        tiles = os.path.join(args.work, f"{src}_cdl.npy")
        year_ok = (
            g["found"] & (g["cdl_year"] > 0) & (g["season_months"] >= MIN_SEASON_MONTHS)
        )
        # Pre-mask yield: windows of every year-matched sample, no eval mask, no dedupe.
        pre_rows = np.flatnonzero(year_ok)
        pre = _pool_map(_w_windows, tiles, luts, weight, g["pass1_pos"][pre_rows],
                        np.zeros(len(pre_rows), bool), args.procs, 256)  # fmt: skip
        pre = [r for part in pre for r in part]
        pre_tier = np.array([r["tier"] if r is not None else "-" for r in pre])
        cand_rows = np.flatnonzero(elig[src])
        res = _pool_map(_w_windows, tiles, luts, weight, g["pass1_pos"][cand_rows],
                        near[src][cand_rows], args.procs, 256)  # fmt: skip
        res = [r for part in res for r in part]
        post_tier = np.array([r["tier"] if r is not None else "-" for r in res])
        keep = np.array([r is not None and r["tier"] in tiers for r in res], bool)
        rows = cand_rows[keep]
        res = [r for r, k in zip(res, keep) if k]
        c = {
            key: np.array([r[key] for r in res])
            for key in ("tier", "h", "w", "n", "score")
        }
        c["hist"] = np.array([r["hist"] for r in res]).reshape(-1, kf)
        north = g["lat"][rows] >= NORTH_LAT
        c["priority"] = c["score"] * np.where(north, NORTH_BOOST, 1.0)
        if args.target and len(rows) > args.target:
            top = np.sort(np.argsort(-c["priority"], kind="stable")[: args.target])
            rows = rows[top]
            c = {k: v[top] for k, v in c.items()}
        order = rng.permutation(len(rows))
        rows = rows[order]
        c = {k: v[order] for k, v in c.items()}
        steps = summary[src]["steps"]
        steps["pre_mask_tier_A_windows"] = int((pre_tier == "A").sum())
        steps["pre_mask_tier_B_windows"] = int((pre_tier == "B").sum())
        steps["post_mask_tier_A_windows"] = int((post_tier == "A").sum())
        steps["post_mask_tier_B_windows"] = int((post_tier == "B").sum())
        steps["rows"] = len(rows)
        np.savez(
            out_paths[src],
            source_index=g["index"][rows].astype(np.int64),
            crop_hw=np.stack([c["h"], c["w"]], 1).astype(np.int16),
            crop_px=PLAN_PX,
            tile_px=SAMPLE_PX,
            seed=args.seed,
            num_source=int(os.path.basename(SOURCES[src])),
            source=SOURCES[src],
            geo_row=rows,
            sample_id=g["sample_id"][rows],
            epsg=g["epsg"][rows],
            x0=g["x0"][rows],
            y0=g["y0"][rows],
            lat=g["lat"][rows],
            lon=g["lon"][rows],
            cdl_year=g["cdl_year"][rows],
            img_year=g["img_year"][rows],
            season_months=g["season_months"][rows],
            near_us_trees=near[src][rows],
            **{
                f"dist_{k}_km": g[f"dist_{k}_km"][rows]
                for k in ("canada", US_TREES, *KEEPOUT_EVALS)
            },
            tier=c["tier"],
            priority=c["priority"],
            labelled_px=c["n"],
            hist=c["hist"],
        )
        summary[src].update(
            {
                "plan": out_paths[src],
                "rows": len(rows),
                "north_41.5": int((g["lat"][rows] >= NORTH_LAT).sum()),
                "near_us_trees_rows": int(near[src][rows].sum()),
                "cdl_years": dict(collections.Counter(g["cdl_year"][rows].tolist())),
                "fine_px": {
                    n: int(v) for n, v in zip(legend.FINE_CLASSES, c["hist"].sum(0))
                },
                "labelled_frac": float(c["n"].sum() / max(1, len(rows) * PLAN_PX**2)),
                "min_dist_km": {
                    k: float(g[f"dist_{k}_km"][rows].min()) if len(rows) else None
                    for k in ("canada", US_TREES, *KEEPOUT_EVALS)
                },
            }
        )
    summary["seconds"] = time.time() - started
    save_json(os.path.join(args.work, "select.json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rules"}, indent=1,
                     default=_json_default)[:8000])  # fmt: skip


def rules_text() -> list[str]:
    """The masks and window rules, for meta.json."""
    return [
        "#705 (osm_sampling_h5_20261219) CONUS samples with a cdl raster; the "
        "candidates H5 set is left out until its provenance is confirmed",
        f"row invalid: 128 px sample footprint within {CANADA_KM} km (ground distance, box "
        "to box) of any window of the Canada crop evals ("
        + ", ".join(CANADA_EVALS)
        + "; all splits)",
        f"row invalid: footprint within {KEEPOUT_KM} km (box to box) of a window of "
        + ", ".join(KEEPOUT_EVALS)
        + " (all splits, both copies)",
        f"US trees: {US_TREES_WAIVER}",
        "m-eurosat: " + NO_GEOLOCATION["m-eurosat"],
        f"row invalid: fewer than {MIN_SEASON_MONTHS} of the CDL year's April-September "
        "months in the row's timeline (CDL year from 10_cdl.csv)",
        "CDL-DENSE: refused samples that are rows of fr_c32 or fr_c64 (no duplicate rows)",
        "labels: CDL crop codes 1-61, 66-77, 204-254 only (eucrop_legend.cdl_tables); 176, "
        "62-65, 111-195 (NLCD-derived), double-crop and generic codes are 255",
        f"windows: 32 px with >= {TIER_A_PX} labelled px (tier A; tier B >= {TIER_B_PX} "
        "only if selected), largest rarity-weighted score (weight sqrt(P / (K P_k)) per "
        f"fine class over the eligible tiles, clipped {RARITY_CLIP}); priority "
        f"x{NORTH_BOOST} north of {NORTH_LAT} N (only for --target)",
    ]


# --------------------------------------------------------------------------- layers


def _write_side(
    side_dir: str,
    n: int,
    crop: int,
    legend: Any,
    rows: np.ndarray,
    codes_of: Any,
    lat: np.ndarray,
    near: np.ndarray,
) -> dict[str, np.ndarray]:
    """``eucrop.npy`` for ``n`` rows (255 everywhere but ``rows``) and its counts.

    ``codes_of(a, b)``: the raw CDL codes ``[b - a, crop, crop]`` of ``rows[a:b]``;
    ``lat`` / ``near``: per entry of ``rows``, its latitude and US-trees flag.
    """
    kf, kc = len(legend.FINE_CLASSES), len(legend.COARSE_CLASSES)
    os.makedirs(os.path.join(side_dir, "stats"), exist_ok=True)
    layer = np.lib.format.open_memmap(
        os.path.join(side_dir, f"{LAYER}.npy"), mode="w+", dtype=np.uint8,
        shape=(n, crop, crop, 1, legend.NUM_CHANNELS),
    )  # fmt: skip
    step = max(1, 2**22 // (crop * crop))
    for a in range(0, n, step):
        layer[a : a + step] = legend.IGNORE
    row_fine = np.zeros(n, np.int32)
    row_coarse = np.zeros(n, np.int32)
    row_fine_frac = np.zeros((n, kf), np.float32)
    row_coarse_hist = np.zeros((n, kc), np.int32)
    for a in range(0, len(rows), step):
        r = rows[a : a + step]
        codes = codes_of(a, a + len(r))
        fine, coarse = legend.cdl_side_labels(
            codes, lat[a : a + len(r)], near[a : a + len(r)]
        )
        block = np.full(
            (len(r), crop, crop, 1, legend.NUM_CHANNELS), legend.IGNORE, np.uint8
        )
        block[:, :, :, 0, legend.CH_FINE] = fine
        block[:, :, :, 0, legend.CH_COARSE] = coarse
        if np.all(np.diff(r) == 1):
            layer[r[0] : r[-1] + 1] = block
        else:
            layer[r] = block
        row_fine[r] = (fine != legend.IGNORE).reshape(len(r), -1).sum(1)
        row_coarse[r] = (coarse != legend.IGNORE).reshape(len(r), -1).sum(1)
        cflat = coarse.reshape(len(r), -1)
        for k in range(kc):
            row_coarse_hist[r, k] = (cflat == k).sum(1)
        flat = fine.reshape(len(r), -1)
        for k in range(kf):
            row_fine_frac[r, k] = (flat == k).sum(1) / float(crop * crop)
    layer.flush()
    del layer
    return {
        "row_fine_px": row_fine,
        "row_coarse_px": row_coarse,
        "row_fine_frac": row_fine_frac,
        "row_coarse_hist": row_coarse_hist,
    }


def _finish_side(
    side_dir: str,
    set_dir: str,
    meta: dict[str, Any],
    legend: Any,
    counts: dict[str, np.ndarray],
    valid: np.ndarray,
    dists: dict[str, np.ndarray],
    extra_meta: dict[str, Any],
    git_commit: str | None,
    started: float,
) -> dict[str, Any]:
    """``valid.npy``, ``stats/eucrop_px.npz``, ``eval_distance_km.npz``, ``meta.json``."""
    n, crop = int(meta["num_rows"]), int(meta["crop_px"])
    np.save(os.path.join(side_dir, "valid.npy"), valid)
    np.savez(os.path.join(side_dir, "eval_distance_km.npz"), **dists)
    build_id = uuid.uuid4().hex
    # Class counts over the valid rows only (what the head trains on).
    frac = counts["row_fine_frac"]
    fine_px = np.rint(frac[valid].astype(np.float64).sum(0) * crop * crop).astype(
        np.int64
    )
    fine_rows = (frac[valid] > 0).sum(0).astype(np.int64)
    coarse_px = counts["row_coarse_hist"][valid].astype(np.int64).sum(0)
    np.savez(
        os.path.join(side_dir, "stats", "eucrop_px.npz"),
        fine_px=fine_px,
        coarse_px=coarse_px,
        fine_rows=fine_rows,
        fine_classes=np.array(legend.FINE_CLASSES),
        coarse_classes=np.array(legend.COARSE_CLASSES),
        row_fine_px=counts["row_fine_px"],
        row_coarse_px=counts["row_coarse_px"],
        row_fine_frac=frac,
        build_id=build_id,
        num_rows=n,
        num_valid_rows=int(valid.sum()),
    )
    total_px = max(1, int(valid.sum()) * crop * crop)
    side_meta = {
        "format_version": FORMAT_VERSION,
        "layer": LAYER,
        "build_id": build_id,
        "parent_build_id": meta["build_id"],
        "parent_dir": os.path.abspath(set_dir),
        "num_rows": n,
        "crop_px": crop,
        "channels": [
            {"channel": legend.CH_FINE, "name": "fine", "ignore": legend.IGNORE},
            {"channel": legend.CH_COARSE, "name": "coarse", "ignore": legend.IGNORE},
            {
                "channel": legend.CH_EDGE,
                "name": "edge",
                "ignore": legend.IGNORE,
                "note": "always 255: CDL holds class codes, not field IDs",
            },
        ],  # fmt: skip
        "fine_classes": list(legend.FINE_CLASSES),
        "coarse_classes": list(legend.COARSE_CLASSES),
        "label_source": "USDA NASS Cropland Data Layer (public domain), crop codes only",
        "legend_cdl": legend.cdl_legend_records(),
        "cdl_spring_north_lat": legend.CDL_SPRING_NORTH_LAT,
        "rules": rules_text(),
        "us_trees_waiver": US_TREES_WAIVER,
        "no_geolocation": NO_GEOLOCATION,
        "spec": "research/v2_levers.md critic section 4, Build 2. CDL-DENSE v2 (L1, L3, L4, F3)",
        **extra_meta,
        "summary": {
            "valid_rows": int(valid.sum()),
            "fine_px_share_of_valid_rows": float(fine_px.sum() / total_px),
            "fine_px": {k: int(v) for k, v in zip(legend.FINE_CLASSES, fine_px)},
            "fine_rows_any": {
                k: int(v) for k, v in zip(legend.FINE_CLASSES, fine_rows)
            },
            "coarse_px": {k: int(v) for k, v in zip(legend.COARSE_CLASSES, coarse_px)},
            "eval_distance_km_min_valid": {
                k: float(v[valid].min())
                for k, v in dists.items()
                if k.startswith(("dist_", "win_")) and valid.any()
            },  # fmt: skip
        },
        "build": {
            "argv": sys.argv,
            "git_commit": git_commit or "unknown",
            "host": socket.gethostname(),
            "seconds": time.time() - started,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
    save_json(os.path.join(side_dir, "meta.json"), side_meta)
    return side_meta


def _cdl_column(meta: dict[str, Any]) -> int:
    names = [m["name"] for m in meta["modalities"]]
    return names.index("cdl")


def window_geometry(
    epsg: np.ndarray, sx0: np.ndarray, sy0: np.ndarray, hw: np.ndarray, crop: int
) -> dict[str, np.ndarray]:
    """Each row's stored window: zone pixel top-left, centre and corner lon/lat."""
    wx0 = np.asarray(sx0, np.int64) + hw[:, 1].astype(np.int64)
    wy0 = np.asarray(sy0, np.int64) + hw[:, 0].astype(np.int64)
    out = boxes_lonlat(epsg, wx0, wy0, crop)
    out.update(epsg=np.asarray(epsg), wx0=wx0, wy0=wy0)
    return out


def step_layers(args: argparse.Namespace) -> None:
    """Side layers of built CDL-DENSE sets (from their stored cdl crops)."""
    legend = load_legend()
    src = args.src
    plan = dict(np.load(os.path.join(args.work, f"plan{PLAN_PX}_{src}.npz")))
    for item in args.set:
        name, dirs = item.split("=", 1)
        set_dir, side_dir = dirs.split(":")
        refuse_existing(side_dir)
        started = time.time()
        meta = json.load(open(os.path.join(set_dir, "meta.json")))
        n, crop = int(meta["num_rows"]), int(meta["crop_px"])
        si = np.load(os.path.join(set_dir, "index", "source_index.npy"))
        hw = np.load(os.path.join(set_dir, "index", "crop_hw.npy")).astype(np.int64)
        if (
            crop != PLAN_PX
            or not np.array_equal(si, plan["source_index"])
            or not np.array_equal(hw, plan["crop_hw"])
        ):
            raise ValueError(f"{set_dir}: rows / windows are not plan{PLAN_PX}_{src}'s")
        present = np.load(os.path.join(set_dir, "index", "present.npy"))[
            :, _cdl_column(meta)
        ]
        row_ok = np.load(os.path.join(set_dir, "index", "valid.npy"))
        cdl = np.load(os.path.join(set_dir, "cdl.npy"), mmap_mode="r")
        near = plan["near_us_trees"].astype(bool)
        counts = _write_side(
            side_dir, n, crop, legend, np.arange(n),
            lambda a, b: np.asarray(cdl[a:b, :, :, 0, 0]), plan["lat"], near,
        )  # fmt: skip
        win = window_geometry(plan["epsg"], plan["x0"], plan["y0"], hw, crop)
        wfp = {"epsg": win["epsg"], "x0": win["wx0"], "y0": win["wy0"], "size": crop,
               "lat": win["lat"], "lon": win["lon"]}  # fmt: skip
        wd = {f"win_{k}_km": v for k, v in eval_distances(args.work, wfp).items()}
        sd = {k: plan[f"dist_{k}_km"] for k in ("canada", US_TREES, *KEEPOUT_EVALS)}
        f = mask_flags(sd)
        year_ok = plan["season_months"] >= MIN_SEASON_MONTHS
        if not (year_ok.all() and f["canada_ok"].all() and f["keepout_ok"].all()):
            raise ValueError(f"{name}: plan rows inside a mask")
        if not np.array_equal(f["near_us_trees"], near):
            raise ValueError(f"{name}: US-trees flags differ from the plan's")
        win_ok = (wd["win_canada_km"] > CANADA_KM) & np.all(
            [wd[f"win_{e}_km"] > KEEPOUT_KM for e in KEEPOUT_EVALS], axis=0
        )
        if not win_ok.all():
            raise ValueError(f"{name}: windows inside a mask ({(~win_ok).sum()})")
        valid = row_ok & present & (counts["row_fine_px"] > 0)
        dists = {
            **wd,
            **{f"dist_{k}_km": v for k, v in sd.items()},
            "near_us_trees": near,
            "cdl_year": plan["cdl_year"],
            "img_year": plan["img_year"],
            "season_months": plan["season_months"],
            "lat": win["lat"].astype(np.float32),
            "lon": win["lon"].astype(np.float32),
        }
        side_meta = _finish_side(
            side_dir, set_dir, meta, legend, counts, valid, dists,
            {
                "product": "CDL-DENSE",
                "source": str(plan["source"]),
                "plan": os.path.join(os.path.abspath(args.work), f"plan{PLAN_PX}_{src}.npz"),
                "rows_checked_after_build": {
                    "cdl_present": int(present.sum()),
                    "row_valid": int(row_ok.sum()),
                    "windows_in_mask": int((~win_ok).sum()),
                    "near_us_trees_rows": int(near.sum()),
                },
                "cdl_years": dict(collections.Counter(plan["cdl_year"].tolist())),
            },
            args.git_commit, started,
        )  # fmt: skip
        print(f"{name}: {n} rows, {int(valid.sum())} valid, fine share "
              f"{side_meta['summary']['fine_px_share_of_valid_rows']:.3f}, "
              f"{time.time() - started:.0f}s", flush=True)  # fmt: skip


def step_mainlayers(args: argparse.Namespace) -> None:
    """E-US-A: CDL crop labels on the US rows of main compact sets (every row listed)."""
    legend = load_legend()
    for item in args.set:
        name, dirs = item.split("=", 1)
        set_dir, side_dir = dirs.split(":")
        refuse_existing(side_dir)
        started = time.time()
        meta = json.load(open(os.path.join(set_dir, "meta.json")))
        n, crop = int(meta["num_rows"]), int(meta["crop_px"])
        if MAIN_SOURCE.rstrip("/") != str(meta["source"]).rstrip("/"):
            raise ValueError(f"{set_dir}: not a set of the main H5 source")
        idx = os.path.join(set_dir, "index")
        present = np.load(os.path.join(idx, "present.npy"))[:, _cdl_column(meta)]
        row_ok = np.load(os.path.join(idx, "valid.npy"))
        si = np.load(os.path.join(idx, "source_index.npy")).astype(np.int64)
        hw = np.load(os.path.join(idx, "crop_hw.npy")).astype(np.int64)
        ts = np.load(os.path.join(idx, "timestamps.npy"), mmap_mode="r")
        nts = np.load(os.path.join(idx, "num_timestamps.npy"))
        rows = np.flatnonzero(present)
        fp = main_footprints(si[rows])
        cdl_year = main_cdl_years(fp)
        tsr = np.asarray(ts[rows])
        months = season_months(tsr, nts[rows], cdl_year)
        img_year = majority_year(tsr, nts[rows])
        sgeo = boxes_lonlat(fp["epsg"], fp["x0"], fp["y0"], SAMPLE_PX)
        fpd = {"epsg": fp["epsg"], "x0": fp["x0"], "y0": fp["y0"], "size": SAMPLE_PX,
               "lat": sgeo["lat"], "lon": sgeo["lon"]}  # fmt: skip
        sd = eval_distances(args.work, fpd)
        f = mask_flags(sd)
        print(f"{name}: distances {time.time() - started:.0f}s", flush=True)
        cdl = np.load(os.path.join(set_dir, "cdl.npy"), mmap_mode="r")
        counts = _write_side(
            side_dir, n, crop, legend, rows,
            lambda a, b: np.asarray(cdl[rows[a:b], :, :, 0, 0]), sgeo["lat"],
            f["near_us_trees"],
        )  # fmt: skip
        year_ok = (cdl_year > 0) & (months >= MIN_SEASON_MONTHS)
        labelled = counts["row_fine_px"][rows] > 0
        ok = row_ok[rows] & year_ok & f["canada_ok"] & f["keepout_ok"] & labelled
        valid = np.zeros(n, bool)
        valid[rows] = ok
        win = window_geometry(fp["epsg"], fp["x0"], fp["y0"], hw[rows], crop)

        def full(v: np.ndarray, fill: Any) -> np.ndarray:
            return _scatter(n, rows, v, fill)

        dists = {
            **{f"dist_{g}_km": full(v, np.inf) for g, v in sd.items()},
            "near_us_trees": full(f["near_us_trees"], False),
            "cdl_year": full(cdl_year, -1),
            "img_year": full(img_year, -1),
            "season_months": full(months, -1),
            "lat": full(win["lat"].astype(np.float32), np.nan),
            "lon": full(win["lon"].astype(np.float32), np.nan),
            "us_row": present,
        }
        steps = {
            "us_rows": len(rows),
            "row_invalid": int((~row_ok[rows]).sum()),
            "year_matched": int(year_ok.sum()),
            "and_outside_canada_10km": int((year_ok & f["canada_ok"]).sum()),
            "and_outside_keepout_2km": int(
                (year_ok & f["canada_ok"] & f["keepout_ok"]).sum()
            ),
            "and_a_labelled_pixel": int(ok.sum()),
            "valid_near_us_trees": int((ok & f["near_us_trees"]).sum()),
            "within_2km": {
                g: int((sd[g] <= KEEPOUT_KM).sum()) for g in (US_TREES, *KEEPOUT_EVALS)
            },
        }
        side_meta = _finish_side(
            side_dir, set_dir, meta, legend, counts, valid, dists,
            {
                "product": "E-US-A",
                "source": meta["source"],
                "rows": steps,
                "cdl_years_valid": dict(collections.Counter(cdl_year[ok].tolist())),
                "note": "rows without CDL (outside the US) are 255 and invalid",
            },
            args.git_commit, started,
        )  # fmt: skip
        print(f"{name}: {n} rows, {len(rows)} US, {int(valid.sum())} valid, fine share "
              f"{side_meta['summary']['fine_px_share_of_valid_rows']:.3f}, "
              f"{time.time() - started:.0f}s", flush=True)  # fmt: skip


def _scatter(n: int, rows: np.ndarray, values: np.ndarray, fill: Any) -> np.ndarray:
    """``values`` at ``rows`` of an ``n`` array filled with ``fill``."""
    values = np.asarray(values)
    dtype = np.float32 if isinstance(fill, float) else values.dtype
    out = np.full(n, fill, dtype=dtype)
    out[rows] = values
    return out


# --------------------------------------------------------------------------- stats / geo


def step_mergestats(args: argparse.Namespace) -> None:
    """Class counts over several labelled sets, each weighted by its share of the steps.

    Per set: its valid rows' class pixels (``stats/eucrop_px.npz``) over all its rows
    (rows are drawn uniformly; invalid ones add nothing) x its step share, i.e. the
    expected class pixels per step; summed. ``class_balance_weights`` is scale-free, so
    only the ratios matter.
    """
    legend = load_legend()
    refuse_existing(args.out)
    fine = np.zeros(len(legend.FINE_CLASSES))
    coarse = np.zeros(len(legend.COARSE_CLASSES))
    parts = []
    for item in args.part:
        side, share = item.rsplit(":", 1)
        with np.load(os.path.join(side, "stats", "eucrop_px.npz")) as f:
            names = tuple(str(x) for x in f["fine_classes"])
            if names != tuple(legend.FINE_CLASSES):
                raise ValueError(f"{side}: not the legend's classes")
            rows = int(f["num_rows"])
            fine += float(share) * f["fine_px"] / max(rows, 1)
            coarse += float(share) * f["coarse_px"] / max(rows, 1)
        parts.append({"side": side, "share": float(share), "rows": rows})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        fine_px=fine,
        coarse_px=coarse,
        fine_classes=np.array(legend.FINE_CLASSES),
        coarse_classes=np.array(legend.COARSE_CLASSES),
        parts=json.dumps(parts),
    )
    share = np.round(fine / fine.sum(), 4).tolist()
    print(json.dumps({"out": args.out, "parts": parts,
                      "fine_share": dict(zip(legend.FINE_CLASSES, share))}, indent=1))  # fmt: skip


def step_rowsgeo(args: argparse.Namespace) -> None:
    """One record per labelled row of the given sets, for the leakage audit."""
    refuse_existing(args.out)
    cols: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    for item in args.set:
        name, rest = item.split("=", 1)
        set_dir, side_dir, kind = rest.split(":")
        meta = json.load(open(os.path.join(set_dir, "meta.json")))
        crop = int(meta["crop_px"])
        si = np.load(os.path.join(set_dir, "index", "source_index.npy")).astype(
            np.int64
        )
        hw = np.load(os.path.join(set_dir, "index", "crop_hw.npy")).astype(np.int64)
        valid = np.load(os.path.join(side_dir, "valid.npy"))
        d = dict(np.load(os.path.join(side_dir, "eval_distance_km.npz")))
        if kind == "eusa":  # E-US-A: the valid rows of a main set
            rows = np.flatnonzero(valid)
            fp = main_footprints(si[rows])
            sample_id = np.full(len(rows), -1, np.int64)
            src_name = MAIN_SOURCE
        else:  # a CDL-DENSE set built from plan32_<kind>.npz: every row
            plan = dict(np.load(os.path.join(args.work, f"plan{PLAN_PX}_{kind}.npz")))
            rows = np.arange(len(si))
            fp = {"epsg": plan["epsg"], "x0": plan["x0"], "y0": plan["y0"]}
            sample_id = plan["sample_id"]
            src_name = SOURCES[kind]
        win = window_geometry(fp["epsg"], fp["x0"], fp["y0"], hw[rows], crop)
        sgeo = boxes_lonlat(fp["epsg"], fp["x0"], fp["y0"], SAMPLE_PX)
        cols["set"].append(np.full(len(rows), name))
        cols["source"].append(np.full(len(rows), src_name))
        cols["row"].append(rows)
        cols["valid"].append(valid[rows])
        cols["source_index"].append(si[rows])
        cols["sample_id"].append(np.asarray(sample_id))
        cols["cdl_year"].append(np.asarray(d["cdl_year"])[rows])
        cols["img_year"].append(np.asarray(d["img_year"])[rows])
        cols["near_us_trees"].append(np.asarray(d["near_us_trees"])[rows])
        cols["crop_px"].append(np.full(len(rows), crop))
        cols["epsg"].append(np.asarray(fp["epsg"]))
        cols["win_x0"].append(win["wx0"])
        cols["win_y0"].append(win["wy0"])
        cols["lat"].append(win["lat"])
        cols["lon"].append(win["lon"])
        cols["corners_lon"].append(win["corners_lon"])
        cols["corners_lat"].append(win["corners_lat"])
        cols["sample_lat"].append(sgeo["lat"])
        cols["sample_lon"].append(sgeo["lon"])
        cols["sample_corners_lon"].append(sgeo["corners_lon"])
        cols["sample_corners_lat"].append(sgeo["corners_lat"])
        for g in ("canada", US_TREES, *KEEPOUT_EVALS):
            cols[f"sample_dist_{g}_km"].append(np.asarray(d[f"dist_{g}_km"])[rows])
        print(f"{name}: {len(rows)} rows", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez_compressed(
        args.out,
        **out,
        readme=np.array(
            "One record per labelled row (CDL-DENSE: every row; E-US-A: valid rows). "
            "lat/lon/corners: the row's stored window (corners NW, NE, SE, SW); "
            "sample_*: its 128 px H5 sample footprint; source_index: sample index in the "
            "#705 H5 set (osm_sampling_h5_20261219, 1139100 samples); cdl_year: CDL map "
            "year (10_cdl.csv); img_year: majority year of the 12 timestamps; "
            "near_us_trees: within 2 km of a US-trees window (only annual codes labelled); "
            "sample_dist_*: box-to-box km from the sample footprint to the nearest eval "
            "window of that group (canada = coarse + fine, catalog + year-aligned)."
        ),
    )
    print(json.dumps({k: list(v.shape) for k, v in out.items()}))


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "step",
        choices=["evalgeo", "pass1", "geometry", "select", "layers", "mainlayers",
                 "mergestats", "rowsgeo"],
    )  # fmt: skip
    p.add_argument("--work", required=True)
    p.add_argument("--src", choices=sorted(SOURCES))
    p.add_argument("--sources", default="main", help="select: comma-separated sources")
    p.add_argument("--procs", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="pass1: random subset (pilot)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--tiers", default="A", help="select: A (>= 50%%) and/or B (>= 25%%)"
    )
    p.add_argument("--target", type=int, default=0, help="select: max rows per source")
    p.add_argument(
        "--set",
        action="append",
        help="name=<set dir>:<side dir> (rowsgeo: name=<set>:<side>:<eusa|main>)",
    )
    p.add_argument("--part", action="append", help="mergestats: <side dir>:<share>")
    p.add_argument("--out", help="mergestats / rowsgeo output file")
    p.add_argument("--git-commit", default=None)
    args = p.parse_args()
    os.makedirs(args.work, exist_ok=True)
    {
        "evalgeo": step_evalgeo,
        "pass1": step_pass1,
        "geometry": step_geometry,
        "select": step_select,
        "layers": step_layers,
        "mainlayers": step_mainlayers,
        "mergestats": step_mergestats,
        "rowsgeo": step_rowsgeo,
    }[args.step](args)


if __name__ == "__main__":
    main()
