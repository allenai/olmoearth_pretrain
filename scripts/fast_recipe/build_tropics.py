#!/usr/bin/env python3
r"""Build A3a TROPICS-PALM: palm-type labelled extra rows ``fr_tp32`` (CPU, model-free).

``research/v2_levers.md`` A3 and its critic review (verdict A3a; L1, L5, F1, F3, F4), with
the main session's rulings for this build. Extra training rows for the lean path
(``FR_LEAN_EXTRA_ROWS``) whose side layer ``fr_tp32_tropics`` carries oil-palm labels in
the Descals eval's own label space (industrial / smallholder / other), palm presence and a
tropical tree-crop / land-use type, from independent, licensed sources only.

Imagery pools (H5, 128 px samples; no new materialization):

* ``osm705``: the #705 osm_sampling set, samples not in fr_c32;
* ``presto``, ``osm_recent``: 256 px rslearn grid tiles x 4 subtiles, like #705;
* ``open_set``: the open-set label bank (128 px windows), only the slugs of
  :data:`OPEN_SET_SLUGS` (ForestNet, Cam-ForestNet, the SE Asia rubber map), each sample
  refused if its ``slug`` or any of its ``other_slugs`` is banned (:func:`banned_slug`).
* Never ``candidates`` (provenance unconfirmed).

Label sources (``research/tropics_build/sources.md`` has URLs, licences, sizes):

* Danylo et al. 2021 oil-palm extent and year of first detection (IDN / MYS / THA, 30 m,
  CC BY 4.0, IIASA DARE);
* GFW oil-palm concessions v2025 public file (CC BY 4.0; it excludes Indonesia, whose
  concessions GFW restricts to view-only);
* OpenStreetMap tree-crop / land-use polygons (ODbL; ``build_tropics_osm.py``);
* ForestNet, Cam-ForestNet and the SE Asia rubber map from the open-set bank (via
  ``build_compact_crops --raw-side open_set``).

Steps (each writes into ``--work`` and refuses to redo a finished step):

1. ``candidates``: every pool sample's footprint (EPSG, top-left 10 m pixel), country,
   distance to every eval's windows (box to box, all splits) and masks: a sample is
   dropped when its 128 px footprint is within 5 km of a Descals, Africa crop mask or
   Ethiopia window, or within 2 km of any other eval window (``eval_windows_v2.json``;
   m-eurosat has no geolocation, so no keep-out can be applied for it).
2. ``build_tropics_osm.py`` (osmium environment): OSM class rasters per kept candidate.
3. ``labels``: per candidate sample the 4-channel label on its 128 px grid (Danylo,
   concessions, OSM, open-set band, imagery year from the H5 timestamps), then the best
   one or two 32 px windows.
4. ``select``: caps per country and stratum; rows in a seeded random order; the
   multi-source plan for ``build_compact_crops --plan-file`` (``source_dirs`` /
   ``source_set``).
5. ``layers``: ``fr_tp32_tropics`` (``tropics.npy`` (N, 32, 32, 1, 4) uint8, ``valid.npy``,
   ``stats/tropics_px.npz``, ``meta.json`` with a self-describing legend),
   ``fr_tp32_evaldist`` (the 9-column eval-distance row layer) and the auditor's row list
   ``research/tropics_build/rows_geo.npz``.

Runs in the repo venv (numpy, h5py + hdf5plugin, geopandas, shapely, pyproj, rasterio,
scipy).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import socket
import sys
import time
import uuid
from multiprocessing import get_context
from typing import Any

import numpy as np

FAST = "/weka/dfive-default/josiah/fast_recipe"
HELIOS = "/weka/dfive-default/helios/dataset"
POOLS: dict[str, dict[str, Any]] = {
    "osm705": {
        "id": 0,
        "kind": "grid4",
        "path": f"{HELIOS}/osm_sampling_h5_20261219/h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
        "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_"
        "worldcover_worldpop_wri_canopy_height_map/1139100",
    },
    "presto": {
        "id": 1,
        "kind": "grid4",
        "path": f"{HELIOS}/presto/h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
        "cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_"
        "worldcover_wri_canopy_height_map/469728",
    },
    "osm_recent": {
        "id": 2,
        "kind": "grid4",
        "path": f"{HELIOS}/osm_recent/h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
        "cdl_gse_landsat_nisar_asc_nisar_desc_openstreetmap_raster_sentinel1_"
        "sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_wri_canopy_height_map/399848",
    },
    "open_set": {
        "id": 3,
        "kind": "window1",
        "path": f"{HELIOS}/open_set_dataset/h5py_data_w_missing_timesteps_zstd_3_128_x_1/"
        "cdl_landsat_open_set_open_set_change_boundary_open_set_regression_"
        "openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_"
        "wri_canopy_height_map/1448494",
    },
}
POOL_NAMES = sorted(POOLS, key=lambda k: POOLS[k]["id"])
OPEN_SET_ROOT = f"{HELIOS}/open_set_dataset"
OPEN_SET_FILTER = f"{OPEN_SET_ROOT}/filters/open_set_hq_v1_1448494.csv"
OPEN_SET_WINDOWS = f"{OPEN_SET_ROOT}/10_open_set.csv"
# The open-set CSV's (col, row) is the window's centre pixel: the H5 latlon is that
# pixel's centre (7 m from its corner) and the static SRTM band of open-set samples
# matches #705 tiles at x0 = col - 64 (research/tropics_build/open_set_geometry.json).
OPEN_SET_HALF = 64
GRID_705 = f"{FAST}/research/eurolu_data/h5_sample_grid.npz"
MAIN_SETS = (f"{FAST}/datasets/fr_c32",)
NATURAL_EARTH = f"{FAST}/research/eurolu_data/naturalearth/ne_10m_admin_0_countries.shp"
EVAL_WINDOWS = f"{FAST}/datasets/eval_windows_v2.json"
DOWNLOADS = f"{FAST}/research/tropics_build/downloads"
DANYLO_GLOB = f"{DOWNLOADS}/danylo2021/extracted/*/op_extent_age_05-*.tif"
GFW_SHP = (
    f"{DOWNLOADS}/gfw_oil_palm_v2025/extracted/"
    "gfw_global_oil_palm_concessions_v2025_public.shp"
)
FORMAT_VERSION = 1
LAYER = "tropics"
TILE_PX = 256
SAMPLE_PX = 128
PIXEL_M = 10.0
EARTH_KM = 6371.0088
WINDOW_PX = 32

# Keep-outs (rulings for this build): every channel invalid near these evals.
TROPICAL_EVALS = ("descals", "africa_crop_mask", "ethiopia_crops")
TROPICAL_KM = 5.0
OTHER_KM = 2.0
# Candidate band for the grid pools (tile centre |lat|): oil palm grows within ~20 deg.
MAX_ABS_LAT = 25.0

# Open-set slugs used, and the patterns refused on slug and other_slugs.
OPEN_SET_SLUGS = (
    "forestnet",
    "cam_forestnet_congo_basin_drivers",
    "rubber_rubber_related_deforestation_se_asia",
)
BANNED_SLUG_PATTERNS = (
    r"^concept:",  # eval-derived open-set concepts (oil palm concepts are Descals points)
    r"^olmoearth_",  # OlmoEarth eval copies
    r"descals",
    r"^cropharvest",
    r"^worldcereal_reference_data_module",
    r"ethiopian_crop_type",
    r"^sdpt",
    r"fields_of_the_world|^ftw",
    r"landcover_ai|landcoverai",
    r"cavm",
    r"nusantara",
    r"danylo_open_set",  # placeholder: Danylo is read only from the DARE raster
)

# Danylo: pixel value v > 0 = oil palm first detected in year 1980 + v (values 7..37,
# i.e. 1987..2017; 0 = no oil palm detected). Countries it maps (west of 130 E).
DANYLO_COUNTRIES = ("IDN", "MYS", "THA")
DANYLO_MAX_LON = 130.0
DANYLO_YEAR0 = 1980
DANYLO_MAP_YEAR = 2017
# A pixel Danylo does not map as palm counts as "not palm" only on imagery up to this
# year (the 2017 map misses younger plantations; critic: <= 2019).
DANYLO_NEG_MAX_YEAR = 2019

IGNORE = 255
# Side-layer channels.
CH_PALM, CH_PALM_ANY, CH_FINE, CH_CROP = 0, 1, 2, 3
NUM_CHANNELS = 4
PALM_CLASSES = ("other", "industrial_oil_palm", "smallholder_oil_palm")
PALM_ANY_CLASSES = ("not_oil_palm", "oil_palm")
FINE_CLASSES = (
    "oil_palm",  # 0
    "rubber",  # 1
    "cocoa",  # 2
    "coffee",  # 3
    "tea",  # 4
    "coconut",  # 5
    "banana",  # 6
    "fruit_orchard",  # 7: other fruit / nut trees
    "timber_plantation",  # 8: acacia, eucalyptus, teak, pine, pulpwood
    "other_tree_plantation",  # 9: mixed / other large-scale / other palms (areca, sago)
    "rice",  # 10
    "other_cropland",  # 11
    "grassland_shrubland",  # 12
    "forest",  # 13: natural / secondary forest
    "built",  # 14
    "water",  # 15: incl. aquaculture ponds
    "bare_mining",  # 16
    "wetland",  # 17: incl. mangrove
)
FINE_INDEX = {name: i for i, name in enumerate(FINE_CLASSES)}
# Coarse map of the fine classes (for a head that wants fewer classes).
FINE_COARSE = {
    "oil_palm": "oil_palm",
    "rubber": "tree_crop",
    "cocoa": "tree_crop",
    "coffee": "tree_crop",
    "tea": "tree_crop",
    "coconut": "tree_crop",
    "banana": "tree_crop",
    "fruit_orchard": "tree_crop",
    "timber_plantation": "tree_plantation",
    "other_tree_plantation": "tree_plantation",
    "rice": "cropland",
    "other_cropland": "cropland",
    "grassland_shrubland": "natural",
    "forest": "natural",
    "wetland": "natural",
    "built": "other",
    "water": "other",
    "bare_mining": "other",
}
COARSE_CLASSES = (
    "oil_palm",
    "tree_crop",
    "tree_plantation",
    "cropland",
    "natural",
    "other",
)
CROP_CLASSES = ("not_cropland", "cropland")

# Open-set class (global id) -> (fine class or None, palm code): palm code 0 not palm,
# 1 industrial oil palm, 2 smallholder oil palm, 3 oil palm of unknown type, None unknown.
OPEN_SET_CLASSES: dict[int, tuple[str | None, int | None, str]] = {
    # ForestNet (Irvin et al. 2020): drivers of 2001-2016 forest loss, Indonesia.
    1151: ("oil_palm", 1, "forestnet:oil_palm_plantation"),
    1152: ("other_cropland", 0, "forestnet:small_scale_agriculture"),
    1153: ("timber_plantation", 0, "forestnet:timber_plantation"),
    1154: ("grassland_shrubland", 0, "forestnet:grassland_shrubland"),
    1155: ("other_tree_plantation", None, "forestnet:small_scale_mixed_plantation"),
    1156: ("other_tree_plantation", 0, "forestnet:other_large_scale_plantations"),
    1157: ("oil_palm", 2, "forestnet:small_scale_oil_palm_plantation"),
    1158: ("forest", 0, "forestnet:secondary_forest"),
    1159: (None, None, "forestnet:other"),
    1160: ("bare_mining", 0, "forestnet:mining"),
    1161: ("forest", 0, "forestnet:logging"),
    1162: ("water", 0, "forestnet:fish_pond"),
    # Cam-ForestNet (Debus et al. 2024): drivers of forest loss, Congo Basin.
    104: (None, None, "cam_forestnet:background"),
    105: ("forest", 0, "cam_forestnet:selective_logging"),
    106: ("timber_plantation", 0, "cam_forestnet:timber_plantation"),
    107: ("other_cropland", 0, "cam_forestnet:small_scale_maize_plantation"),
    108: ("oil_palm", 2, "cam_forestnet:small_scale_oil_palm_plantation"),
    109: ("bare_mining", 0, "cam_forestnet:mining"),
    110: ("oil_palm", 1, "cam_forestnet:oil_palm_plantation"),
    111: (None, None, "cam_forestnet:wildfire"),
    112: ("other_tree_plantation", 0, "cam_forestnet:small_scale_other_plantation"),
    113: ("rubber", 0, "cam_forestnet:rubber_plantation"),
    114: ("forest", 0, "cam_forestnet:hunting"),
    115: ("other_tree_plantation", 0, "cam_forestnet:other_large_scale_plantations"),
    116: (None, None, "cam_forestnet:other"),
    117: ("grassland_shrubland", 0, "cam_forestnet:grassland_shrubland"),
    118: ("fruit_orchard", 0, "cam_forestnet:fruit_plantation"),
    119: ("built", 0, "cam_forestnet:infrastructure"),
    # SE Asia rubber map 2021 (Wang et al. 2023): non-rubber may be oil palm -> unknown.
    2999: (None, None, "rubber_se_asia:non-rubber"),
    3000: ("rubber", 0, "rubber_se_asia:rubber"),
}
OPEN_SET_NODATA = 65535

# OSM class codes written by build_tropics_osm.py: 0..17 = FINE_CLASSES, 254 = conflicting
# tree-crop tags (a palm polygon overlapping another tree crop), 255 = no polygon.
OSM_CONFLICT = 254
# OSM fine classes that also say "not oil palm" (explicit other tree crops, rice, built,
# water). Generic cropland, grass, forest, bare and wetland polygons say nothing about
# palm: OSM land cover can predate a conversion to palm.
OSM_NOT_PALM = tuple(
    FINE_INDEX[c]
    for c in (
        "rubber",
        "cocoa",
        "coffee",
        "tea",
        "coconut",
        "banana",
        "fruit_orchard",
        "timber_plantation",
        "other_tree_plantation",
        "rice",
        "built",
        "water",
    )
)


def banned_slug(slug: str) -> str | None:
    """The banned pattern a slug matches (None: allowed)."""
    for pat in BANNED_SLUG_PATTERNS:
        if re.search(pat, slug):
            return pat
    return None


def save_json(path: str, obj: Any) -> None:
    """Write ``obj`` as JSON (atomically)."""
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def git_commit() -> str:
    """The commit of the repo this script was committed to (or 'uncommitted')."""
    return os.environ.get("TROPICS_GIT_COMMIT", "uncommitted")


# --------------------------------------------------------------------------- geometry
# Box-to-box eval distances: the functions of build_eval_distance.py
# (josiah/fr-evalmasks, EVD-v2), copied so this builder runs on any branch.


def unit_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Points on the unit sphere."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def chord_of_km(km: np.ndarray | float) -> np.ndarray | float:
    """Unit-sphere chord length of a great-circle distance in km."""
    return 2.0 * np.sin(np.minimum(np.asarray(km, float) / EARTH_KM, math.pi) / 2.0)


def km_of_chord(chord: np.ndarray) -> np.ndarray:
    """Great-circle km of a unit-sphere chord length."""
    return 2.0 * EARTH_KM * np.arcsin(np.clip(np.asarray(chord, float) / 2.0, 0.0, 1.0))


def epsg_code(crs: str | int) -> int:
    """``EPSG:32636`` (or 32636) -> 32636."""
    if isinstance(crs, int | np.integer):
        return int(crs)
    text = str(crs).upper()
    if not text.startswith("EPSG:"):
        raise ValueError(f"unsupported CRS {crs!r}")
    return int(text.split(":", 1)[1])


def boxes_lonlat(
    epsg: np.ndarray, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centre lon/lat and ``[n, 4]`` corner lon/lat of pixel boxes in their zones."""
    from pyproj import Transformer

    n = len(epsg)
    lon = np.zeros(n)
    lat = np.zeros(n)
    clon = np.zeros((n, 4))
    clat = np.zeros((n, 4))
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{int(e)}", "EPSG:4326", always_xy=True)
        lon[m], lat[m] = tr.transform(
            (x0[m] + x1[m]) / 2.0 * PIXEL_M, -(y0[m] + y1[m]) / 2.0 * PIXEL_M
        )
        for k, (xs, ys) in enumerate(((x0, y0), (x1, y0), (x0, y1), (x1, y1))):
            clon[m, k], clat[m, k] = tr.transform(xs[m] * PIXEL_M, -ys[m] * PIXEL_M)
    return lon, lat, clon, clat


def box_gap_points(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per axis: the closest coordinates of intervals ``[a0, a1]`` and ``[b0, b1]``."""
    overlap = (b1 >= a0) & (b0 <= a1)
    mid = (np.maximum(a0, b0) + np.minimum(a1, b1)) / 2.0
    a = np.where(overlap, mid, np.where(b1 < a0, a0, a1))
    b = np.where(overlap, mid, np.where(b1 < a0, b1, b0))
    return a, b, overlap


def box_distances_km(
    row_epsg: np.ndarray,
    row_box_m: np.ndarray,
    win_corners_lon: np.ndarray,
    win_corners_lat: np.ndarray,
) -> np.ndarray:
    """Ground km between pairs of boxes (0 where they overlap).

    Windows are boxed in the row's zone; the geodesic joins the closest points.
    """
    from pyproj import Geod, Transformer

    n = len(row_epsg)
    out = np.zeros(n)
    geod = Geod(ellps="WGS84")
    for e in np.unique(row_epsg):
        m = np.flatnonzero(row_epsg == e)
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{int(e)}", always_xy=True)
        to_ll = Transformer.from_crs(f"EPSG:{int(e)}", "EPSG:4326", always_xy=True)
        ex, ny = to_utm.transform(
            win_corners_lon[m].ravel(), win_corners_lat[m].ravel()
        )
        ex = np.asarray(ex).reshape(-1, 4)
        ny = np.asarray(ny).reshape(-1, 4)
        box = row_box_m[m]
        rx, wx, ox = box_gap_points(box[:, 0], box[:, 2], ex.min(1), ex.max(1))
        ry, wy, oy = box_gap_points(box[:, 1], box[:, 3], ny.min(1), ny.max(1))
        apart = ~(ox & oy)
        if not apart.any():
            continue
        idx = np.flatnonzero(apart)
        lon_r, lat_r = to_ll.transform(rx[idx], ry[idx])
        lon_w, lat_w = to_ll.transform(wx[idx], wy[idx])
        _, _, dist_m = geod.inv(lon_r, lat_r, lon_w, lat_w)
        out[m[idx]] = np.asarray(dist_m) / 1000.0
    return out


def load_eval_windows(path: str = EVAL_WINDOWS) -> dict[str, dict[str, np.ndarray]]:
    """Per eval: window EPSG, pixel bounds, centre and corner lon/lat, split."""
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for name, rows in raw.items():
        if not isinstance(rows, list):
            continue
        epsg = np.array([epsg_code(r[5]) for r in rows], np.int64)
        b = np.array([r[6] for r in rows], np.float64)  # x0, y0, x1, y1 (pixels)
        lon, lat, clon, clat = boxes_lonlat(epsg, b[:, 0], b[:, 1], b[:, 2], b[:, 3])
        out[name] = dict(
            epsg=epsg,
            bounds=b,
            lon=lon,
            lat=lat,
            corners_lon=clon,
            corners_lat=clat,
            half_diag_km=np.hypot(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
            * PIXEL_M
            / 2.0
            / 1000.0,
            split=np.array([str(r[4]) for r in rows]),
        )
    return out


def nearest_box_km(
    fp: dict[str, np.ndarray],
    win: dict[str, np.ndarray],
    exact_km: float = 25.0,
    size_px: int = SAMPLE_PX,
) -> np.ndarray:
    """Per footprint: km to the nearest eval window.

    Footprints are ``size_px`` squares at ``x0, y0``; exact up to ``exact_km``, a lower
    bound beyond.
    """
    from scipy.spatial import cKDTree

    row_half_km = size_px * PIXEL_M * math.sqrt(2) / 2.0 / 1000.0
    reach_extra = row_half_km + float(win["half_diag_km"].max())
    tree = cKDTree(unit_xyz(win["lat"], win["lon"]))
    pts = unit_xyz(fp["lat"], fp["lon"])
    d1 = km_of_chord(tree.query(pts, k=1)[0])
    out = np.maximum(d1 - reach_extra, 0.0)
    close = np.flatnonzero(d1 <= exact_km + reach_extra)
    if not len(close):
        return out.astype(np.float32)
    radius = (d1[close] + reach_extra) * 1.01 + 0.05
    cand = tree.query_ball_point(pts[close], r=chord_of_km(radius))
    counts = np.array([len(c) for c in cand], np.int64)
    rows = np.repeat(close, counts)
    wins = np.fromiter((w for c in cand for w in c), np.int64, count=int(counts.sum()))
    x0 = fp["x0"][rows].astype(np.float64) * PIXEL_M
    y0 = fp["y0"][rows].astype(np.float64) * PIXEL_M
    span = size_px * PIXEL_M
    row_box = np.stack([x0, -(y0 + span), x0 + span, -y0], axis=1)
    dist = box_distances_km(
        fp["epsg"][rows], row_box, win["corners_lon"][wins], win["corners_lat"][wins]
    )
    best = np.full(len(fp["lat"]), np.inf)
    np.minimum.at(best, rows, dist)
    out[close] = best[close]
    if not np.isfinite(out).all():
        raise RuntimeError("a footprint near an eval got no candidate window")
    return out.astype(np.float32)


def tile_grid(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """The rslearn UTM grid tile (EPSG, col, row) of each 256 px tile centre.

    The standard zone of the centre, else the neighbouring zone in which the centre sits
    at a tile's centre (``build_eucrop.tile_grid``).
    """
    from pyproj import Transformer

    n = len(lat)
    zone = np.floor((lon + 180) / 6).astype(np.int64) + 1
    out_epsg = np.zeros(n, np.int64)
    out_col = np.zeros(n, np.int64)
    out_row = np.zeros(n, np.int64)
    best = np.full(n, np.inf)
    for dz in (0, -1, 1):
        z = np.clip(zone + dz, 1, 60)
        epsg = np.where(lat >= 0, 32600, 32700) + z
        for e in np.unique(epsg):
            m = (epsg == e) & (best > 1e-6)
            if not m.any():
                continue
            tr = Transformer.from_crs("EPSG:4326", f"EPSG:{e}", always_xy=True)
            east, north = tr.transform(lon[m], lat[m])
            fx = np.asarray(east) / (TILE_PX * PIXEL_M)
            fy = -np.asarray(north) / (TILE_PX * PIXEL_M)
            col, row = np.floor(fx), np.floor(fy)
            res = np.maximum(np.abs(fx - col - 0.5), np.abs(fy - row - 0.5))
            idx = np.flatnonzero(m)
            better = res < best[idx]
            idx = idx[better]
            best[idx] = res[better]
            out_epsg[idx] = e
            out_col[idx] = col[better]
            out_row[idx] = row[better]
    return {"epsg": out_epsg, "col": out_col, "row": out_row, "residual": best}


def countries(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """ADM0_A3 (Natural Earth 10m) of the country holding each point, else ``SEA``."""
    import geopandas as gpd

    ne = gpd.read_file(NATURAL_EARTH)[["ADM0_A3", "geometry"]]
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    hit = gpd.sjoin(pts, ne.to_crs("EPSG:4326"), how="left", predicate="within")
    hit = hit[~hit.index.duplicated(keep="first")]
    iso = hit["ADM0_A3"].reindex(range(len(lon))).fillna("SEA").to_numpy(dtype=object)
    return iso.astype("U4")


# --------------------------------------------------------------------------- pools


def grid4_geometry(name: str) -> dict[str, np.ndarray]:
    """Every sample of a 256 px x 4 subtile pool: EPSG, top-left pixel, sample index."""
    path = POOLS[name]["path"]
    ll = np.load(os.path.join(path, "latlon_distribution.npy")).astype(float)
    n = len(ll)
    if n % 4:
        raise ValueError(f"{name}: {n} samples, not 4 subtiles per tile")
    tiles = ll[::4]
    if not np.array_equal(np.repeat(tiles, 4, axis=0), ll):
        raise ValueError(f"{name}: subtiles of a tile do not share its centre")
    if name == "osm705":
        # The #705 grid from the build's own sample list (EUROLU, exact); a few tiles
        # sit off the 10 m grid's tile centres in latlon_distribution (residual 0.25).
        ref = np.load(GRID_705)
        g = {
            "epsg": ref["epsg"][::4].astype(np.int64),
            "col": ref["col"][::4].astype(np.int64),
            "row": ref["row"][::4].astype(np.int64),
        }
        if not np.allclose(ref["latlon"][::4], tiles, atol=1e-4):
            raise ValueError("osm705: h5_sample_grid.npz latlon differs from the H5's")
    else:
        g = tile_grid(tiles[:, 0], tiles[:, 1])
        if float(g["residual"].max()) > 1e-3:
            raise ValueError(
                f"{name}: tile centre off the grid by {g['residual'].max()}"
            )
    tile = np.arange(n) // 4
    sub = np.arange(n) % 4
    # Subtile order: sub % 2 = column block, sub // 2 = row block (checked on S2 edge
    # continuity for every pool, research/tropics_build/subtile_check.json).
    return dict(
        index=np.arange(n, dtype=np.int64),
        epsg=g["epsg"][tile],
        x0=g["col"][tile] * TILE_PX + (sub % 2) * SAMPLE_PX,
        y0=g["row"][tile] * TILE_PX + (sub // 2) * SAMPLE_PX,
        tile_lat=tiles[tile, 0],
        tile_lon=tiles[tile, 1],
    )


def open_set_geometry() -> dict[str, np.ndarray]:
    """The open-set samples of OPEN_SET_SLUGS: index, slug, EPSG, top-left pixel.

    Sample index -> window: the filter CSV gives each H5 sample's slug, the rslearn CSV
    each window's (crs, centre col, centre row); a window is matched to the sample of the
    same slug whose latlon is its centre pixel's centre (checked: every match within
    0.02 km; a few samples share a window position).
    """
    import pandas as pd
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    path = POOLS["open_set"]["path"]
    filt = pd.read_csv(OPEN_SET_FILTER, low_memory=False)
    ll = np.load(os.path.join(path, "latlon_distribution.npy"))
    win = pd.read_csv(OPEN_SET_WINDOWS)
    win["slug"] = win.example_id.str.rsplit("_", n=1).str[0]
    parts = []
    for slug in OPEN_SET_SLUGS:
        s = filt[filt.slug == slug]
        w = win[win.slug == slug].reset_index(drop=True)
        if len(s) != len(w) or w.example_id.duplicated().any():
            raise ValueError(f"{slug}: {len(s)} samples vs {len(w)} windows")
        lon = np.zeros(len(w))
        lat = np.zeros(len(w))
        for crs in w.crs.unique():
            m = (w.crs == crs).to_numpy()
            tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            lon[m], lat[m] = tr.transform(
                (w.col.to_numpy()[m] + 0.5) * PIXEL_M,
                -(w.row.to_numpy()[m] + 0.5) * PIXEL_M,
            )
        pts = ll[s.sample_index.to_numpy()]
        scale = np.cos(np.radians(lat))
        tree = cKDTree(np.c_[lat, lon * scale])
        d, j = tree.query(np.c_[pts[:, 0], pts[:, 1] * np.cos(np.radians(pts[:, 0]))])
        d_km = d * 111.2
        if float(d_km.max()) > 0.02:
            raise ValueError(f"{slug}: open-set window match failed ({d_km.max()} km)")
        # A window matched twice is one of several windows at the same place (same
        # geometry either way); the example_id of such samples may be a twin's.
        dup = len(j) - len(set(j.tolist()))
        print(f"{slug}: {len(j)} matched, {dup} shared windows", flush=True)
        w = w.iloc[j].reset_index(drop=True)
        parts.append(
            dict(
                index=s.sample_index.to_numpy().astype(np.int64),
                slug=np.array([slug] * len(s), dtype="U48"),
                other_slugs=s.other_slugs.fillna("")
                .astype(str)
                .to_numpy()
                .astype("U200"),
                example_id=w.example_id.to_numpy().astype("U64"),
                epsg=np.array([epsg_code(c) for c in w.crs], np.int64),
                x0=w.col.to_numpy().astype(np.int64) - OPEN_SET_HALF,
                y0=w.row.to_numpy().astype(np.int64) - OPEN_SET_HALF,
                match_km=d_km.astype(np.float32),
            )
        )
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def step_candidates(args: argparse.Namespace) -> None:
    """Footprints, countries, eval distances and masks of the pool samples."""
    path = os.path.join(args.work, "candidates.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    started = time.time()
    main_used = np.unique(
        np.concatenate(
            [np.load(os.path.join(d, "index", "source_index.npy")) for d in MAIN_SETS]
        )
    )
    cols: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    counts: dict[str, Any] = {}
    for name in POOL_NAMES:
        if POOLS[name]["kind"] == "grid4":
            g = grid4_geometry(name)
            keep = np.abs(g["tile_lat"]) <= MAX_ABS_LAT
            c = {"samples": len(keep), "abs_lat_le_25": int(keep.sum())}
            if name == "osm705":
                in_main = np.isin(g["index"], main_used)
                c["in_fr_c32"] = int((keep & in_main).sum())
                keep &= ~in_main
            n = int(keep.sum())
            cols["slug"].append(np.array([""] * n, dtype="U48"))
            cols["example_id"].append(np.array([""] * n, dtype="U64"))
        else:
            g = open_set_geometry()
            refused = np.array(
                [
                    banned_slug(s) is not None
                    or any(
                        banned_slug(o.strip())
                        for o in str(other).split(",")
                        if o.strip()
                    )
                    for s, other in zip(g["slug"], g["other_slugs"])
                ]
            )
            keep = ~refused
            c = {
                "samples": len(keep),
                "by_slug": dict(collections.Counter(g["slug"].tolist())),
                "refused_banned_slug_or_other_slugs": int(refused.sum()),
                "max_match_km": float(g["match_km"].max()),
            }
            n = int(keep.sum())
            cols["slug"].append(g["slug"][keep])
            cols["example_id"].append(g["example_id"][keep])
        counts[name] = c
        cols["pool"].append(np.full(n, POOLS[name]["id"], np.int8))
        for key in ("index", "epsg", "x0", "y0"):
            cols[key].append(g[key][keep].astype(np.int64))
        print(f"{name}: {n} candidates {time.time() - started:.0f}s", flush=True)
    cand = {k: np.concatenate(v) for k, v in cols.items()}
    s = SAMPLE_PX
    lon, lat, clon, clat = boxes_lonlat(
        cand["epsg"], cand["x0"], cand["y0"], cand["x0"] + s, cand["y0"] + s
    )
    cand.update(lon=lon, lat=lat, corners_lon=clon, corners_lat=clat)
    cand["iso3"] = countries(lon, lat)
    print(f"countries {time.time() - started:.0f}s", flush=True)
    evals = load_eval_windows()
    names = sorted(evals)
    dist = np.zeros((len(lon), len(names)), np.float32)
    for k, e in enumerate(names):
        dist[:, k] = nearest_box_km(cand, evals[e])
        print(f"dist {e} {time.time() - started:.0f}s", flush=True)
    near_trop = np.zeros(len(lon), bool)
    near_other = np.zeros(len(lon), bool)
    for k, e in enumerate(names):
        if e in TROPICAL_EVALS:
            near_trop |= dist[:, k] < TROPICAL_KM
        else:
            near_other |= dist[:, k] < OTHER_KM
    keep = ~near_trop & ~near_other
    cand.update(
        eval_dist_km=dist,
        eval_names=np.array(names),
        near_tropical_5km=near_trop,
        near_other_2km=near_other,
        keep=keep,
    )
    counts["masks"] = {
        "candidates": len(keep),
        "within_5km_descals_africa_ethiopia": int(near_trop.sum()),
        "within_2km_other_eval": int(near_other.sum()),
        "within_2km_other_eval_only": int((near_other & ~near_trop).sum()),
        "per_eval_within_rule_km": {
            e: int(
                (dist[:, k] < (TROPICAL_KM if e in TROPICAL_EVALS else OTHER_KM)).sum()
            )
            for k, e in enumerate(names)
        },
        "kept": int(keep.sum()),
        "kept_by_pool": {
            n: int((keep & (cand["pool"] == POOLS[n]["id"])).sum()) for n in POOL_NAMES
        },
        "removed_by_pool": {
            n: int((~keep & (cand["pool"] == POOLS[n]["id"])).sum()) for n in POOL_NAMES
        },
        "m-eurosat": "no geolocation: keep-out not applied",
    }
    counts["seconds"] = time.time() - started
    np.savez(path, **cand)
    save_json(os.path.join(args.work, "candidates.json"), counts)
    print(json.dumps(counts["masks"], indent=1))


# --------------------------------------------------------------------------- labels

MIN_LABELLED = 103  # 10% of a 32 px window
MIN_OSM_TREE_PX = 32  # OSM tree-crop pixels that make a non-Danylo sample a candidate
_L: dict[str, Any] = {}


def _lab_init(work: str, osm_prefix: str) -> None:
    import glob

    import geopandas as gpd
    import hdf5plugin  # noqa: F401
    import rasterio
    import shapely

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tiles = []
    for path in sorted(glob.glob(DANYLO_GLOB)):
        ds = rasterio.open(path)
        tiles.append((ds, ds.bounds, ds.res[0]))
    gfw = gpd.read_file(GFW_SHP)[["iso3", "geometry"]].to_crs("EPSG:4326")
    gfw = gfw[gfw.iso3 != "IDN"]  # not in the public file; refused if it ever is
    geoms = list(gfw.geometry)
    osm_index = np.load(os.path.join(work, f"{osm_prefix}_index.npy"))
    _L.update(
        danylo=tiles,
        gfw_tree=shapely.STRtree(geoms) if geoms else None,
        gfw_geoms=geoms,
        gfw_iso=list(gfw.iso3),
        osm_pos={int(c): j for j, c in enumerate(osm_index.tolist())},
        osm=np.load(os.path.join(work, f"{osm_prefix}_class.npy"), mmap_mode="r"),
        cand=dict(np.load(os.path.join(work, "candidates.npz"))),
        tr={},
    )


def _to_ll(epsg: int) -> Any:
    from pyproj import Transformer

    key = ("ll", epsg)
    if key not in _L["tr"]:
        _L["tr"][key] = Transformer.from_crs(
            f"EPSG:{epsg}", "EPSG:4326", always_xy=True
        )
    return _L["tr"][key]


def _to_utm(epsg: int) -> Any:
    from pyproj import Transformer

    key = ("utm", epsg)
    if key not in _L["tr"]:
        _L["tr"][key] = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{epsg}", always_xy=True
        )
    return _L["tr"][key]


def danylo_sample(epsg: int, x0: int, y0: int) -> np.ndarray:
    """Danylo values at the 128 x 128 pixel centres of a sample (nearest 30 m pixel)."""
    from rasterio.windows import Window

    xs = (x0 + 0.5 + np.arange(SAMPLE_PX)) * PIXEL_M
    ys = -(y0 + 0.5 + np.arange(SAMPLE_PX)) * PIXEL_M
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = _to_ll(epsg).transform(gx.ravel(), gy.ravel())
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    out = np.zeros(lon.shape, np.int16)
    for ds, b, res in _L["danylo"]:
        m = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top)
        if not m.any():
            continue
        col = np.floor((lon[m] - b.left) / res).astype(np.int64)
        row = np.floor((b.top - lat[m]) / res).astype(np.int64)
        c0, r0 = col.min(), row.min()
        win = ds.read(1, window=Window(c0, r0, col.max() - c0 + 1, row.max() - r0 + 1))
        out[m] = win[row - r0, col - c0]
    return out.reshape(SAMPLE_PX, SAMPLE_PX)


def burn_lonlat(
    geoms: list, bbox: tuple, epsg: int, x0: int, y0: int
) -> np.ndarray | None:
    """Pixel-centre raster (bool) of lon/lat polygons on a 128 px sample grid."""
    import shapely
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    tr = _to_utm(epsg)
    shapes = []
    for geom in geoms:
        clipped = shapely.clip_by_rect(geom, *bbox)
        if clipped.is_empty:
            continue
        for part in shapely.get_parts(clipped):
            if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty:
                shapes.append(
                    (
                        shapely.transform(
                            part,
                            lambda xy: np.column_stack(
                                tr.transform(xy[:, 0], xy[:, 1])
                            ),
                        ),
                        1,
                    )
                )
    if not shapes:
        return None
    out = rasterize(
        shapes,
        out_shape=(SAMPLE_PX, SAMPLE_PX),
        transform=from_origin(x0 * PIXEL_M, -y0 * PIXEL_M, PIXEL_M, PIXEL_M),
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    return out.astype(bool) if out.any() else None


def combine_labels(
    year: int,
    danylo: np.ndarray | None,
    conc: np.ndarray | None,
    osm: np.ndarray | None,
    oset: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, int]]:
    """The 4-channel label (128, 128, 4) of one sample from its sources.

    Precedence: explicit open-set classes > Danylo > OSM; conflicts -> 255 (see the
    side layer's meta.json ``label_rules``).
    """
    shape = (SAMPLE_PX, SAMPLE_PX)
    palm_any = np.full(shape, IGNORE, np.uint8)
    palm = np.full(shape, IGNORE, np.uint8)
    fine = np.full(shape, IGNORE, np.uint8)
    crop = np.full(shape, IGNORE, np.uint8)
    n: dict[str, int] = collections.Counter()
    osm_other_tree = np.zeros(shape, bool)
    osm_palm = np.zeros(shape, bool)
    if osm is not None:
        cls = osm < len(FINE_CLASSES)
        fine[cls] = osm[cls]
        osm_palm = osm == FINE_INDEX["oil_palm"]
        palm_any[osm_palm] = 1
        palm_any[np.isin(osm, OSM_NOT_PALM)] = 0
        osm_other_tree = np.isin(osm, np.arange(1, 10))
        n["osm_conflict_px"] += int((osm == OSM_CONFLICT).sum())
    if danylo is not None:
        dpx = danylo > 0
        det = DANYLO_YEAR0 + danylo.astype(np.int64)
        ok = dpx & (year >= det) & ~osm_other_tree
        palm_any[ok] = 1
        fine[ok] = FINE_INDEX["oil_palm"]
        clash = dpx & osm_other_tree
        young = dpx & (year < det) & ~osm_other_tree
        for m in (clash, young):
            palm_any[m] = IGNORE
            fine[m] = IGNORE
        n["danylo_vs_osm_tree_crop_px"] += int(clash.sum())
        n["danylo_too_young_px"] += int(young.sum())
        if year <= DANYLO_NEG_MAX_YEAR:
            neg = ~dpx
            osm_disagree = neg & osm_palm
            palm_any[neg & ~osm_palm] = 0
            palm_any[osm_disagree] = IGNORE
            fine[osm_disagree] = IGNORE
            n["osm_palm_vs_danylo_none_px"] += int(osm_disagree.sum())
    palm[palm_any == 0] = 0
    if conc is not None:
        ind = (palm_any == 1) & conc
        palm[ind] = 1
        n["concession_industrial_px"] += int(ind.sum())
    if oset is not None:
        for gid in np.unique(oset[oset != OPEN_SET_NODATA]).tolist():
            m = oset == gid
            if gid not in OPEN_SET_CLASSES:
                n["open_set_unmapped_px"] += int(m.sum())
                continue
            fcls, pcode, _ = OPEN_SET_CLASSES[gid]
            if fcls is None and pcode is None:
                continue  # unknown cover: other sources stand
            fine[m] = FINE_INDEX[fcls] if fcls is not None else IGNORE
            if pcode is None:
                palm_any[m] = IGNORE
                palm[m] = IGNORE
            elif pcode == 0:
                palm_any[m] = 0
                palm[m] = 0
            else:
                palm_any[m] = 1
                palm[m] = pcode
            n["open_set_px"] += int(m.sum())
    return np.stack([palm, palm_any, fine, crop], -1), dict(n)


def window_scores(lab: np.ndarray) -> np.ndarray:
    """Per-pixel window-choice score: type-labelled palm > palm > tree crops > other."""
    palm, palm_any, fine = lab[..., CH_PALM], lab[..., CH_PALM_ANY], lab[..., CH_FINE]
    s = (
        4.0 * np.isin(palm, (1, 2))
        + 2.0 * (palm_any == 1)
        + 1.0 * (palm_any == 0)
        + 1.5 * np.isin(fine, np.arange(1, 10))
        + 0.25 * ((fine != IGNORE) & (fine >= 10))
    )
    return s


def best_windows(
    score: np.ndarray, labelled: np.ndarray, k: int
) -> list[tuple[int, int]]:
    """Up to ``k`` non-overlapping 32 px windows by score.

    Each holds >= MIN_LABELLED labelled pixels; ties go to the sample's middle.
    """
    w = WINDOW_PX
    n = SAMPLE_PX - w + 1

    def sums(a: np.ndarray) -> np.ndarray:
        ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
        ii[1:, 1:] = a.cumsum(0).cumsum(1)
        return ii[w:, w:] - ii[:-w, w:] - ii[w:, :-w] + ii[:-w, :-w]

    sc = sums(score.astype(np.float64))
    lb = sums(labelled.astype(np.float64))
    mid = (n - 1) / 2
    hh, ww = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    key = sc * 1e4 - ((hh - mid) ** 2 + (ww - mid) ** 2) * 1e-3
    key[lb < MIN_LABELLED] = -np.inf
    out = []
    for _ in range(k):
        j = int(np.argmax(key))
        if not np.isfinite(key.flat[j]):
            break
        h, x = divmod(j, n)
        out.append((h, x))
        key[max(0, h - w + 1) : h + w, max(0, x - w + 1) : x + w] = -np.inf
    return out


def _lab_sample(ci: int) -> dict[str, Any]:
    import h5py

    c = _L["cand"]
    pool = POOL_NAMES[int(c["pool"][ci])]
    path = os.path.join(POOLS[pool]["path"], f"sample_{int(c['index'][ci])}.h5")
    out: dict[str, Any] = {"cand": ci}
    oset = None
    for attempt in range(3):
        try:
            with h5py.File(path, "r") as f:
                ts = f["timestamps"][()]
                if pool == "open_set" and "open_set" in f:
                    oset = f["open_set"][:, :, 0, 0]
            break
        except Exception as e:  # noqa: BLE001 - recorded per sample
            out["error"] = f"{type(e).__name__}: {e}"
            time.sleep(1 + attempt)
    else:
        return out
    out.pop("error", None)
    years = ts[:, 2].astype(np.int64)
    if not len(years):
        out["error"] = "no timestamps"
        return out
    year = int(np.bincount(years - years.min()).argmax() + years.min())
    epsg, x0, y0 = int(c["epsg"][ci]), int(c["x0"][ci]), int(c["y0"][ci])
    covered = (
        str(c["iso3"][ci]) in DANYLO_COUNTRIES and float(c["lon"][ci]) < DANYLO_MAX_LON
    )
    danylo = danylo_sample(epsg, x0, y0) if covered else None
    bbox = (
        float(c["corners_lon"][ci].min()) - 2e-3,
        float(c["corners_lat"][ci].min()) - 2e-3,
        float(c["corners_lon"][ci].max()) + 2e-3,
        float(c["corners_lat"][ci].max()) + 2e-3,
    )
    conc = None
    if _L["gfw_tree"] is not None:
        import shapely

        hits = _L["gfw_tree"].query(shapely.box(*bbox))
        if len(hits):
            conc = burn_lonlat([_L["gfw_geoms"][j] for j in hits], bbox, epsg, x0, y0)
    j = _L["osm_pos"].get(ci)
    osm = np.asarray(_L["osm"][j]) if j is not None else None
    lab, n = combine_labels(year, danylo, conc, osm, oset)
    labelled = (lab[..., CH_PALM_ANY] != IGNORE) | (lab[..., CH_FINE] != IGNORE)
    k = 2 if (lab[..., CH_PALM_ANY] == 1).sum() >= MIN_LABELLED else 1
    wins = best_windows(window_scores(lab), labelled, k)
    out.update(
        year=year,
        danylo=covered,
        has_conc=conc is not None,
        has_osm=osm is not None,
        has_oset=oset is not None,
        counts=n,
        windows=[
            (h, x, lab[h : h + WINDOW_PX, x : x + WINDOW_PX].copy()) for h, x in wins
        ],
    )
    return out


def step_labels(args: argparse.Namespace) -> None:
    """Pass 1: labels on each candidate's grid, then its best 32 px window(s)."""
    path = os.path.join(args.work, "pass1.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    started = time.time()
    c = dict(np.load(os.path.join(args.work, "candidates.npz")))
    keep = c["keep"]
    danylo = keep & np.isin(c["iso3"], DANYLO_COUNTRIES) & (c["lon"] < DANYLO_MAX_LON)
    osm_index = np.load(os.path.join(args.work, f"{args.osm_prefix}_index.npy"))
    osm = np.load(
        os.path.join(args.work, f"{args.osm_prefix}_class.npy"), mmap_mode="r"
    )
    tree_px = np.zeros(len(osm_index), np.int64)
    for a in range(0, len(osm_index), 4096):
        blk = np.asarray(osm[a : a + 4096])
        tree_px[a : a + 4096] = (
            ((blk < 10) | (blk == OSM_CONFLICT)).reshape(len(blk), -1).sum(1)
        )
    osm_tree = np.zeros(len(keep), bool)
    osm_tree[osm_index[tree_px >= MIN_OSM_TREE_PX]] = True
    open_set = keep & (c["pool"] == POOLS["open_set"]["id"])
    todo = np.flatnonzero(danylo | (keep & osm_tree) | open_set)
    reasons = {
        "danylo_country": int(danylo.sum()),
        "osm_tree_crop_ge_32px": int((keep & osm_tree).sum()),
        "open_set": int(open_set.sum()),
        "union": len(todo),
    }
    if args.limit:
        rng = np.random.default_rng(args.seed)
        todo = np.sort(rng.choice(todo, size=min(args.limit, len(todo)), replace=False))
    print(
        f"labels over {len(todo)} samples ({reasons}) with {args.procs} processes",
        flush=True,
    )
    rows: dict[str, list] = collections.defaultdict(list)
    labels: list[np.ndarray] = []
    sample_info: dict[str, list] = collections.defaultdict(list)
    errors = []
    totals: collections.Counter[str] = collections.Counter()
    with get_context("fork").Pool(
        args.procs, initializer=_lab_init, initargs=(args.work, args.osm_prefix)
    ) as pool:
        for done, out in enumerate(
            pool.imap_unordered(_lab_sample, todo.tolist(), chunksize=8)
        ):
            if "error" in out:
                errors.append(out)
                continue
            totals.update(out["counts"])
            sample_info["cand"].append(out["cand"])
            sample_info["year"].append(out["year"])
            sample_info["windows"].append(len(out["windows"]))
            for k, (h, x, lab) in enumerate(out["windows"]):
                rows["cand"].append(out["cand"])
                rows["k"].append(k)
                rows["h"].append(h)
                rows["w"].append(x)
                rows["year"].append(out["year"])
                rows["danylo"].append(out["danylo"])
                rows["has_conc"].append(out["has_conc"])
                rows["has_osm"].append(out["has_osm"])
                rows["has_oset"].append(out["has_oset"])
                labels.append(lab)
            if done % 5000 == 0:
                el = time.time() - started
                print(
                    f"{done}/{len(todo)} {done / max(el, 1e-9):.1f}/s {el:.0f}s",
                    flush=True,
                )
    lab = (
        np.stack(labels) if labels else np.zeros((0, WINDOW_PX, WINDOW_PX, 4), np.uint8)
    )
    np.save(os.path.join(args.work, "pass1_labels32.npy"), lab)
    res = {k: np.array(v) for k, v in rows.items()}
    stats = window_stats(lab)
    np.savez(path, **res, **stats)
    np.savez(
        os.path.join(args.work, "pass1_samples.npz"),
        **{k: np.array(v) for k, v in sample_info.items()},
    )
    summary = {
        "candidates": reasons,
        "samples_labelled": len(sample_info["cand"]),
        "errors": len(errors),
        "windows": len(lab),
        "windows_ge_10pct_palm": int((stats["n_palm_any1"] >= MIN_LABELLED).sum()),
        "windows_with_type": int((stats["n_type"] > 0).sum()),
        "label_counts": dict(totals),
        "years": dict(collections.Counter(sample_info["year"]).most_common()),
        "seconds": time.time() - started,
        "procs": args.procs,
        "limit": args.limit,
    }
    with open(os.path.join(args.work, "pass1_errors.jsonl"), "w") as f:
        for e in errors:
            f.write(json.dumps(e) + "\n")
    save_json(os.path.join(args.work, "pass1.json"), summary)
    print(json.dumps(summary, indent=1))


def window_stats(lab: np.ndarray) -> dict[str, np.ndarray]:
    """Per window: labelled-pixel counts by channel and class."""
    n = len(lab)
    flat = lab.reshape(n, -1, NUM_CHANNELS)
    fine_hist = np.zeros((n, len(FINE_CLASSES)), np.int32)
    for k in range(len(FINE_CLASSES)):
        fine_hist[:, k] = (flat[:, :, CH_FINE] == k).sum(1)
    return dict(
        n_palm_any1=(flat[:, :, CH_PALM_ANY] == 1).sum(1).astype(np.int32),
        n_palm_any0=(flat[:, :, CH_PALM_ANY] == 0).sum(1).astype(np.int32),
        n_industrial=(flat[:, :, CH_PALM] == 1).sum(1).astype(np.int32),
        n_smallholder=(flat[:, :, CH_PALM] == 2).sum(1).astype(np.int32),
        n_type=np.isin(flat[:, :, CH_PALM], (1, 2)).sum(1).astype(np.int32),
        n_labelled=(
            (flat[:, :, CH_PALM_ANY] != IGNORE) | (flat[:, :, CH_FINE] != IGNORE)
        )
        .sum(1)
        .astype(np.int32),
        fine_hist=fine_hist,
    )


# --------------------------------------------------------------------------- select


def parse_caps(items: list[str] | None) -> dict[str, int]:
    """``ISO=count`` pairs."""
    caps = {}
    for item in items or []:
        name, value = item.split("=")
        caps[name.strip().upper()] = int(value)
    return caps


def step_select(args: argparse.Namespace) -> None:
    """Choose rows and write the multi-source plan.

    Palm / tree-crop windows first, then negatives up to ``--neg-ratio`` of them; rows in
    a seeded random order.
    """
    out_path = os.path.join(args.work, args.plan_name)
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists")
    c = dict(np.load(os.path.join(args.work, "candidates.npz")))
    p1 = dict(np.load(os.path.join(args.work, "pass1.npz")))
    ci = p1["cand"]
    iso = c["iso3"][ci]
    n = len(ci)
    eligible = p1["n_labelled"] >= MIN_LABELLED
    tree = p1["fine_hist"][:, 1:10].sum(1)
    palm_row = (p1["n_palm_any1"] >= MIN_LABELLED) | (p1["n_type"] > 0)
    tree_row = ~palm_row & (tree >= MIN_LABELLED)
    neg_row = eligible & ~palm_row & ~tree_row
    stratum = np.where(palm_row, 0, np.where(tree_row, 1, 2))
    weight = (
        1.0
        + 4.0 * p1["n_type"] / WINDOW_PX**2
        + 2.0 * p1["n_palm_any1"] / WINDOW_PX**2
        + 2.0 * tree / WINDOW_PX**2
    )
    caps = parse_caps(args.cap)
    rng = np.random.default_rng(args.seed)
    keys = np.log(rng.random(n)) / weight  # Efraimidis-Spirakis
    chosen = np.zeros(n, bool)
    # Positives (palm and tree-crop rows) first, per-country caps; then negatives up to
    # args.neg_ratio x the positives chosen, same caps.
    per_country: collections.Counter[str] = collections.Counter()
    neg_quota = 0
    for group in (eligible & (palm_row | tree_row), neg_row):
        if group is neg_row:
            neg_quota = int(args.neg_ratio * chosen.sum())
        taken = 0
        for i in np.flatnonzero(group)[np.argsort(-keys[group])]:
            if chosen.sum() >= args.target or (group is neg_row and taken >= neg_quota):
                break
            cap = caps.get(str(iso[i]), caps.get("DEFAULT", 10**9))
            if per_country[str(iso[i])] >= cap:
                continue
            chosen[i] = True
            taken += 1
            per_country[str(iso[i])] += 1
    rows = np.flatnonzero(chosen)
    if len(rows) > args.target:
        rows = rows[np.argsort(-keys[rows])[: args.target]]
    rows = rows[rng.permutation(len(rows))]
    pool_id = c["pool"][ci[rows]].astype(np.int8)
    np.savez(
        out_path,
        source_dirs=np.array([POOLS[name]["path"] for name in POOL_NAMES]),
        source_names=np.array(POOL_NAMES),
        source_set=pool_id,
        source_index=c["index"][ci[rows]].astype(np.int64),
        crop_hw=np.stack([p1["h"][rows], p1["w"][rows]], 1).astype(np.int16),
        crop_px=WINDOW_PX,
        tile_px=SAMPLE_PX,
        seed=args.seed,
        num_source=-1,
        pass1_row=rows.astype(np.int64),
        cand=ci[rows].astype(np.int64),
        year=p1["year"][rows],
        iso3=iso[rows],
        stratum=stratum[rows].astype(np.int8),
    )
    summary = {
        "plan": out_path,
        "rows": len(rows),
        "eligible_windows": int(eligible.sum()),
        "palm_windows": int((eligible & palm_row).sum()),
        "tree_crop_windows": int((eligible & tree_row).sum()),
        "negative_windows": int(neg_row.sum()),
        "chosen_by_stratum": {
            name: int((stratum[rows] == k).sum())
            for k, name in enumerate(("palm", "tree_crop", "negative"))
        },
        "chosen_by_pool": {
            name: int((pool_id == POOLS[name]["id"]).sum()) for name in POOL_NAMES
        },
        "chosen_by_country": dict(
            collections.Counter(iso[rows].tolist()).most_common()
        ),
        "caps": caps,
        "target": args.target,
        "neg_ratio": args.neg_ratio,
        "negative_quota": neg_quota,
        "seed": args.seed,
    }
    save_json(out_path.replace(".npz", ".json"), summary)
    print(json.dumps(summary, indent=1))


# --------------------------------------------------------------------------- layers


def legend() -> dict[str, Any]:
    """The side layer's self-describing legend."""
    return {
        "ignore": IGNORE,
        "channels": [
            {
                "channel": CH_PALM,
                "name": "palm",
                "classes": list(PALM_CLASSES),
                "description": "Descals eval label space: 0 other (known not oil palm), "
                "1 industrial oil palm, 2 smallholder oil palm; oil palm of unknown type "
                "is 255 here (see palm_any)",
                "coarse": None,
            },
            {
                "channel": CH_PALM_ANY,
                "name": "palm_any",
                "classes": list(PALM_ANY_CLASSES),
                "description": "oil palm presence, any type",
                "coarse": None,
            },
            {
                "channel": CH_FINE,
                "name": "fine",
                "classes": list(FINE_CLASSES),
                "description": "tropical tree-crop / land-use type",
                "coarse": {
                    "classes": list(COARSE_CLASSES),
                    "map": [COARSE_CLASSES.index(FINE_COARSE[c]) for c in FINE_CLASSES],
                },
            },
            {
                "channel": CH_CROP,
                "name": "crop",
                "classes": list(CROP_CLASSES),
                "description": "cropland mask: reserved for A3b (all 255 in this build)",
                "coarse": None,
            },
        ],
    }


LABEL_RULES = [
    "precedence per pixel: explicit open-set classes (ForestNet, Cam-ForestNet, SE Asia "
    "rubber) > Danylo > OSM; open-set 'other' / 'background' / 'wildfire' / 'non-rubber' "
    "leave the other sources' labels",
    "Danylo (IDN/MYS/THA samples, west of 130E): value v > 0 = oil palm first detected in "
    "1980 + v; palm where the imagery year (majority year of the 12 timestamps) >= the "
    "detection year, 255 where earlier (too young to see); not palm only on imagery "
    f"<= {DANYLO_NEG_MAX_YEAR} (the 2017 map misses younger plantations)",
    "Danylo palm on an OSM polygon of another tree crop, or OSM oil palm where Danylo "
    "maps none (imagery <= 2019): 255 in palm_any and fine",
    "OSM: oil palm -> palm_any 1; explicit other tree crops, rice, built, water -> "
    "palm_any 0; generic cropland, grass, forest, bare and wetland polygons say nothing "
    "about palm (255); a palm polygon overlapping another tree-crop polygon -> 255",
    "palm (Descals space): 0 where palm_any is 0; 1 industrial where palm_any is 1 inside "
    "a GFW oil-palm concession (public v2025 file: CMR, COD, COG, KHM, LBR, MYS, PER; no "
    "Indonesia) or ForestNet / Cam-ForestNet oil_palm_plantation; 2 smallholder only "
    "from ForestNet / Cam-ForestNet small_scale_oil_palm_plantation; palm outside "
    "concessions is of unknown type (255)",
    "crop: 255 everywhere (A3b)",
]


def step_layers(args: argparse.Namespace) -> None:
    """``fr_tp32_tropics``, ``fr_tp32_evaldist`` and the auditor's rows_geo.npz."""
    set_dir, side_dir = args.set.split(":")
    started = time.time()
    for d in (side_dir, args.evaldist):
        if d and os.path.exists(d) and os.listdir(d):
            raise SystemExit(f"{d} exists and is not empty")
    meta = json.load(open(os.path.join(set_dir, "meta.json")))
    n, crop = int(meta["num_rows"]), int(meta["crop_px"])
    if crop != WINDOW_PX:
        raise ValueError(f"{set_dir}: crop {crop}")
    plan = dict(np.load(os.path.join(args.work, args.plan_name)))
    c = dict(np.load(os.path.join(args.work, "candidates.npz")))
    p1 = dict(np.load(os.path.join(args.work, "pass1.npz")))
    lab_all = np.load(os.path.join(args.work, "pass1_labels32.npy"), mmap_mode="r")
    si = np.load(os.path.join(set_dir, "index", "source_index.npy"))
    hw = np.load(os.path.join(set_dir, "index", "crop_hw.npy")).astype(np.int64)
    set_plan = dict(np.load(os.path.join(set_dir, "plan.npz")))
    if not (
        np.array_equal(si, plan["source_index"])
        and np.array_equal(hw, plan["crop_hw"].astype(np.int64))
        and np.array_equal(set_plan["source_set"], plan["source_set"])
    ):
        raise ValueError(f"{set_dir}: rows are not the plan's")
    prow = plan["pass1_row"]
    ci = plan["cand"]
    if not np.array_equal(p1["cand"][prow], ci):
        raise ValueError("plan rows do not point at their pass-1 windows")
    lab = np.ascontiguousarray(lab_all[prow])  # (n, 32, 32, 4)
    # Open-set rows: the stored raw open_set crop must equal the band pass 1 read.
    raw_check: dict[str, Any] = {}
    raw_path = os.path.join(set_dir, "raw_side", "open_set.npy")
    if os.path.exists(raw_path):
        raw = np.load(raw_path, mmap_mode="r")
        present = np.load(os.path.join(set_dir, "raw_side", "open_set_present.npy"))
        is_os = plan["source_set"] == POOLS["open_set"]["id"]
        if not np.array_equal(present, is_os):
            raise ValueError("raw open_set present on rows that are not open-set rows")
        mism = 0
        for i in np.flatnonzero(is_os):
            o = np.asarray(raw[i, :, :, 0, 0]).astype(np.int64)
            for gid in np.unique(o[o != OPEN_SET_NODATA]).tolist():
                fcls, pcode, _ = OPEN_SET_CLASSES.get(gid, (None, None, ""))
                if fcls is None and pcode is None:
                    continue
                m = o == gid
                want = FINE_INDEX[fcls] if fcls is not None else IGNORE
                mism += int((lab[i][..., CH_FINE][m] != want).sum())
        raw_check = {"open_set_rows": int(is_os.sum()), "fine_mismatch_px": mism}
        if mism:
            raise ValueError(
                f"open-set labels differ from the stored raw band: {mism} px"
            )
    row_ok = np.load(os.path.join(set_dir, "index", "valid.npy"))
    labelled = (
        ((lab[..., CH_PALM_ANY] != IGNORE) | (lab[..., CH_FINE] != IGNORE))
        .reshape(n, -1)
        .sum(1)
    )
    near = c["near_tropical_5km"][ci] | c["near_other_2km"][ci]
    if near.any():
        raise ValueError(f"{int(near.sum())} rows inside a keep-out")
    valid = row_ok & (labelled > 0)
    os.makedirs(os.path.join(side_dir, "stats"), exist_ok=True)
    out = np.lib.format.open_memmap(
        os.path.join(side_dir, f"{LAYER}.npy"),
        mode="w+",
        dtype=np.uint8,
        shape=(n, crop, crop, 1, NUM_CHANNELS),
    )
    out[:, :, :, 0, :] = lab
    out.flush()
    del out
    np.save(os.path.join(side_dir, "valid.npy"), valid)
    build_id = uuid.uuid4().hex
    v = valid[:, None, None]
    px = {}
    rows_any = {}
    for ch, name, classes in (
        (CH_PALM, "palm", PALM_CLASSES),
        (CH_PALM_ANY, "palm_any", PALM_ANY_CLASSES),
        (CH_FINE, "fine", FINE_CLASSES),
        (CH_CROP, "crop", CROP_CLASSES),
    ):
        a = np.where(v, lab[..., ch], IGNORE)
        px[name] = np.array([(a == k).sum() for k in range(len(classes))], np.int64)
        rows_any[name] = np.array(
            [((a == k).reshape(n, -1).sum(1) > 0).sum() for k in range(len(classes))],
            np.int64,
        )
    fine_frac = np.stack(
        [
            (lab[..., CH_FINE] == k).reshape(n, -1).mean(1)
            for k in range(len(FINE_CLASSES))
        ],
        1,
    ).astype(np.float32)
    np.savez(
        os.path.join(side_dir, "stats", "tropics_px.npz"),
        **{f"{k}_px": vv for k, vv in px.items()},
        **{f"{k}_rows": vv for k, vv in rows_any.items()},
        palm_classes=np.array(PALM_CLASSES),
        palm_any_classes=np.array(PALM_ANY_CLASSES),
        fine_classes=np.array(FINE_CLASSES),
        coarse_classes=np.array(COARSE_CLASSES),
        crop_classes=np.array(CROP_CLASSES),
        row_fine_frac=fine_frac,
        row_labelled_px=labelled.astype(np.int32),
        build_id=build_id,
        num_rows=n,
    )
    # Window geometry and eval distances.
    s_epsg = c["epsg"][ci]
    s_x0, s_y0 = c["x0"][ci], c["y0"][ci]
    w_x0, w_y0 = s_x0 + hw[:, 1], s_y0 + hw[:, 0]
    wlon, wlat, wclon, wclat = boxes_lonlat(
        s_epsg, w_x0, w_y0, w_x0 + crop, w_y0 + crop
    )
    evals = load_eval_windows()
    names = sorted(evals)
    if list(c["eval_names"]) != names:
        raise ValueError("eval columns changed since candidates")
    sample_dist = c["eval_dist_km"][ci]
    win_dist = np.zeros((n, len(names)), np.float32)
    fp = dict(epsg=s_epsg, x0=w_x0, y0=w_y0, lat=wlat, lon=wlon)
    for k, e in enumerate(names):
        win_dist[:, k] = nearest_box_km(fp, evals[e], size_px=crop)
    if (win_dist < sample_dist - 1e-3).any():
        raise ValueError("a window is closer to an eval than its sample footprint")
    pool_names = np.array(POOL_NAMES)[plan["source_set"]]
    iso = plan["iso3"].astype(str)
    by = {}
    for key, arr in (("country", iso), ("pool", pool_names), ("slug", c["slug"][ci])):
        by[key] = {}
        for val in sorted(set(arr.tolist())):
            m = arr == val
            by[key][val or "(grid pool)"] = {
                "rows": int(m.sum()),
                "valid_rows": int((valid & m).sum()),
                "palm_px": int((lab[m][..., CH_PALM_ANY] == 1).sum()),
                "not_palm_px": int((lab[m][..., CH_PALM_ANY] == 0).sum()),
                "industrial_px": int((lab[m][..., CH_PALM] == 1).sum()),
                "smallholder_px": int((lab[m][..., CH_PALM] == 2).sum()),
                "fine_px": int((lab[m][..., CH_FINE] != IGNORE).sum()),
            }
    srcs = {
        "danylo": p1["danylo"][prow],
        "gfw_concession": p1["has_conc"][prow],
        "osm": p1["has_osm"][prow],
        "open_set": p1["has_oset"][prow],
    }
    side_meta = {
        "format_version": FORMAT_VERSION,
        "layer": LAYER,
        "build_id": build_id,
        "parent_build_id": meta["build_id"],
        "parent_dir": os.path.abspath(set_dir),
        "num_rows": n,
        "crop_px": crop,
        "array": {
            "file": f"{LAYER}.npy",
            "shape": [n, crop, crop, 1, NUM_CHANNELS],
            "dtype": "uint8",
        },
        "legend": legend(),
        "label_rules": LABEL_RULES,
        "open_set_class_map": {
            str(g): {"source_class": name, "fine": f, "palm_code": pc}
            for g, (f, pc, name) in sorted(OPEN_SET_CLASSES.items())
        },
        "sources": {
            "danylo2021": "Danylo et al. 2021, Sci Data 8:96; IIASA DARE "
            "doi:10.22022/ESM/05-2020.85; CC BY 4.0 (record checked 2026-12-26)",
            "gfw_oil_palm_concessions_v2025_public": "WRI / GFW, "
            "https://lcl.wridata.org/concessions/gfw_global_oil_palm_concessions_v2025_"
            "public.zip; CC BY 4.0; Indonesia excluded by GFW (view-only)",
            "openstreetmap": "OSM contributors, ODbL; Geofabrik 2025-05-09 extracts, the "
            "2x2-degree PBF tiles of the #705 OSM raster",
            "forestnet": "Irvin et al. 2020 (labels from Austin et al. 2019); CC BY 4.0; "
            "open-set bank slug forestnet",
            "cam_forestnet": "Debus et al. 2024 Sci Data; CC BY 4.0; open-set bank slug "
            "cam_forestnet_congo_basin_drivers",
            "rubber_se_asia": "Wang et al. 2023 Nature rubber map 2021; licence per the "
            "open-set registry (Zenodo, not re-checked: Zenodo returns 403 here); "
            "open-set slug rubber_rubber_related_deforestation_se_asia",
        },
        "refused": {
            "open_set_slug_patterns": list(BANNED_SLUG_PATTERNS),
            "checked_on": "slug and every other_slugs entry",
            "never_read": [
                "the candidates H5 pool (provenance unconfirmed)",
                "Descals 2021 / v1.2 / 2024 maps and the Descals coconut map",
                "IUCN 2018 palm, FDP palm, SBTN, JRC GFC2020, SDPT",
                "Nusantara Atlas (no licence), Fields of the World, LandCover.ai, CAVM",
                "every concept:* and olmoearth_* open-set slug",
                "GFW Indonesian concessions (view-only)",
            ],
        },
        "masks": {
            "rules": [
                f"sample footprint (128 px) within {TROPICAL_KM} km (box to box, ground "
                "distance) of any Descals, Africa crop mask or Ethiopia window, all "
                "splits: dropped",
                f"sample footprint within {OTHER_KM} km of any window of every other "
                "eval in eval_windows_v2.json (glance, lcmap_lu, us_trees, pastis, "
                "canada_crops_coarse, canada_crops_fine), all splits: dropped",
                "m-eurosat: no geolocation, keep-out not applied",
                "#705 samples in fr_c32: not used (no duplicate imagery with the main "
                "32 px set; fr_c64 / fr_c32x2 may hold the same samples' imagery)",
            ],
            "candidates": json.load(open(os.path.join(args.work, "candidates.json"))),
            "rows_checked_after_build": {
                "window_min_km": {
                    e: float(win_dist[:, k].min()) for k, e in enumerate(names)
                },
                "sample_min_km": {
                    e: float(sample_dist[:, k].min()) for k, e in enumerate(names)
                },
            },
        },
        "pass1": json.load(open(os.path.join(args.work, "pass1.json"))),
        "select": json.load(
            open(os.path.join(args.work, args.plan_name.replace(".npz", ".json")))
        ),
        "raw_open_set_check": raw_check,
        "summary": {
            "valid_rows": int(valid.sum()),
            "px": {
                k: dict(zip(cls, vv.tolist()))
                for k, vv, cls in (
                    ("palm", px["palm"], PALM_CLASSES),
                    ("palm_any", px["palm_any"], PALM_ANY_CLASSES),
                    ("fine", px["fine"], FINE_CLASSES),
                )
            },
            "rows_any": {
                k: dict(zip(cls, vv.tolist()))
                for k, vv, cls in (
                    ("palm", rows_any["palm"], PALM_CLASSES),
                    ("palm_any", rows_any["palm_any"], PALM_ANY_CLASSES),
                    ("fine", rows_any["fine"], FINE_CLASSES),
                )
            },
            "rows_with_source": {k: int(vv.sum()) for k, vv in srcs.items()},
            "by": by,
            "years": dict(collections.Counter(plan["year"].tolist()).most_common()),
        },
        "notes": [
            "Indonesia has no licensed concession layer: its industrial / smallholder "
            "pixels come only from ForestNet; elsewhere type labels are concessions "
            "(industrial) and Cam-ForestNet",
            "Danylo was validated with Geo-Wiki / Picture Pile interpretations: the 2 km "
            "GLANCE keep-out applies to every row",
            "rows of osm_recent may share locations with #705 tiles (other years)",
        ],
        "build": {
            "argv": sys.argv,
            "git_commit": git_commit(),
            "host": socket.gethostname(),
            "seconds": time.time() - started,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
    save_json(os.path.join(side_dir, "meta.json"), side_meta)
    if args.evaldist:
        os.makedirs(args.evaldist, exist_ok=True)
        np.save(
            os.path.join(args.evaldist, "eval_dist_km.npy"),
            sample_dist.astype(np.float32),
        )
        np.save(os.path.join(args.evaldist, "valid.npy"), np.ones(n, bool))
        np.savez(
            os.path.join(args.evaldist, "footprint.npz"),
            epsg=s_epsg,
            x0=s_x0,
            y0=s_y0,
            lon=c["lon"][ci],
            lat=c["lat"][ci],
            source_set=plan["source_set"],
        )
        save_json(
            os.path.join(args.evaldist, "meta.json"),
            {
                "format_version": 1,
                "layer": "eval_dist_km",
                "build_id": uuid.uuid4().hex,
                "parent_dir": os.path.abspath(set_dir),
                "parent_build_id": meta["build_id"],
                "num_rows": n,
                "crop_px": crop,
                "columns": names,
                "array": {
                    "file": "eval_dist_km.npy",
                    "shape": [n, len(names)],
                    "dtype": "float32",
                    "layout": "(row, eval): km from the row's 128 px sample footprint to "
                    "the nearest window of the eval (all splits), box to box, 0 on overlap",
                },
                "exact_below_km": 25.0,
                "definition": "as build_eval_distance.py (EVD-v2): WGS84 geodesic between "
                "the closest points of the sample footprint and the window's box in the "
                "footprint's zone; beyond exact_below_km a lower bound",
                "footprint": {
                    "rule": "grid pools: x0 = col*256 + (sub%2)*128, y0 = row*256 + "
                    "(sub//2)*128; open-set: x0 = col - 64, y0 = row - 64 (10_open_set.csv "
                    "centre pixel)",
                    "geometry_file": os.path.join(args.work, "candidates.npz"),
                },
                "eval_windows": {"file": EVAL_WINDOWS},
                "m-eurosat": "no geolocation",
                "rows_within_km": {
                    e: {
                        str(km): int((sample_dist[:, k] < km).sum())
                        for km in (1, 2, 5, 10, 25)
                    }
                    for k, e in enumerate(names)
                },
            },
        )
    os.makedirs(os.path.dirname(args.rows_geo), exist_ok=True)
    np.savez(
        args.rows_geo,
        row=np.arange(n),
        pool=pool_names,
        source_dir=np.array([POOLS[p]["path"] for p in POOL_NAMES])[plan["source_set"]],
        source_index=si,
        slug=c["slug"][ci],
        example_id=c["example_id"][ci],
        imagery_year=plan["year"],
        iso3=iso,
        sample_epsg=s_epsg,
        sample_x0=s_x0,
        sample_y0=s_y0,
        window_x0=w_x0,
        window_y0=w_y0,
        window_px=np.int64(crop),
        window_lon=wlon,
        window_lat=wlat,
        window_corners_lon=wclon,
        window_corners_lat=wclat,
        sample_eval_dist_km=sample_dist,
        window_eval_dist_km=win_dist,
        eval_names=np.array(names),
        has_danylo=srcs["danylo"],
        has_gfw_concession=srcs["gfw_concession"],
        has_osm=srcs["osm"],
        has_open_set=srcs["open_set"],
        valid=valid,
        side_build_id=np.array(build_id),
        parent_build_id=np.array(meta["build_id"]),
    )
    print(
        f"{n} rows, {int(valid.sum())} valid, palm px {int(px['palm_any'][1])}, "
        f"{time.time() - started:.0f}s",
        flush=True,
    )


def step_check(args: argparse.Namespace) -> None:
    """Loader checks of a built set: compatible with fr_c32, side layers accepted."""
    import torch

    torch.set_num_threads(4)
    from olmoearth_pretrain.data.lean_loader import CompactSource, _check_compatible

    set_dir, side_dir = args.set.split(":")
    mods = [
        "sentinel2_l2a",
        "sentinel1",
        "landsat",
        "worldcover",
        "srtm",
        "openstreetmap_raster",
        "wri_canopy_height_map",
        "cdl",
        "worldcereal",
    ]
    main = CompactSource(f"{FAST}/datasets/fr_c32", mods)
    layers = {LAYER: side_dir}
    extra = CompactSource(set_dir, mods, side_layers=layers)
    _check_compatible(main, extra, LAYER)
    out = {"compatible_with": main.compact_dir, "side_layer": side_dir}
    if args.evaldist:
        CompactSource(set_dir, mods, row_layers={"eval_dist_km": args.evaldist})
        out["evaldist_accepted"] = args.evaldist
    lab = np.load(os.path.join(side_dir, f"{LAYER}.npy"), mmap_mode="r")
    valid = np.load(os.path.join(side_dir, "valid.npy"))
    out["rows"] = int(len(valid))
    out["valid_rows"] = int(valid.sum())
    out["max_label"] = {
        name: int(np.asarray(lab[..., ch]).max())
        for ch, name in enumerate(("palm", "palm_any", "fine", "crop"))
    }
    save_json(os.path.join(args.work, "check.json"), out)
    print(json.dumps(out, indent=1))


# --------------------------------------------------------------------------- main


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=list(STEPS))
    p.add_argument("--work", default=f"{FAST}/datasets/tropics_work")
    p.add_argument("--procs", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="labels: random subset (pilot)")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--target", type=int, default=60000)
    p.add_argument("--cap", action="append", help="select: ISO=max rows")
    p.add_argument("--plan-name", default="plan32.npz")
    p.add_argument("--set", default=None, help="layers: <set dir>:<side dir>")
    p.add_argument("--evaldist", default=None, help="layers: eval-distance side dir")
    p.add_argument("--rows-geo", default=f"{FAST}/research/tropics_build/rows_geo.npz")
    p.add_argument("--osm-prefix", default="osm")
    p.add_argument(
        "--neg-ratio",
        type=float,
        default=0.5,
        help="select: negatives per positive row",
    )
    args = p.parse_args()
    os.makedirs(args.work, exist_ok=True)
    STEPS[args.step](args)


STEPS = {
    "candidates": step_candidates,
    "labels": step_labels,
    "select": step_select,
    "layers": step_layers,
    "check": step_check,
}

if __name__ == "__main__":
    main()
