#!/usr/bin/env python3
r"""Build EUCROP-B: compact rows from the EuroCrops H5 set with crop-type side labels (CPU).

``research/big_levers.md`` lever #1 feed B and its critic review ("4. The first two
builds"). Non-French EuroCrops declarations (ruling R1) as extra training rows for the
lean path (``FR_LEAN_EXTRA_ROWS``), each with a fine / coarse crop-type side layer for
the lean ``eucrop`` head (:mod:`olmoearth_pretrain.train.lean.eucrop`).

Source: the helios EuroCrops sampling H5 set (``--source``; 646,212 samples of 128 px =
161,553 UTM tiles of 256 px x 4 subtiles; S2 / S1 / Landsat and the #705 maps, CDL
absent; the ``eurocrops`` raster holds HCAT3 flat IDs, 0 = no parcel). Each tile's
imagery covers its label year (Dec Y-1 .. Nov Y).

Steps (each writes into ``--work`` and refuses to redo a finished step):

1. ``candidates`` (no sample file opened): every sample's UTM footprint (tile grid from
   ``latlon_distribution.npy``), country and masks. A sample is dropped when its centre
   is within 10 km of France (Natural Earth 10m admin-0 ``FRA``, overseas departments
   included), its 128 px footprint overlaps one of the four PASTIS S2 tile footprints
   (``build_osm_landuse.PASTIS_TILES``), its footprint is within 2 km of a GLANCE eval
   window, or its centre is in no EuroCrops country (nearest country within 5 km
   otherwise). Declaration years come from the country / state (``LABEL_YEARS``), not
   from a folder: DE-LS and DE-NRW are 2021 declarations that the rslearn source files
   under 2023 (west of Saxony-Anhalt; the Elbe strip is resolved from the tile store's
   attributes), ES-Navarra is 2020, the rest of Spain 2023.
2. ``pass1``: reads only each candidate's ``timestamps`` and ``eurocrops`` (one small
   chunk). Samples whose imagery year is 2018 (EuroCrops' only 2018 declarations are the
   French RPG) are refused. Pixels map to the legend
   (:mod:`olmoearth_pretrain.train.lean.eucrop_legend`); annual codes count only when
   the imagery year is the declaration year. Picks the 64 px window with the most
   fine-labelled pixels and the 32 px window inside it with the most.
3. ``select``: a stratified subset (per-country caps, e.g. ``ESP=40000``), rows in a
   seeded random order, written as ``plan64.npz`` for
   ``build_compact_crops --plan-file`` (which reads each sample once and writes the
   64 px set and its 32 px sub-window set, plus the raw ``eurocrops`` crops).
4. ``layers``: per built set, the side directory (never inside the set): ``eucrop.npy``
   ``(N, crop, crop, 1, 3)`` uint8 (channel 0 fine class, 1 coarse group, 2 edge = 255:
   class IDs give no parcel edges; 255 = ignore), ``valid.npy``, ``stats/eucrop_px.npz``
   (class pixel counts for class balancing), ``eval_distance_km.npz`` (per row, the
   window centre's distance to every eval's windows, the France / PASTIS / GLANCE
   flags) and ``meta.json`` (``parent_build_id``, legend, every mask rule and count,
   per-country and per-class counts).

The French RPG of the rslearn tile store (``tiles/eurocrops/2018/``) is refused by
:func:`refuse_2018` wherever this script touches the tile store.

Runs in the repo venv (numpy, h5py + hdf5plugin, geopandas, shapely, pyproj, scipy); the
legend module is loaded from its file, so the workers do not import torch.

Usage::

    build_eucrop.py candidates --work W
    build_eucrop.py pass1 --work W --procs 64
    build_eucrop.py select --work W --target 200000 --cap ESP=40000 --cap FIN=20000
    python -m olmoearth_pretrain.dataset.build_compact_crops --source SRC \
        --plan-file W/plan64.npz --out fr_ec64 --crop-px 64 \
        --sub-out fr_ec32 --sub-crop-px 32 --raw-side eurocrops --workers 64
    build_eucrop.py layers --work W --set fr_ec64=<set>:<side> --set fr_ec32=...
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import os
import socket
import sys
import time
import uuid
from multiprocessing import get_context
from typing import Any

import numpy as np

SOURCE = (
    "/weka/dfive-default/helios/dataset/eurocrops_sampling/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_eurocrops_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_"
    "worldcereal_worldcover_wri_canopy_height_map/646212"
)
TILE_STORE = (
    "/weka/dfive-default/helios/dataset_creation/rslearn_dataset/tiles/eurocrops"
)
FAST = "/weka/dfive-default/josiah/fast_recipe"
NATURAL_EARTH = f"{FAST}/research/eurolu_data/naturalearth/ne_10m_admin_0_countries.shp"
EVAL_WINDOWS = f"{FAST}/research/big_levers_data/label_maps/data/eval_windows.json"
FORMAT_VERSION = 1
LAYER = "eucrop"
TILE_PX = 256  # rslearn grid tile (10 m pixels)
SAMPLE_PX = 128  # H5 subtile
FRANCE_BUFFER_KM = 10.0
GLANCE_KM = 2.0
GLANCE_HALF_M = 160.0  # GLANCE eval windows are 32 px (320 m) squares
COUNTRY_SNAP_KM = 5.0
# Declaration years of the EuroCrops v11 sources (research/big_levers_data/label_maps
# report section 4.1), by country (Natural Earth ADM0_A3) and, where a country has
# sources of several years, region. FRA (2018) is never read.
LABEL_YEARS: dict[str, int] = {
    "DNK": 2019,
    "FIN": 2020,
    "HRV": 2020,
    "NLD": 2020,
    "AUT": 2021,
    "BEL": 2021,
    "EST": 2021,
    "LTU": 2021,
    "LVA": 2021,
    "PRT": 2021,
    "SWE": 2021,
    "SVN": 2021,
    "SVK": 2021,
    "CZE": 2023,
    "IRL": 2023,
    "ESP": 2023,  # ES-Navarra: 2020 (NAVARRA_BBOX)
    "DEU": 2023,  # DE-BB; DE-LS / DE-NRW: 2021 (de_state)
}
NAVARRA_BBOX = (-2.51, 41.90, -0.72, 43.32)  # lon0, lat0, lon1, lat1
NAVARRA_YEAR = 2020
DE_WEST_YEAR = 2021
# Germany: EuroCrops has BB (east, 2023), LS and NRW (west, 2021); Saxony-Anhalt (not
# in EuroCrops) separates them except along the Elbe, where lon 10.9-12.0 is resolved
# from the tile store's attribute schema.
DE_WEST_MAX_LON = 10.9
DE_EAST_MIN_LON = 12.0
DE_SCHEMA = {"ANTRAGJAHR": 2023, "ANTRAGSJAH": 2021, "WJ": 2021}
FRENCH_RPG_YEAR = 2018


def refuse_2018(path: str) -> str:
    """Refuse any path into the tile store's ``2018`` folder (the French RPG)."""
    norm = os.path.normpath(path)
    if f"{os.sep}2018{os.sep}" in norm + os.sep or norm.endswith(f"{os.sep}2018"):
        raise ValueError(f"refusing {path}: tiles/eurocrops/2018 is the French RPG")
    return path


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
    module.HCAT3_MAPPING = os.path.join(
        here, "..", "..", "data", "eurocrops_hcat3_mapping.json"
    )
    return module


def build_masks_module() -> Any:
    """``build_osm_landuse`` (PASTIS tile footprints and the France mask's rule)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import build_osm_landuse

    return build_osm_landuse


def git_commit() -> str:
    """The repo commit (or 'unknown')."""
    return build_masks_module().git_commit()


def save_json(path: str, obj: Any) -> None:
    """Write ``obj`` as JSON (atomically)."""
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- geometry


def tile_grid(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """The rslearn UTM grid tile (EPSG, col, row) of each tile centre.

    The standard zone of the centre, else the neighbouring zone in which the centre
    sits at a tile's centre (rslearn picks the zone at window creation).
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
            fx = np.asarray(east) / (TILE_PX * 10.0)
            fy = -np.asarray(north) / (TILE_PX * 10.0)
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


def footprints(
    epsg: np.ndarray, x0: np.ndarray, y0: np.ndarray, size: int
) -> dict[str, np.ndarray]:
    """Centre and corner lon/lat of ``size`` px squares at top-left pixel (x0, y0)."""
    from pyproj import Transformer

    n = len(epsg)
    lon = np.zeros(n)
    lat = np.zeros(n)
    corners_lon = np.zeros((n, 4))
    corners_lat = np.zeros((n, 4))
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{e}", "EPSG:4326", always_xy=True)
        lo, la = tr.transform((x0[m] + size / 2) * 10.0, -(y0[m] + size / 2) * 10.0)
        lon[m], lat[m] = lo, la
        for k, (dx, dy) in enumerate(((0, 0), (size, 0), (0, size), (size, size))):
            lo, la = tr.transform((x0[m] + dx) * 10.0, -(y0[m] + dy) * 10.0)
            corners_lon[m, k], corners_lat[m, k] = lo, la
    return dict(lon=lon, lat=lat, corners_lon=corners_lon, corners_lat=corners_lat)


def france_mask(lon: np.ndarray, lat: np.ndarray, km: float) -> np.ndarray:
    """Centre within ``km`` (ground distance) of France (Natural Earth 10m FRA).

    Overseas departments included; ``build_osm_landuse.france_mask`` (each part buffered
    in its own azimuthal-equidistant projection, not EPSG:8857).
    """
    return build_masks_module().france_mask(lon, lat, NATURAL_EARTH, km)


def countries(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """ADM0_A3 of the country holding each point.

    Else the nearest EuroCrops country within COUNTRY_SNAP_KM; else ``NONE``.
    """
    import geopandas as gpd

    ne = gpd.read_file(NATURAL_EARTH)[["ADM0_A3", "geometry"]]
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    hit = gpd.sjoin(pts, ne, how="left", predicate="within")
    hit = hit[~hit.index.duplicated(keep="first")]
    iso = hit["ADM0_A3"].reindex(range(len(lon))).fillna("NONE").to_numpy(dtype=object)
    missing = np.flatnonzero(iso == "NONE")
    if len(missing):
        ec = ne[ne.ADM0_A3.isin(list(LABEL_YEARS))].to_crs("EPSG:3035")
        sub = pts.iloc[missing].to_crs("EPSG:3035")
        near = gpd.sjoin_nearest(
            sub, ec, how="left", max_distance=COUNTRY_SNAP_KM * 1000
        )
        near = near[~near.index.duplicated(keep="first")]
        iso[missing] = near["ADM0_A3"].reindex(sub.index).fillna("NONE").to_numpy()
    return iso.astype("U4")


def de_west_from_tile_store(lon: float, lat: float) -> bool | None:
    """Whether a German point's EuroCrops parcels are DE-LS / DE-NRW (2021).

    Rather than DE-BB (2023), from the attribute schema of the 2023 tile-store files
    around it (None: no parcel file).
    """
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x, y = tr.transform(lon, lat)
    tx, ty = int(math.floor(x / 10 / 512)), int(math.floor(y / 10 / 512))
    votes: collections.Counter[int] = collections.Counter()
    for dx in (0, -1, 1):
        for dy in (0, -1, 1):
            path = refuse_2018(
                os.path.join(TILE_STORE, "2023", f"{tx + dx}_{ty + dy}.geojson")
            )
            if not os.path.exists(path):
                continue
            with open(path) as f:
                feats = json.load(f).get("features", [])
            for feat in feats[:200]:
                props = feat.get("properties", {})
                for key, year in DE_SCHEMA.items():
                    if key in props:
                        votes[year] += 1
        if votes:
            break
    if not votes:
        return None
    return votes.most_common(1)[0][0] == DE_WEST_YEAR


def label_years(
    iso: np.ndarray, lon: np.ndarray, lat: np.ndarray, tile: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Per sample the declaration year(s) of its country / state: ``(y0, y1)`` (-1 none).

    Spain holds two sources: ES-Navarra (2020) and the rest (2023); a Navarra sample
    accepts either year (its imagery year names the file it came from).
    """
    y0 = np.array([LABEL_YEARS.get(str(c), -1) for c in iso], dtype=np.int64)
    y1 = np.full(len(iso), -1, dtype=np.int64)
    lo0, la0, lo1, la1 = NAVARRA_BBOX
    navarra = (iso == "ESP") & (lon >= lo0) & (lon <= lo1) & (lat >= la0) & (lat <= la1)
    y1[navarra] = NAVARRA_YEAR
    de = iso == "DEU"
    west = de & (lon < DE_WEST_MAX_LON)
    strip = np.flatnonzero(de & (lon >= DE_WEST_MAX_LON) & (lon < DE_EAST_MIN_LON))
    counts = {"de_west_by_lon": int(west.sum()), "de_strip_samples": len(strip)}
    # One tile-store lookup per tile (the 4 subtiles share it).
    by_tile: dict[int, bool | None] = {}
    for i in strip:
        t = int(tile[i])
        if t not in by_tile:
            by_tile[t] = de_west_from_tile_store(float(lon[i]), float(lat[i]))
        # No parcel file to tell (rare): the west's year, so annual codes are only
        # trusted where they cannot be a 2021 declaration under 2023 imagery.
        if by_tile[t] is None or by_tile[t]:
            west[i] = True
    counts["de_strip_tiles"] = len(by_tile)
    counts["de_strip_tiles_west"] = sum(1 for v in by_tile.values() if v)
    counts["de_strip_tiles_unknown"] = sum(1 for v in by_tile.values() if v is None)
    y0[west] = DE_WEST_YEAR
    counts["de_west_samples"] = int(west.sum())
    counts["es_navarra_samples"] = int(navarra.sum())
    return y0, y1, counts


def glance_near(fp: dict[str, np.ndarray], epsg: np.ndarray, x0: np.ndarray,
                y0: np.ndarray, size: int, km: float) -> np.ndarray:  # fmt: skip
    """Footprint within ``km`` of a GLANCE window (window edge to footprint edge).

    Both are squares in the footprint's UTM zone (the GLANCE window a
    ``2 * GLANCE_HALF_M`` one around its centre): the distance is box to box, ``hypot``
    of the per-axis gaps (0 where they overlap). Before, the window was a disc of
    radius ``GLANCE_HALF_M``, up to ~66 m short on the diagonals.
    """
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    with open(EVAL_WINDOWS) as f:
        glance = json.load(f)["glance"]
    g = np.array([[r[0], r[1]] for r in glance if r[0] is not None], float)
    xyz = _xyz(g[:, 1], g[:, 0])
    tree = cKDTree(xyz)
    half_diag_km = size * 10 * math.sqrt(2) / 2 / 1000
    reach = km + half_diag_km + GLANCE_HALF_M / 1000 * math.sqrt(2)
    chord = 2 * math.sin(reach / 6371.0 / 2)
    cand = tree.query_ball_point(_xyz(fp["lat"], fp["lon"]), r=chord)
    out = np.zeros(len(epsg), dtype=bool)
    transformers: dict[int, Any] = {}
    for i, hits in enumerate(cand):
        if not hits:
            continue
        e = int(epsg[i])
        if e not in transformers:
            transformers[e] = Transformer.from_crs(
                "EPSG:4326", f"EPSG:{e}", always_xy=True
            )
        gx, gy = transformers[e].transform(g[hits, 0], g[hits, 1])
        ex0, ex1 = x0[i] * 10.0, (x0[i] + size) * 10.0
        ny1, ny0 = -y0[i] * 10.0, -(y0[i] + size) * 10.0
        h = GLANCE_HALF_M
        dx = np.maximum(np.maximum(ex0 - (gx + h), (gx - h) - ex1), 0.0)
        dy = np.maximum(np.maximum(ny0 - (gy + h), (gy - h) - ny1), 0.0)
        d = np.hypot(dx, dy)
        out[i] = bool((d < km * 1000).any())
    return out


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def eval_distances(lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """Great-circle km from each point to the nearest window of every eval with coords."""
    from scipy.spatial import cKDTree

    with open(EVAL_WINDOWS) as f:
        evals = json.load(f)
    pts = _xyz(lat, lon)
    out = {}
    for name, rows in evals.items():
        ll = np.array([[r[1], r[0]] for r in rows if r[0] is not None], float)
        if not len(ll):
            continue
        d, _ = cKDTree(_xyz(ll[:, 0], ll[:, 1])).query(pts, k=1)
        out[name] = (2 * 6371.0 * np.arcsin(np.clip(d / 2, 0, 1))).astype(np.float32)
    return out


# --------------------------------------------------------------------------- steps


def step_candidates(args: argparse.Namespace) -> None:
    """Geometry, countries, masks and declaration years of every H5 sample."""
    path = os.path.join(args.work, "candidates.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    started = time.time()
    ll = np.load(os.path.join(args.source, "latlon_distribution.npy")).astype(float)
    n = len(ll)
    if n % 4:
        raise ValueError("latlon_distribution rows are not 4 subtiles per tile")
    tiles = ll[::4]
    if not np.array_equal(np.repeat(tiles, 4, axis=0), ll):
        raise ValueError("subtiles of a tile do not share its centre")
    grid = tile_grid(tiles[:, 0], tiles[:, 1])
    if float(grid["residual"].max()) > 1e-3:
        raise ValueError(f"tile centre off the grid by {grid['residual'].max():.4f}")
    tile = np.arange(n) // 4
    sub = np.arange(n) % 4
    epsg = grid["epsg"][tile]
    x0 = grid["col"][tile] * TILE_PX + (sub % 2) * SAMPLE_PX
    y0 = grid["row"][tile] * TILE_PX + (sub // 2) * SAMPLE_PX
    fp = footprints(epsg, x0, y0, SAMPLE_PX)
    print(f"geometry {time.time() - started:.0f}s", flush=True)
    in_france = france_mask(fp["lon"], fp["lat"], FRANCE_BUFFER_KM)
    masks = build_masks_module()
    in_pastis, pastis_counts = masks.pastis_mask(fp)
    print(f"france/pastis {time.time() - started:.0f}s", flush=True)
    near_glance = glance_near(fp, epsg, x0, y0, SAMPLE_PX, GLANCE_KM)
    print(f"glance {time.time() - started:.0f}s", flush=True)
    iso = countries(fp["lon"], fp["lat"])
    print(f"countries {time.time() - started:.0f}s", flush=True)
    y0_year, y1_year, year_counts = label_years(iso, fp["lon"], fp["lat"], tile)
    print(f"years {time.time() - started:.0f}s", flush=True)
    no_country = y0_year < 0
    keep = ~in_france & ~in_pastis & ~near_glance & ~no_country
    counts = {
        "samples": n,
        "tiles": len(tiles),
        "within_10km_france": int(in_france.sum()),
        "pastis_footprint": int(in_pastis.sum()),
        "pastis_footprint_outside_france": int((in_pastis & ~in_france).sum()),
        "pastis_by_tile": pastis_counts,
        "glance_2km": int(near_glance.sum()),
        "glance_2km_outside_france": int((near_glance & ~in_france).sum()),
        "no_eurocrops_country": int(no_country.sum()),
        "no_eurocrops_country_outside_france": int((no_country & ~in_france).sum()),
        "kept": int(keep.sum()),
        **year_counts,
        "kept_by_country": dict(collections.Counter(iso[keep].tolist()).most_common()),
        "tile_grid_max_residual": float(grid["residual"].max()),
        "seconds": time.time() - started,
    }
    np.savez(
        path,
        tile=tile,
        sub=sub,
        epsg=epsg,
        x0=x0,
        y0=y0,
        lon=fp["lon"],
        lat=fp["lat"],
        corners_lon=fp["corners_lon"],
        corners_lat=fp["corners_lat"],
        in_france_10km=in_france,
        in_pastis=in_pastis,
        near_glance_2km=near_glance,
        iso3=iso,
        label_year0=y0_year,
        label_year1=y1_year,
        keep=keep,
    )
    save_json(os.path.join(args.work, "candidates.json"), counts)
    print(json.dumps(counts, indent=1))


_P1: dict[str, Any] = {}


def _p1_init(source: str, year0: np.ndarray, year1: np.ndarray) -> None:
    import hdf5plugin  # noqa: F401  (zstd)

    legend = load_legend()
    _P1.update(
        source=source,
        tables=legend.tables(),
        year0=year0,
        year1=year1,
        k_fine=len(legend.FINE_CLASSES),
        k_coarse=len(legend.COARSE_CLASSES),
        ignore=legend.IGNORE,
    )


def best_window(mask: np.ndarray, size: int, lo: tuple[int, int] = (0, 0),
                hi: tuple[int, int] | None = None) -> tuple[int, int, int]:  # fmt: skip
    """Top-left (h, w) in ``[lo, hi]`` of the ``size`` window with the most True pixels.

    Ties go to the position nearest the middle of the range. Returns (h, w, count).
    """
    integral = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    integral[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
    if hi is None:
        hi = (mask.shape[0] - size, mask.shape[1] - size)
    hs = np.arange(lo[0], hi[0] + 1)
    ws = np.arange(lo[1], hi[1] + 1)
    s = (
        integral[hs[:, None] + size, ws[None, :] + size]
        - integral[hs[:, None], ws[None, :] + size]
        - integral[hs[:, None] + size, ws[None, :]]
        + integral[hs[:, None], ws[None, :]]
    )
    mid = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    dist = (hs[:, None] - mid[0]) ** 2 + (ws[None, :] - mid[1]) ** 2
    key = s * 1e6 - dist
    i, j = np.unravel_index(int(np.argmax(key)), key.shape)
    return int(hs[i]), int(ws[j]), int(s[i, j])


def _p1_sample(index: int) -> dict[str, Any]:
    import h5py

    path = os.path.join(_P1["source"], f"sample_{index}.h5")
    out: dict[str, Any] = {"index": index}
    for attempt in range(3):
        try:
            with h5py.File(path, "r") as f:
                ts = f["timestamps"][()]
                ec = f["eurocrops"][()][:, :, 0, 0] if "eurocrops" in f else None
            break
        except Exception as e:  # noqa: BLE001 - recorded per sample
            out["error"] = f"{type(e).__name__}: {e}"
            time.sleep(1 + attempt)
    else:
        return out
    out.pop("error", None)
    years = ts[:, 2].astype(np.int64)
    year = int(np.bincount(years - years.min()).argmax() + years.min())
    out["year"] = year
    out["num_timestamps"] = int(ts.shape[0])
    if ec is None:
        out["no_eurocrops"] = True
        return out
    t = _P1["tables"]
    ids = ec.astype(np.int64)
    if ids.max() > 384 or ids.min() < 0:
        out["error"] = f"flat IDs out of range {ids.min()}..{ids.max()}"
        return out
    matched = year in (int(_P1["year0"][index]), int(_P1["year1"][index]))
    out["matched"] = matched
    drop = t["annual"][ids] & (not matched)
    fine = np.where(drop, 255, t["fine"][ids])
    coarse = np.where(drop, 255, t["coarse"][ids])
    spec = fine != 255
    h64, w64, n64 = best_window(spec, 64)
    h32, w32, n32 = best_window(spec, 32, (h64, w64), (h64 + 32, w64 + 32))
    win64 = (slice(h64, h64 + 64), slice(w64, w64 + 64))
    win32 = (slice(h32, h32 + 32), slice(w32, w32 + 32))
    kf, kc = _P1["k_fine"], _P1["k_coarse"]
    out.update(
        h64=h64,
        w64=w64,
        h32=h32,
        w32=w32,
        fine64=n64,
        fine32=n32,
        labelled_tile=int((ids > 0).sum()),
        fine_tile=int(spec.sum()),
        labelled64=int((ids[win64] > 0).sum()),
        coarse64=int((coarse[win64] != 255).sum()),
        coarse32=int((coarse[win32] != 255).sum()),
        annual_dropped64=int(drop[win64].sum()),
        hist_fine64=np.bincount(fine[win64][spec[win64]], minlength=kf).astype(
            np.int32
        ),
        hist_fine32=np.bincount(fine[win32][spec[win32]], minlength=kf).astype(
            np.int32
        ),
        hist_coarse64=np.bincount(
            coarse[win64][coarse[win64] != 255], minlength=kc
        ).astype(np.int32),
        hist_flat64=np.bincount(ids[win64].ravel(), minlength=385).astype(np.int32),
    )
    return out


def step_pass1(args: argparse.Namespace) -> None:
    """Read each kept candidate's eurocrops raster and timestamps; choose windows."""
    path = os.path.join(args.work, "pass1.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    cand = dict(np.load(os.path.join(args.work, "candidates.npz")))
    legend = load_legend()
    kf, kc = len(legend.FINE_CLASSES), len(legend.COARSE_CLASSES)
    todo = np.flatnonzero(cand["keep"])
    if args.limit:
        rng = np.random.default_rng(args.seed)
        todo = np.sort(rng.choice(todo, size=min(args.limit, len(todo)), replace=False))
    n = len(todo)
    print(f"pass 1 over {n} samples with {args.procs} processes", flush=True)
    res: dict[str, np.ndarray] = {
        "index": todo.astype(np.int64),
        "ok": np.zeros(n, bool),
        "year": np.full(n, -1, np.int16),
        "matched": np.zeros(n, bool),
        "has_eurocrops": np.zeros(n, bool),
        "num_timestamps": np.zeros(n, np.int8),
    }
    for key in ("h64", "w64", "h32", "w32"):
        res[key] = np.zeros(n, np.int16)
    for key in (
        "fine64",
        "fine32",
        "labelled_tile",
        "fine_tile",
        "labelled64",
        "coarse64",
        "coarse32",
        "annual_dropped64",
    ):
        res[key] = np.zeros(n, np.int32)
    res["hist_fine64"] = np.zeros((n, kf), np.int32)
    res["hist_fine32"] = np.zeros((n, kf), np.int32)
    res["hist_coarse64"] = np.zeros((n, kc), np.int32)
    res["hist_flat64"] = np.zeros((n, 385), np.int32)
    errors = []
    pos = {int(s): i for i, s in enumerate(todo)}
    started = time.time()
    ctx = get_context("fork")
    with ctx.Pool(
        args.procs,
        initializer=_p1_init,
        initargs=(args.source, cand["label_year0"], cand["label_year1"]),
    ) as pool:
        for done, out in enumerate(
            pool.imap_unordered(_p1_sample, todo.tolist(), chunksize=16)
        ):
            i = pos[out["index"]]
            if "error" in out:
                errors.append(out)
                continue
            res["year"][i] = out["year"]
            res["num_timestamps"][i] = out["num_timestamps"]
            if out.get("no_eurocrops"):
                res["ok"][i] = True
                continue
            res["ok"][i] = True
            res["has_eurocrops"][i] = True
            res["matched"][i] = out["matched"]
            for key in res:
                if key in out and key not in ("index", "year", "matched"):
                    res[key][i] = out[key]
            if done % 20000 == 0:
                el = time.time() - started
                print(f"{done}/{n} {done / max(el, 1e-9):.0f}/s {el:.0f}s", flush=True)
    np.savez(path, **res)
    summary = {
        "samples": n,
        "errors": len(errors),
        "no_eurocrops": int((res["ok"] & ~res["has_eurocrops"]).sum()),
        "year_2018": int((res["year"] == FRENCH_RPG_YEAR).sum()),
        "year_matched": int(res["matched"].sum()),
        "years": dict(
            collections.Counter(res["year"][res["ok"]].tolist()).most_common()
        ),
        "seconds": time.time() - started,
        "procs": args.procs,
    }
    with open(os.path.join(args.work, "pass1_errors.jsonl"), "w") as f:
        for e in errors:
            f.write(json.dumps(e) + "\n")
    save_json(os.path.join(args.work, "pass1.json"), summary)
    print(json.dumps(summary, indent=1))


def parse_caps(items: list[str] | None) -> dict[str, int]:
    """``ISO=count`` pairs."""
    caps = {}
    for item in items or []:
        name, value = item.split("=")
        caps[name.strip().upper()] = int(value)
    return caps


def step_select(args: argparse.Namespace) -> None:
    """Stratified sample choice and the row plan (rows in a seeded random order)."""
    out_path = os.path.join(args.work, args.plan_name)
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists")
    cand = dict(np.load(os.path.join(args.work, "candidates.npz")))
    p1 = dict(np.load(os.path.join(args.work, "pass1.npz")))
    legend = load_legend()
    idx = p1["index"]
    iso = cand["iso3"][idx]
    refused_2018 = p1["year"] == FRENCH_RPG_YEAR
    eligible = (
        p1["ok"]
        & p1["has_eurocrops"]
        & ~refused_2018
        & (p1["fine32"] >= args.min_fine32)
        & (p1["num_timestamps"] > 0)
    )
    # Rarity priority: sum over the 64 px window's fine classes of px * (F / F_k)^0.5.
    px = p1["hist_fine64"][eligible].sum(0).astype(np.float64)
    factor = np.sqrt(px.sum() / np.maximum(px, 1.0))
    rarity = (p1["hist_fine64"] * factor[None, :]).sum(1) / (64 * 64)
    caps = parse_caps(args.cap)
    rng = np.random.default_rng(args.seed)
    chosen = np.zeros(len(idx), bool)
    per_country = {}
    for c in sorted(set(iso[eligible].tolist())):
        m = np.flatnonzero(eligible & (iso == c))
        quota = min(len(m), caps.get(c, len(m)))
        if quota < len(m):
            # Weighted draw without replacement (Efraimidis-Spirakis), weight
            # 1 + rarity / median rarity: rare-crop windows more often.
            w = 1.0 + rarity[m] / max(float(np.median(rarity[eligible])), 1e-6)
            keys = np.log(rng.random(len(m))) / w
            pick = m[np.argsort(-keys)[:quota]]
        else:
            pick = m
        chosen[pick] = True
        per_country[c] = {"eligible": len(m), "chosen": len(pick)}
    total = int(chosen.sum())
    if args.target and total > args.target:
        # Thin every country alike to the target.
        sel = np.flatnonzero(chosen)
        keep = rng.choice(sel, size=args.target, replace=False)
        chosen[:] = False
        chosen[keep] = True
        for c in per_country:
            per_country[c]["chosen"] = int((chosen & (iso == c)).sum())
    rows = np.flatnonzero(chosen)
    rows = rows[rng.permutation(len(rows))]
    source_index = idx[rows].astype(np.int64)
    crop_hw = np.stack([p1["h64"][rows], p1["w64"][rows]], 1).astype(np.int16)
    sub_crop_hw = np.stack([p1["h32"][rows], p1["w32"][rows]], 1).astype(np.int16)
    np.savez(
        out_path,
        source_index=source_index,
        crop_hw=crop_hw,
        sub_crop_hw=sub_crop_hw,
        crop_px=64,
        sub_crop_px=32,
        tile_px=SAMPLE_PX,
        seed=args.seed,
        num_source=len(cand["keep"]),
        pass1_row=rows.astype(np.int64),
        year=p1["year"][rows],
        matched=p1["matched"][rows],
        iso3=iso[rows],
    )
    fine_px = p1["hist_fine32"][rows].sum(0)
    summary = {
        "plan": out_path,
        "rows": len(rows),
        "eligible": int(eligible.sum()),
        "refused_year_2018": int(refused_2018.sum()),
        "below_min_fine32": int(
            (p1["ok"] & p1["has_eurocrops"] & (p1["fine32"] < args.min_fine32)).sum()
        ),
        "min_fine32": args.min_fine32,
        "caps": caps,
        "target": args.target,
        "per_country": per_country,
        "year_matched_rows": int(p1["matched"][rows].sum()),
        "fine32_px": {
            name: int(v) for name, v in zip(legend.FINE_CLASSES, fine_px.tolist())
        },
        "seed": args.seed,
    }
    save_json(out_path.replace(".npz", ".json"), summary)
    print(json.dumps(summary, indent=1))


def step_layers(args: argparse.Namespace) -> None:
    """Side layers, class counts, eval distances and meta.json of built sets."""
    legend = load_legend()
    names = legend.hcat_names(legend.HCAT3_MAPPING)
    cand = dict(np.load(os.path.join(args.work, "candidates.npz")))
    cand_counts = json.load(open(os.path.join(args.work, "candidates.json")))
    p1_summary = json.load(open(os.path.join(args.work, "pass1.json")))
    plan = dict(np.load(os.path.join(args.work, args.plan_name)))
    select_summary = json.load(
        open(os.path.join(args.work, args.plan_name.replace(".npz", ".json")))
    )
    kf, kc = len(legend.FINE_CLASSES), len(legend.COARSE_CLASSES)
    for item in args.set:
        name, dirs = item.split("=", 1)
        set_dir, side_dir = dirs.split(":")
        started = time.time()
        if os.path.exists(side_dir) and os.listdir(side_dir):
            raise SystemExit(f"{side_dir} exists and is not empty")
        meta = json.load(open(os.path.join(set_dir, "meta.json")))
        n, crop = int(meta["num_rows"]), int(meta["crop_px"])
        si = np.load(os.path.join(set_dir, "index", "source_index.npy"))
        hw = np.load(os.path.join(set_dir, "index", "crop_hw.npy")).astype(np.int64)
        if not np.array_equal(si, plan["source_index"]):
            raise ValueError(f"{set_dir}: rows are not the plan's")
        raw = np.load(os.path.join(set_dir, "raw_side", "eurocrops.npy"), mmap_mode="r")
        raw_present = np.load(
            os.path.join(set_dir, "raw_side", "eurocrops_present.npy")
        )
        if raw.shape != (n, crop, crop, 1, 1):
            raise ValueError(f"raw eurocrops shape {raw.shape}")
        os.makedirs(os.path.join(side_dir, "stats"), exist_ok=True)
        layer = np.lib.format.open_memmap(
            os.path.join(side_dir, f"{LAYER}.npy"),
            mode="w+",
            dtype=np.uint8,
            shape=(n, crop, crop, 1, legend.NUM_CHANNELS),
        )
        matched = plan["matched"].astype(bool)
        fine_px = np.zeros(kf, np.int64)
        coarse_px = np.zeros(kc, np.int64)
        fine_rows = np.zeros(kf, np.int64)
        row_fine = np.zeros(n, np.int32)
        row_coarse = np.zeros(n, np.int32)
        row_fine_frac = np.zeros((n, kf), np.float32)
        step = 4096
        for a in range(0, n, step):
            b = min(a + step, n)
            ids = np.asarray(raw[a:b, :, :, 0, 0])
            fine, coarse = legend.side_labels(ids, matched[a:b])
            layer[a:b, :, :, 0, legend.CH_FINE] = fine
            layer[a:b, :, :, 0, legend.CH_COARSE] = coarse
            layer[a:b, :, :, 0, legend.CH_EDGE] = legend.IGNORE
            fv = fine != legend.IGNORE
            cv = coarse != legend.IGNORE
            fine_px += np.bincount(fine[fv], minlength=kf)
            coarse_px += np.bincount(coarse[cv], minlength=kc)
            row_fine[a:b] = fv.reshape(b - a, -1).sum(1)
            row_coarse[a:b] = cv.reshape(b - a, -1).sum(1)
            for k in range(kf):
                cnt = (fine == k).reshape(b - a, -1).sum(1)
                row_fine_frac[a:b, k] = cnt / float(crop * crop)
                fine_rows[k] += int((cnt > 0).sum())
        layer.flush()
        del layer
        row_ok = np.load(os.path.join(set_dir, "index", "valid.npy"))
        # Window geometry: the stored crop inside the H5 sample (crop_hw is relative
        # to the 128 px sample).
        s = si.astype(np.int64)
        epsg = cand["epsg"][s]
        wx0 = cand["x0"][s] + hw[:, 1]
        wy0 = cand["y0"][s] + hw[:, 0]
        fp = footprints(epsg, wx0, wy0, crop)
        dist = eval_distances(fp["lat"], fp["lon"])
        masks = build_masks_module()
        win_pastis, _ = masks.pastis_mask(fp)
        win_glance = glance_near(fp, epsg, wx0, wy0, crop, GLANCE_KM)
        if win_pastis.any() or win_glance.any():
            # A window lies inside its sample's footprint, which passed both.
            raise ValueError(
                f"{name}: windows inside a mask (PASTIS {win_pastis.sum()}, GLANCE "
                f"{win_glance.sum()})"
            )
        # The France rule was applied to the sample centre; a window centre can sit up
        # to ~0.45 km closer: such rows keep their imagery but carry no label.
        win_france = france_mask(fp["lon"], fp["lat"], FRANCE_BUFFER_KM)
        valid = row_ok & raw_present & ((row_fine > 0) | (row_coarse > 0)) & ~win_france
        np.save(os.path.join(side_dir, "valid.npy"), valid)
        np.savez(
            os.path.join(side_dir, "eval_distance_km.npz"),
            **dist,
            in_france_10km=win_france,
            in_pastis=win_pastis,
            near_glance_2km=win_glance,
            lat=fp["lat"].astype(np.float32),
            lon=fp["lon"].astype(np.float32),
        )
        build_id = uuid.uuid4().hex
        np.savez(
            os.path.join(side_dir, "stats", "eucrop_px.npz"),
            fine_px=fine_px,
            coarse_px=coarse_px,
            fine_rows=fine_rows,
            fine_classes=np.array(legend.FINE_CLASSES),
            coarse_classes=np.array(legend.COARSE_CLASSES),
            row_fine_px=row_fine,
            row_coarse_px=row_coarse,
            row_fine_frac=row_fine_frac,
            build_id=build_id,
            num_rows=n,
        )
        iso = plan["iso3"].astype(str)
        by_country = {}
        for c in sorted(set(iso.tolist())):
            m = iso == c
            by_country[c] = {
                "rows": int(m.sum()),
                "valid_rows": int((valid & m).sum()),
                "year_matched_rows": int((matched & m).sum()),
                "fine_px": int(row_fine[m].sum()),
            }
        total_px = n * crop * crop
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
                {
                    "channel": legend.CH_COARSE,
                    "name": "coarse",
                    "ignore": legend.IGNORE,
                },
                {
                    "channel": legend.CH_EDGE,
                    "name": "edge",
                    "ignore": legend.IGNORE,
                    "note": "always 255: the H5 raster holds class IDs, not parcel IDs",
                },
            ],
            "fine_classes": list(legend.FINE_CLASSES),
            "coarse_classes": list(legend.COARSE_CLASSES),
            "legend": legend.legend_records(names),
            "source": args.source,
            "source_licence": (
                "EuroCrops v11 (Zenodo 14094196), CC-BY-SA-4.0; per-country "
                "declaration sources are open"
            ),
            "rulings": {
                "R1": "non-French EuroCrops declarations allowed (Josiah)",
                "refused": "French RPG (EuroCrops FR 2018, tile store 2018/): every "
                "sample with imagery year 2018 is refused, and the tile store's "
                "2018/ folder is never read (refuse_2018)",
            },
            "masks": {
                "rules": [
                    "sample centre within 10 km of Natural Earth 10m admin-0 FRA "
                    "(overseas departments included; buffer in local azimuthal-"
                    "equidistant projections)",
                    "sample footprint (128 px) overlaps a PASTIS S2 tile footprint "
                    "(T30UXV, T31TFJ, T31TFM, T32ULU; full 109.8 km tiles)",
                    "sample footprint within 2 km of a GLANCE eval window (window "
                    "edge to footprint edge)",
                    "sample centre in no EuroCrops country (nearest within 5 km)",
                    "imagery year 2018 (French RPG)",
                    "fewer than min_fine32 fine-labelled pixels in the 32 px window",
                ],
                "candidates": cand_counts,
                "pass1": p1_summary,
                "select": select_summary,
                "rows_checked_after_build": {
                    "window_within_10km_france_label_invalid": int(win_france.sum()),
                    "window_overlaps_pastis": int(win_pastis.sum()),
                    "window_within_2km_glance": int(win_glance.sum()),
                },
            },
            "label_years": {
                "by_country": LABEL_YEARS,
                "es_navarra": NAVARRA_YEAR,
                "de_ls_nrw": DE_WEST_YEAR,
                "rule": "annual codes valid only where the imagery year (majority "
                "year of the 12 timestamps) is the country / state declaration "
                "year; permanent codes always valid",
            },
            "summary": {
                "valid_rows": int(valid.sum()),
                "year_matched_rows": int(matched.sum()),
                "fine_px_share": float(fine_px.sum() / total_px),
                "coarse_px_share": float(coarse_px.sum() / total_px),
                "fine_px": {
                    k: int(v) for k, v in zip(legend.FINE_CLASSES, fine_px.tolist())
                },
                "fine_rows_any": {
                    k: int(v) for k, v in zip(legend.FINE_CLASSES, fine_rows.tolist())
                },
                "coarse_px": {
                    k: int(v) for k, v in zip(legend.COARSE_CLASSES, coarse_px.tolist())
                },
                "by_country": by_country,
                "eval_distance_km_min": {
                    k: float(v.min()) for k, v in dist.items() if len(v)
                },
            },
            "build": {
                "argv": sys.argv,
                "git_commit": git_commit(),
                "host": socket.gethostname(),
                "seconds": time.time() - started,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        }
        save_json(os.path.join(side_dir, "meta.json"), side_meta)
        print(
            f"{name}: {n} rows, {int(valid.sum())} valid, fine px share "
            f"{side_meta['summary']['fine_px_share']:.3f}, {time.time() - started:.0f}s",
            flush=True,
        )


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=["candidates", "pass1", "select", "layers"])
    p.add_argument("--work", required=True)
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--procs", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="pass1: random subset (pilot)")
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--target", type=int, default=200000)
    p.add_argument("--cap", action="append", help="select: ISO=max samples")
    p.add_argument("--min-fine32", type=int, default=103, help="10%% of 32x32")
    p.add_argument("--plan-name", default="plan64.npz")
    p.add_argument("--set", action="append", help="layers: name=<set dir>:<side dir>")
    args = p.parse_args()
    os.makedirs(args.work, exist_ok=True)
    {
        "candidates": step_candidates,
        "pass1": step_pass1,
        "select": step_select,
        "layers": step_layers,
    }[args.step](args)


if __name__ == "__main__":
    main()
