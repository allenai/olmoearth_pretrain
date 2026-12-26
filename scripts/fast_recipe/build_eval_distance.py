#!/usr/bin/env python3
r"""Per-row distance from each row's 128 px sample to every eval's windows (model-free, CPU).

Three steps; ``distances`` and ``mask-side`` write new directories next to the sets
(never inside them):

``windows``: the eval-windows file ``distances`` reads: ``--base`` (an existing one) plus
the windows of ``--add`` evals from ``--geometry`` (``research/eucrop_audit/v2b/
eval_geometry_v2b.json``: per window ``name``, ``split``, ``crs``, lon/lat ``ring``), their
pixel bounds recovered from the ring in the window's CRS, each checked against the eval
dataset's own ``metadata.json`` (every window, all splits; label and point lon/lat from
it). ``datasets/eval_windows_v2.json`` = the v1 file + ``canada_crops_fine``.

``distances``: for every row of a compact crop set (``fr_c32``, ``fr_c64``, ``fr_c32x2``,
``fr_ec32``, ``fr_ec64``), the ground distance (km) from the row's 128 px H5 sample
footprint (1.28 km square; the row's crop window lies inside it) to the nearest window of
each eval (all splits), box to box: 0 when they overlap. Written as a row layer the lean
loader reads (``CompactSourceConfig.row_layers``)::

    <out>/eval_dist_km.npy  (N, E) float32   km, one column per eval (meta.json columns)
    <out>/valid.npy         (N,) bool        True (every row's footprint is known)
    <out>/footprint.npz     per row EPSG, top-left pixel, centre lon/lat (diagnostics)
    <out>/meta.json         parent build_id / num_rows / crop_px, columns, eval sources,
                            per-column counts within 1 / 2 / 5 / 10 / 25 km, argv, commit

Distances up to ``--exact-km`` (default 25) are exact; beyond, each value is a lower bound
that is itself above ``--exact-km`` (the centre distance minus both half-diagonals), so any
threshold up to ``--exact-km`` reads the file exactly.

``mask-side``: a copy of a side layer (e.g. ``fr_c32_osmlu``) whose ``valid.npy`` is False
for every row within ``--km`` of the named evals' windows (``--evals``, from a
``distances`` directory of the same parent set); the layer's other files are hard links
(copies across file systems), ``meta.json`` gets a new ``build_id`` and the mask's rule
and counts (rows and, per bit, label mass removed).

Geometry. Row ``r`` is H5 sample ``s = index/source_index[r]`` of its parent's source:

* the osm_sampling #705 set (1,139,100 samples): ``--grid``
  (``research/eurolu_data/h5_sample_grid.npz``) gives its UTM grid tile ``(epsg, col,
  row)`` and 128 px subtile ``sub``: top-left pixel ``x0 = col*256 + (sub%2)*128``,
  ``y0 = row*256 + (sub//2)*128`` (``build_osm_landuse.row_windows`` without the crop
  offset);
* the EuroCrops sampling set (646,212 samples): ``--eucrop-candidates``
  (``datasets/eucrop_work/candidates.npz`` of ``build_eucrop.py``) gives ``(epsg, x0,
  y0)`` directly.

Pixels are 10 m of the zone, pixel row = -northing / 10 (rslearn's convention, also the
eval windows'). Eval windows come from ``--eval-windows``
(default ``datasets/eval_windows_v2.json``: ``research/big_levers_data/label_maps/data/
eval_windows.json``, every window of each year-aligned eval dataset, all splits, as
``[lon, lat, time, label, split, crs, bounds]`` with pixel bounds at 10 m, plus Canada
fine from ``windows``; the Descals, Africa crop mask and Ethiopia sets were checked
equal, window for window, to their catalog and other year-aligned variants). m-eurosat
has no geolocation (its windows sit on 3 placeholder points), so it has no column;
``--meta-note m-eurosat="no geolocation"`` records that in ``meta.json``.

Distance. Candidate windows per row come from a k-d tree of window centres on the unit
sphere: a window can be the nearest box only if its centre lies within ``d1 + H`` of the
row's footprint centre (``d1`` the nearest centre distance, ``H`` the two half-diagonals),
since the nearest box is at most ``d1`` away and a box at least its centre distance minus
``H``. For each candidate the eval window's corners are projected into the row's UTM zone
(their bounding box there: a slight over-estimate of a window from another zone, so the
distance errs short), the closest points of the two axis-aligned boxes are found, and the
distance between them is the WGS84 geodesic (pyproj ``Geod``) between their lon/lat.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess  # nosec B404 (git rev-parse only)
import sys
import time
import uuid
from typing import Any

import numpy as np

FAST = "/weka/dfive-default/josiah/fast_recipe"
GRID = f"{FAST}/research/eurolu_data/h5_sample_grid.npz"
EUCROP_CANDIDATES = f"{FAST}/datasets/eucrop_work/candidates.npz"
EVAL_WINDOWS_V1 = f"{FAST}/research/big_levers_data/label_maps/data/eval_windows.json"
EVAL_WINDOWS = f"{FAST}/datasets/eval_windows_v2.json"
EVAL_GEOMETRY_V2B = f"{FAST}/research/eucrop_audit/v2b/eval_geometry_v2b.json"
EVAL_ROOT = "/weka/dfive-default/olmoearth/eval_datasets"
SOURCE_OSM = "osm_sampling_h5_20261219"
SOURCE_EUCROP = "eurocrops_sampling"
LAYER = "eval_dist_km"
FORMAT_VERSION = 1
SAMPLE_PX = 128  # H5 sample (subtile) side
TILE_PX = 256  # rslearn grid tile side
PIXEL_M = 10.0
EXACT_KM = 25.0
EARTH_KM = 6371.0088
# Slack on the candidate radius for projection scale (UTM grid vs ground, < 0.2% in a
# zone) and the sphere-vs-ellipsoid centre distances.
SLACK_FRAC = 0.01
SLACK_KM = 0.05
SUMMARY_KM = (1.0, 2.0, 5.0, 10.0, 25.0)


# --------------------------------------------------------------------------- geometry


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


def boxes_centre_lonlat(
    epsg: np.ndarray, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lon/lat of the centres of pixel boxes ``[x0, x1] x [y0, y1]`` in their zones."""
    from pyproj import Transformer

    lon = np.zeros(len(epsg))
    lat = np.zeros(len(epsg))
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{int(e)}", "EPSG:4326", always_xy=True)
        lon[m], lat[m] = tr.transform(
            (x0[m] + x1[m]) / 2.0 * PIXEL_M, -(y0[m] + y1[m]) / 2.0 * PIXEL_M
        )
    return lon, lat


def boxes_corners_lonlat(
    epsg: np.ndarray, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``[n, 4]`` lon/lat of the corners of pixel boxes in their zones."""
    from pyproj import Transformer

    n = len(epsg)
    lon = np.zeros((n, 4))
    lat = np.zeros((n, 4))
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{int(e)}", "EPSG:4326", always_xy=True)
        for k, (xs, ys) in enumerate(((x0, y0), (x1, y0), (x0, y1), (x1, y1))):
            lon[m, k], lat[m, k] = tr.transform(xs[m] * PIXEL_M, -ys[m] * PIXEL_M)
    return lon, lat


def box_gap_points(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per axis: the closest coordinates of intervals ``[a0, a1]`` and ``[b0, b1]``.

    Returns ``(a, b, overlap)``: the coordinate on each interval nearest the other (the
    middle of the overlap where they overlap) and whether they overlap.
    """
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

    ``row_box_m``: ``[n, 4]`` (east0, north0, east1, north1) metres in ``row_epsg`` (per
    pair); the windows by their corners' lon/lat ``[n, 4]``, boxed in the row's zone.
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


# --------------------------------------------------------------------------- inputs


def load_eval_windows(path: str) -> dict[str, dict[str, np.ndarray]]:
    """Per eval: window EPSG, pixel bounds, centre and corner lon/lat, split."""
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for name, rows in raw.items():
        epsg = np.array([epsg_code(r[5]) for r in rows], np.int64)
        b = np.array([r[6] for r in rows], np.float64)  # x0, y0, x1, y1 (pixels)
        lon, lat = boxes_centre_lonlat(epsg, b[:, 0], b[:, 1], b[:, 2], b[:, 3])
        clon, clat = boxes_corners_lonlat(epsg, b[:, 0], b[:, 1], b[:, 2], b[:, 3])
        half_diag_km = (
            np.hypot(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) * PIXEL_M / 2.0 / 1000.0
        )
        out[name] = dict(
            epsg=epsg,
            bounds=b,
            lon=lon,
            lat=lat,
            corners_lon=clon,
            corners_lat=clat,
            half_diag_km=half_diag_km,
            split=np.array([str(r[4]) for r in rows]),
        )
    return out


def sample_footprints(
    parent: str, grid_path: str, candidates_path: str
) -> dict[str, np.ndarray]:
    """Per row of a compact set: its 128 px H5 sample's EPSG and top-left pixel."""
    with open(os.path.join(parent, "meta.json")) as f:
        meta = json.load(f)
    source = str(meta["source"])
    si = np.load(os.path.join(parent, "index", "source_index.npy")).astype(np.int64)
    hw = np.load(os.path.join(parent, "index", "crop_hw.npy")).astype(np.int64)
    crop = int(meta["crop_px"])
    if len(si) != int(meta["num_rows"]):
        raise ValueError(
            f"{parent}: {len(si)} index rows, meta says {meta['num_rows']}"
        )
    if int(meta.get("tile_px", SAMPLE_PX)) != SAMPLE_PX:
        raise ValueError(f"{parent}: tile_px {meta.get('tile_px')} != {SAMPLE_PX}")
    if hw.min() < 0 or hw.max() > SAMPLE_PX - crop:
        raise ValueError(f"{parent}: crop windows outside the {SAMPLE_PX} px sample")
    num_source = int(os.path.basename(source.rstrip("/")))
    if SOURCE_OSM in source:
        g = np.load(grid_path)
        if len(g["epsg"]) != num_source:
            raise ValueError(f"{grid_path}: {len(g['epsg'])} samples, not {num_source}")
        epsg = g["epsg"][si].astype(np.int64)
        sub = g["sub"][si].astype(np.int64)
        x0 = g["col"][si].astype(np.int64) * TILE_PX + (sub % 2) * SAMPLE_PX
        y0 = g["row"][si].astype(np.int64) * TILE_PX + (sub // 2) * SAMPLE_PX
        geometry = os.path.abspath(grid_path)
    elif SOURCE_EUCROP in source:
        c = np.load(candidates_path)
        if len(c["epsg"]) != num_source:
            raise ValueError(
                f"{candidates_path}: {len(c['epsg'])} samples, not {num_source}"
            )
        epsg = c["epsg"][si].astype(np.int64)
        x0 = c["x0"][si].astype(np.int64)
        y0 = c["y0"][si].astype(np.int64)
        geometry = os.path.abspath(candidates_path)
    else:
        raise ValueError(f"{parent}: no sample geometry for source {source}")
    lon, lat = boxes_centre_lonlat(epsg, x0, y0, x0 + SAMPLE_PX, y0 + SAMPLE_PX)
    # The stored latlon is the sample's 256 px grid tile centre (osm_sampling) or the
    # sample's own (EuroCrops): within ~0.9 km of the footprint centre either way.
    stored = np.load(os.path.join(parent, "index", "latlon.npy")).astype(np.float64)
    off_km = (
        np.hypot(stored[:, 0] - lat, (stored[:, 1] - lon) * np.cos(np.radians(lat)))
        * 111.2
    )
    if float(off_km.max()) > 1.5:
        raise ValueError(
            f"{parent}: a footprint centre is {off_km.max():.2f} km from its stored latlon"
        )
    return dict(
        epsg=epsg,
        x0=x0,
        y0=y0,
        lon=lon,
        lat=lat,
        crop_px=np.int64(crop),
        source=np.array(source),
        geometry=np.array(geometry),
        max_offset_km=np.float64(off_km.max()),
    )


# --------------------------------------------------------------------------- distances


def nearest_box_km(
    fp: dict[str, np.ndarray], win: dict[str, np.ndarray], exact_km: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Per row: km from its sample footprint to the nearest eval window (see module doc)."""
    from scipy.spatial import cKDTree

    row_half_km = SAMPLE_PX * PIXEL_M * math.sqrt(2) / 2.0 / 1000.0
    reach_extra = row_half_km + float(win["half_diag_km"].max())
    tree = cKDTree(unit_xyz(win["lat"], win["lon"]))
    pts = unit_xyz(fp["lat"], fp["lon"])
    d1 = km_of_chord(tree.query(pts, k=1)[0])
    out = np.maximum(d1 - reach_extra, 0.0)  # lower bound everywhere
    close = np.flatnonzero(d1 <= exact_km + reach_extra)
    stats: dict[str, Any] = {"rows_exact": len(close), "pairs": 0}
    if not len(close):
        return out.astype(np.float32), stats
    radius = (d1[close] + reach_extra) * (1 + SLACK_FRAC) + SLACK_KM
    cand = tree.query_ball_point(pts[close], r=chord_of_km(radius))
    counts = np.array([len(c) for c in cand], np.int64)
    rows = np.repeat(close, counts)
    wins = np.fromiter((w for c in cand for w in c), np.int64, count=int(counts.sum()))
    stats["pairs"] = len(rows)
    x0 = fp["x0"][rows].astype(np.float64) * PIXEL_M
    y0 = fp["y0"][rows].astype(np.float64) * PIXEL_M
    span = SAMPLE_PX * PIXEL_M
    row_box = np.stack([x0, -(y0 + span), x0 + span, -y0], axis=1)
    dist = box_distances_km(
        fp["epsg"][rows], row_box, win["corners_lon"][wins], win["corners_lat"][wins]
    )
    best = np.full(len(fp["lat"]), np.inf)
    np.minimum.at(best, rows, dist)
    out[close] = best[close]
    if not np.isfinite(out).all():
        raise RuntimeError("a row near an eval got no candidate window")
    return out.astype(np.float32), stats


def git_commit(override: str | None = None) -> str:
    """``override``, else the repo commit this script runs from (``unknown`` outside one)."""
    if override:
        return override
    try:
        return subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_json(path: str, obj: Any) -> None:
    """Write JSON (indented)."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def new_out_dir(path: str) -> None:
    """Create an output directory; refuse one that exists and is not empty."""
    if os.path.isdir(path) and os.listdir(path):
        raise FileExistsError(f"{path} exists and is not empty")
    os.makedirs(path, exist_ok=True)


def step_distances(args: argparse.Namespace) -> None:
    """Write the ``eval_dist_km`` row layer of each ``--set``."""
    windows = load_eval_windows(args.eval_windows)
    names = args.evals or sorted(windows)
    unknown = sorted(set(names) - set(windows))
    if unknown:
        raise ValueError(f"evals {unknown} not in {args.eval_windows}")
    for item in args.set:
        name, _, dirs = item.partition("=")
        parent, _, out = dirs.partition(":")
        if not (name and parent and out):
            raise ValueError(f"--set {item!r}: expected name=<parent dir>:<out dir>")
        start = time.monotonic()
        new_out_dir(out)
        with open(os.path.join(parent, "meta.json")) as f:
            pmeta = json.load(f)
        fp = sample_footprints(parent, args.grid, args.eucrop_candidates)
        n = len(fp["lat"])
        dist = np.zeros((n, len(names)), np.float32)
        per_eval = {}
        for k, ev in enumerate(names):
            t0 = time.monotonic()
            dist[:, k], stats = nearest_box_km(fp, windows[ev], args.exact_km)
            per_eval[ev] = {
                "windows": len(windows[ev]["lat"]),
                "splits": {
                    s: int((windows[ev]["split"] == s).sum())
                    for s in sorted(set(windows[ev]["split"].tolist()))
                },
                **stats,
                "rows_within_km": {
                    f"{km:g}": int((dist[:, k] < km).sum()) for km in SUMMARY_KM
                },
                "seconds": round(time.monotonic() - t0, 1),
            }
            print(f"{name} {ev}: {per_eval[ev]}", flush=True)
        np.save(os.path.join(out, f"{LAYER}.npy"), dist)
        np.save(os.path.join(out, "valid.npy"), np.ones(n, dtype=bool))
        np.savez_compressed(
            os.path.join(out, "footprint.npz"),
            epsg=fp["epsg"].astype(np.int32),
            x0=fp["x0"],
            y0=fp["y0"],
            lon=fp["lon"].astype(np.float32),
            lat=fp["lat"].astype(np.float32),
        )
        meta = {
            "format_version": FORMAT_VERSION,
            "layer": LAYER,
            "build_id": uuid.uuid4().hex,
            "parent_dir": os.path.abspath(parent),
            "parent_build_id": pmeta.get("build_id"),
            "num_rows": n,
            "crop_px": int(pmeta["crop_px"]),
            "columns": names,
            "array": {
                "file": f"{LAYER}.npy",
                "shape": [n, len(names)],
                "dtype": "float32",
                "layout": "(row, eval): km from the row's 128 px sample footprint to "
                "the nearest window of the eval (all splits), box to box, 0 on overlap",
            },
            "exact_below_km": args.exact_km,
            "definition": (
                "WGS84 geodesic between the closest points of the row's 128 px H5 "
                "sample footprint (its UTM zone, 10 m pixels) and the eval window's "
                "bounding box in that zone; exact up to exact_below_km, beyond a lower "
                "bound above it (centre distance minus both half-diagonals)"
            ),
            "footprint": {
                "source": str(fp["source"]),
                "geometry_file": str(fp["geometry"]),
                "rule": "top-left x0 = col*256 + (sub%2)*128, y0 = row*256 + "
                "(sub//2)*128 (osm_sampling grid) or candidates x0/y0 (EuroCrops); "
                "128 px, pixel row = -northing/10",
                "max_centre_offset_vs_index_latlon_km": float(fp["max_offset_km"]),
            },
            "eval_windows": {
                "file": os.path.abspath(args.eval_windows),
                "per_eval": per_eval,
            },
            "valid_rule": "every row (its footprint is known)",
            **parse_notes(args.meta_note),
            "build": {
                "argv": sys.argv,
                "git_commit": git_commit(args.git_commit),
                "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "seconds": round(time.monotonic() - start, 1),
            },
        }
        save_json(os.path.join(out, "meta.json"), meta)
        print(f"{name}: wrote {out} in {time.monotonic() - start:.0f}s", flush=True)


def parse_notes(items: list[str] | None) -> dict[str, str]:
    """``--meta-note KEY=VALUE`` items as a dict."""
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--meta-note {item!r}: expected KEY=VALUE")
        out[key.strip()] = value.strip()
    return out


# --------------------------------------------------------------------------- windows


def ring_bounds(crs: str, ring: list[list[float]]) -> list[int]:
    """Pixel bounds ``[x0, y0, x1, y1]`` (10 m, row = -northing / 10) of a lon/lat ring."""
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    east, north = tr.transform([p[0] for p in ring], [p[1] for p in ring])
    xs = np.asarray(east) / PIXEL_M
    ys = -np.asarray(north) / PIXEL_M
    out = [xs.min(), ys.min(), xs.max(), ys.max()]
    rounded = [int(round(v)) for v in out]
    if max(abs(a - b) for a, b in zip(out, rounded)) > 0.01:
        raise ValueError(f"ring of {crs} is not on the 10 m pixel grid: {out}")
    return rounded


def dataset_windows(root: str) -> dict[str, dict[str, Any]]:
    """``{window name: metadata.json}`` of every window of an rslearn eval dataset."""
    import glob
    from concurrent.futures import ThreadPoolExecutor

    paths = sorted(glob.glob(os.path.join(root, "windows", "*", "*")))

    def read(path: str) -> tuple[str, dict[str, Any]]:
        with open(os.path.join(path, "metadata.json")) as f:
            return os.path.basename(path), json.load(f)

    with ThreadPoolExecutor(64) as pool:
        pairs = list(pool.map(read, paths))
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError(f"{root}: window names repeat across groups")
    return out


def step_windows(args: argparse.Namespace) -> None:
    """Write ``--out``: ``--base`` plus the ``--add`` evals' windows from ``--geometry``."""
    with open(args.base) as f:
        out = json.load(f)
    with open(args.geometry) as f:
        geometry = json.load(f)
    for name in args.add:
        if name in out:
            raise ValueError(f"{name} is already in {args.base}")
        key = f"{name}_year_aligned" if f"{name}_year_aligned" in geometry else name
        recs = geometry[key]
        meta = dataset_windows(os.path.join(args.eval_root, key))
        if {r["name"] for r in recs} != set(meta) or len(recs) != len(meta):
            raise ValueError(
                f"{key}: the geometry file and the dataset differ in windows"
            )
        rows = []
        for r in recs:
            m = meta[r["name"]]
            bounds = ring_bounds(r["crs"], r["ring"])
            proj = m["projection"]
            if (
                bounds != list(m["bounds"])
                or r["crs"] != proj["crs"]
                or (proj["x_resolution"], proj["y_resolution"]) != (PIXEL_M, -PIXEL_M)
            ):
                raise ValueError(f"{key}/{r['name']}: {bounds} vs {m['bounds']}")
            opts = m.get("options") or {}
            split = opts.get("eval_split", opts.get("split"))
            if split != r["split"]:
                raise ValueError(f"{key}/{r['name']}: split {r['split']} vs {split}")
            rows.append(
                [
                    opts.get("lon", r["lon"]),
                    opts.get("lat", r["lat"]),
                    m["time_range"][0][:10],
                    opts.get("label"),
                    split,
                    r["crs"],
                    bounds,
                ]
            )
        out[name] = rows
        print(f"{name}: {len(rows)} windows from {key}", flush=True)
    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out} exists")
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {args.out}: {', '.join(f'{k} {len(v)}' for k, v in out.items())}")


# --------------------------------------------------------------------------- mask-side


def link_or_copy(src: str, dst: str) -> str:
    """Hard-link ``src`` to ``dst`` (copy across file systems); returns which."""
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def near_rows(dist_dir: str, evals: list[str], km: float) -> tuple[np.ndarray, dict]:
    """Rows within ``km`` of any of ``evals``' windows, from a ``distances`` directory."""
    with open(os.path.join(dist_dir, "meta.json")) as f:
        meta = json.load(f)
    missing = sorted(set(evals) - set(meta["columns"]))
    if missing:
        raise ValueError(f"{dist_dir} has no column for {missing}")
    if km > float(meta["exact_below_km"]):
        raise ValueError(
            f"{km} km is beyond the exact range of {dist_dir} ({meta['exact_below_km']})"
        )
    dist = np.load(os.path.join(dist_dir, f"{LAYER}.npy"), mmap_mode="r")
    cols = [meta["columns"].index(e) for e in evals]
    return (np.asarray(dist[:, cols]) < km).any(axis=1), meta


def step_mask_side(args: argparse.Namespace) -> None:
    """Copy a side layer with rows near the named evals' windows invalid."""
    with open(os.path.join(args.side, "meta.json")) as f:
        smeta = json.load(f)
    near, dmeta = near_rows(args.dist, args.evals, args.km)
    for key in ("parent_build_id", "num_rows"):
        if smeta.get(key) != dmeta.get(key):
            raise ValueError(
                f"{args.side} and {args.dist} differ in {key}: {smeta.get(key)} vs "
                f"{dmeta.get(key)}"
            )
    valid = np.load(os.path.join(args.side, "valid.npy"))
    if valid.shape != near.shape or valid.dtype != bool:
        raise ValueError(f"{args.side}/valid.npy: {valid.dtype} {valid.shape}")
    removed = valid & near
    new_valid = valid & ~near
    new_out_dir(args.out)
    how = {}
    for entry in sorted(os.listdir(args.side)):
        if entry in ("valid.npy", "meta.json"):
            continue
        src = os.path.join(args.side, entry)
        if os.path.isfile(src):
            how[entry] = link_or_copy(src, os.path.join(args.out, entry))
    np.save(os.path.join(args.out, "valid.npy"), new_valid)
    counts: dict[str, Any] = {
        "rows": int(len(valid)),
        "valid_before": int(valid.sum()),
        "valid_after": int(new_valid.sum()),
        "removed": int(removed.sum()),
        "near_rows_all": int(near.sum()),
    }
    stats_path = os.path.join(args.side, "stats.npz")
    if os.path.exists(stats_path):
        st = np.load(stats_path)
        frac = st["frac"]
        px = int(smeta["crop_px"]) ** 2
        per_bit = {}
        for k, bit in enumerate(st["bit_names"].tolist()):
            before = frac[valid, k].astype(np.float64)
            cut = frac[removed, k].astype(np.float64)
            per_bit[bit] = {
                "row_eq_before": round(float(before.sum()), 3),
                "row_eq_removed": round(float(cut.sum()), 3),
                "pixels_removed": int(round(float(cut.sum()) * px)),
                "share_removed": round(float(cut.sum() / max(before.sum(), 1e-9)), 5),
                "rows_any_before": int((before > 0).sum()),
                "rows_any_removed": int((cut > 0).sum()),
                "rows_ge_10pct_removed": int((cut >= 0.1).sum()),
            }
        counts["label_mass"] = per_bit
    meta = dict(smeta)
    meta["build_id"] = uuid.uuid4().hex
    meta["masked_from"] = {
        "dir": os.path.abspath(args.side),
        "build_id": smeta.get("build_id"),
        "files": how,
    }
    meta["eval_mask"] = {
        "evals": args.evals,
        "km": args.km,
        "rule": f"valid False where the row's 128 px sample footprint is within "
        f"{args.km:g} km (ground, box to box) of any window of {args.evals} (all splits)",
        "distances": {
            "dir": os.path.abspath(args.dist),
            "build_id": dmeta.get("build_id"),
        },
        "counts": counts,
        "argv": sys.argv,
        "git_commit": git_commit(args.git_commit),
        "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    meta["valid_rule"] = (
        f"{smeta.get('valid_rule', '')}; and {meta['eval_mask']['rule']}"
    )
    save_json(os.path.join(args.out, "meta.json"), meta)
    print(json.dumps({"out": args.out, **counts}, indent=1), flush=True)


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("distances", help="per-row eval distances (row layer)")
    p.add_argument("--set", action="append", required=True, help="name=<parent>:<out>")
    p.add_argument("--grid", default=GRID)
    p.add_argument("--eucrop-candidates", default=EUCROP_CANDIDATES)
    p.add_argument("--eval-windows", default=EVAL_WINDOWS)
    p.add_argument("--evals", nargs="*", help="columns (default: every eval)")
    p.add_argument("--exact-km", type=float, default=EXACT_KM)
    p.add_argument(
        "--meta-note",
        action="append",
        help="KEY=VALUE for meta.json (e.g. m-eurosat=...)",
    )
    p.set_defaults(func=step_distances)
    w = sub.add_parser("windows", help="eval-windows file with evals added")
    w.add_argument("--base", default=EVAL_WINDOWS_V1)
    w.add_argument("--geometry", default=EVAL_GEOMETRY_V2B)
    w.add_argument("--add", nargs="+", default=["canada_crops_fine"])
    w.add_argument("--eval-root", default=EVAL_ROOT)
    w.add_argument("--out", default=EVAL_WINDOWS)
    w.set_defaults(func=step_windows)
    m = sub.add_parser("mask-side", help="side-layer copy invalid near eval windows")
    m.add_argument("--side", required=True, help="side layer directory")
    m.add_argument("--dist", required=True, help="the parent set's distances dir")
    m.add_argument("--evals", nargs="+", required=True)
    m.add_argument("--km", type=float, required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(func=step_mask_side)
    for sp in (p, m):
        sp.add_argument("--git-commit", help="record this commit (default: git HEAD)")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
