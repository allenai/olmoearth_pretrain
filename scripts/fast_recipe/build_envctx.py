#!/usr/bin/env python3
r"""Build climate-context row targets (ENVCTX) for fast-recipe compact crop sets (CPU).

Lever #6 of ``research/big_levers.md`` (fast-recipe folder): every training window of
the #705 H5 set comes from an ``osm_sampling`` rslearn window that already stores
``era5_365dhistory``: ERA5-Land daily values of 14 variables over 720 days (one 2.56 km
pixel per window). This script turns each window's series into a fixed climate vector,
z-scores it, and writes it per row of a compact crop set (``fr_c32``, ``fr_c64``,
``fr_c32x2``) into a side directory next to the sets (never inside them)::

    <out>/envctx.npy        (N, D) float16  z-scored climate vector (FEATURES order)
    <out>/valid.npy         (N,) bool       the row's window has a complete ERA5 series
    <out>/koppen.npy        (N, 1) uint8    Koppen-Geiger class 1..30 at the row's
                                            window centre (0: none, e.g. water)
    <out>/koppen_valid.npy  (N,) bool       koppen != 0
    <out>/stats.npz         per-row window index, centre lon/lat (diagnostics only)
    <out>/meta.json         parent build_id, feature table, normalization, counts

Only climate variables are targets (ruling R3 of ``big_levers.md``: no lat/lon target).

Geometry: row ``r`` of a set is H5 sample ``s = index/source_index[r]``; ``--grid``
(``research/eurolu_data/h5_sample_grid.npz``) gives its UTM grid tile ``(epsg, col,
row)``, i.e. the rslearn window ``res_10/EPSG:{epsg}_10_{col}_{row}`` (256 x 256 px at
10 m). The four 128 px sub-tiles of a window (and so every row cut from them) share the
window's ERA5 pixel. The Koppen class is read at the row's own window centre (``x0 =
col*256 + (sub%2)*128 + crop_hw[r,1]``, ``y0 = row*256 + (sub//2)*128 + crop_hw[r,0]``,
centre ``(x0 + crop/2, y0 + crop/2)`` in 10 m pixels of the zone, pixel row = -northing
/ 10; the convention of ``build_osm_landuse.py``).

ERA5 series: ``layers/era5_365dhistory/<14 vars>/data.npy``, ``(14, 720, 1, 1)`` float32
in the order of :data:`ERA5_VARS`, one value per UTC day from the first timestamp of the
layer's ``metadata.json`` (510 days before the window's start, contiguous; checked on a
sample of windows). Accumulated variables (``e``, ``pev``, ``ro``, ``tp``, ``ssr``,
``ssrd``, ``str``) are daily sums (m of water, J m-2); the others daily means. Missing
values are ``-9999`` (ERA5-Land has no data over water: every variable of ~8% of the
windows, coastal and island ones) or non-finite; ``str`` also has blocks of missing days
at the end of some series. A window without the layer, or with any variable missing on
more than half of its days, is invalid (zero vector, ``valid`` False); other missing
days take the window's mean of that variable over the same calendar month (the series
mean if the month has none). The monthly ``era5_10*`` layers (6 of the same variables,
monthly means, also ERA5-Land) are not read: the daily series covers them.

Features (:data:`FEATURES`, 48 values): 24 annual scalars (temperature level, range,
variability, frost and growing degree days, humidity, precipitation amount, seasonality
and frequency, potential and actual evaporation, aridity, runoff, radiation, albedo,
soil moisture level and range, wind) and the 12 calendar-month means (January first) of
2 m temperature and of precipitation. Calendar-month means average every day of that
month in the 720-day series (each month appears once or twice). Each feature is
z-scored with the mean and s.d. over the H5 samples whose window is valid (every set's
rows are a uniform subset of those samples, so the same statistics serve all sets) and
clipped to +-5.

Koppen-Geiger: Beck et al. (2023), 1991-2020, 1 km (``koppen_geiger_0p00833333.tif``;
CC BY 4.0; figshare 10.6084/m9.figshare.21789074.v2), nearest pixel.

Usage (the repo venv has numpy, pyproj and rasterio; nothing from the repo is
imported)::

    build_envctx.py --set fr_c32=<parent dir>:<out dir> [--set ...] \
        --grid h5_sample_grid.npz --koppen koppen_geiger_0p00833333.tif \
        --window-cache <dir>/era5_windows.npz [--procs 16 --threads 12]

``--window-cache``: the per-window feature table (read once, ~285k windows); reused if
it exists, so building another set later reads no ERA5 file. A table built with
``--limit-windows k`` (a test run: every window past the first k is invalid) is saved
as ``<cache>.limit<k>.npz`` instead (:func:`window_cache_path`), and a table is reused
only by a run with the same limit (:func:`load_window_cache`), so a full build never
reads a test run's table.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from typing import Any

import numpy as np

FORMAT_VERSION = 1
LAYER = "envctx"
KOPPEN = "koppen"
WINDOWS_ROOT = "/weka/dfive-default/helios/dataset_creation/osm_sampling/windows/res_10"
ERA5_LAYER = "era5_365dhistory"
ERA5_VARS = (
    "d2m",
    "e",
    "pev",
    "ro",
    "sp",
    "ssr",
    "ssrd",
    "str",
    "swvl1",
    "swvl2",
    "t2m",
    "tp",
    "u10",
    "v10",
)
ERA5_DIR = "_".join(ERA5_VARS)
NUM_DAYS = 720
V = {name: i for i, name in enumerate(ERA5_VARS)}
MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
KELVIN = 273.15
# A month's albedo counts toward albedo_max_month only with this much sunlight.
ALBEDO_MIN_SSRD_MJ = 2.0
CLIP = 5.0
# ERA5-Land's no-data value in these layers.
FILL_VALUE = -9999.0
# A window is invalid if a variable is missing on more than this share of its days.
MAX_MISSING_FRAC = 0.5
# (name, unit / definition); the 12-month blocks are appended below.
SCALARS: list[tuple[str, str]] = [
    (
        "t2m_mean",
        "degC: mean of the 12 calendar-month means of daily-mean 2 m temperature",
    ),
    ("t2m_range", "K: warmest minus coldest calendar-month mean t2m"),
    (
        "t2m_daily_sd",
        "K: s.d. of daily t2m about its calendar-month mean (weather variability)",
    ),
    ("frost_day_frac", "share of days with daily-mean t2m < 0 degC"),
    ("gdd5", "1000 degC day / yr: growing degree days of daily-mean t2m above 5 degC"),
    ("d2m_mean", "degC: mean 2 m dewpoint"),
    ("dewpoint_depression", "K: mean of t2m - d2m (air dryness)"),
    ("tp_annual_log", "log1p(mm / yr): precipitation"),
    (
        "tp_seasonality_cv",
        "s.d. / mean of the 12 calendar-month mean precipitation rates",
    ),
    ("wet_day_frac", "share of days with precipitation >= 1 mm"),
    ("pev_annual_log", "log1p(mm / yr) of max(-pev, 0): potential evaporation"),
    ("e_annual_log", "log1p(mm / yr) of max(-e, 0): actual evaporation"),
    ("aridity_log", "log((P + 10) / (PET + 10)), P and PET in mm / yr"),
    ("ro_annual_log", "log1p(mm / yr) of max(ro, 0): runoff"),
    ("ssrd_mean", "MJ m-2 day-1: downward surface solar radiation"),
    ("ssrd_range", "MJ m-2 day-1: max minus min calendar-month mean ssrd"),
    ("str_mean", "MJ m-2 day-1: net surface thermal radiation"),
    ("albedo_mean", "1 - sum(ssr) / sum(ssrd) over the series"),
    (
        "albedo_max_month",
        f"max over calendar months with mean ssrd >= {ALBEDO_MIN_SSRD_MJ} MJ m-2 day-1 "
        "of 1 - ssr / ssrd (snow season); albedo_mean if no month qualifies",
    ),
    ("swvl1_mean", "m3 m-3: volumetric soil water, layer 1 (0-7 cm)"),
    ("swvl1_range", "m3 m-3: max minus min calendar-month mean swvl1"),
    ("swvl2_mean", "m3 m-3: volumetric soil water, layer 2 (7-28 cm)"),
    ("swvl2_range", "m3 m-3: max minus min calendar-month mean swvl2"),
    ("wind_mean", "m / s: mean of |daily-mean (u10, v10)|"),
]
FEATURES: list[tuple[str, str]] = [
    *SCALARS,
    *((f"t2m_{m}", f"degC: calendar-month mean t2m, {m}") for m in MONTHS),
    *(
        (f"tp_{m}", f"log1p(mm / day): calendar-month mean precipitation, {m}")
        for m in MONTHS
    ),
]
FEATURE_NAMES = [n for n, _ in FEATURES]
D = len(FEATURES)
# Window status codes of the cache.
OK, NO_LAYER, NO_DATA, BAD_SHAPE, BAD_TIMESTAMP, READ_ERROR = range(6)
STATUS_NAMES = [
    "ok",
    "no_era5_layer",
    "no_data",
    "bad_shape",
    "bad_timestamp",
    "read_error",
]
KOPPEN_CLASSES = (
    "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc", "Cwa", "Cwb",
    "Cwc", "Cfa", "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd",
    "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF",
)  # fmt: skip
TS_RE = re.compile(r"\"timestamps\"\s*:\s*\"?\[\s*\[\s*['\"](\d{4}-\d\d-\d\d)T00:00:00")
EPOCH = np.datetime64("1970-01-01", "D")


# --------------------------------------------------------------------------- features


def window_features(x: np.ndarray, month: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The :data:`FEATURES` vectors and calendar-month means of a batch of windows.

    Args:
        x: ``[n, 14, T]`` daily values (float64) in :data:`ERA5_VARS` order.
        month: ``[n, T]`` calendar month (0-11) of each day.

    Returns:
        ``[n, D]`` raw (unnormalized) features and ``[n, 14, 12]`` calendar-month means.
    """
    n, _, t = x.shape
    onehot = (month[:, :, None] == np.arange(12)).astype(np.float64)  # [n, T, 12]
    count = onehot.sum(1)  # [n, 12]
    if (count == 0).any():
        raise ValueError("a calendar month has no day in the series")
    mon = np.einsum("nvt,ntm->nvm", x, onehot) / count[:, None, :]  # [n, 14, 12]
    t2m, d2m, tp = x[:, V["t2m"]], x[:, V["d2m"]], x[:, V["tp"]]
    mt2m, mtp = mon[:, V["t2m"]], mon[:, V["tp"]]
    clim_t2m = np.take_along_axis(mt2m, month, axis=1)  # [n, T]
    days_per_year = 365.25
    p_mm = tp.mean(1) * 1000 * days_per_year
    pet_mm = np.maximum(-x[:, V["pev"]].mean(1), 0) * 1000 * days_per_year
    e_mm = np.maximum(-x[:, V["e"]].mean(1), 0) * 1000 * days_per_year
    ro_mm = np.maximum(x[:, V["ro"]].mean(1), 0) * 1000 * days_per_year
    ssr, ssrd = x[:, V["ssr"]], x[:, V["ssrd"]]
    mssr, mssrd = mon[:, V["ssr"]], mon[:, V["ssrd"]]
    albedo = 1 - ssr.sum(1) / np.maximum(ssrd.sum(1), 1.0)
    lit = mssrd >= ALBEDO_MIN_SSRD_MJ * 1e6
    month_albedo = np.where(lit, 1 - mssr / np.maximum(mssrd, 1.0), -np.inf)
    albedo_max = np.where(lit.any(1), month_albedo.max(1), albedo)
    mtp_mm = np.maximum(mtp, 0) * 1000
    tp_mean_rate = mtp_mm.mean(1)
    wind = np.hypot(x[:, V["u10"]], x[:, V["v10"]]).mean(1)

    def mrange(name: str) -> np.ndarray:
        m = mon[:, V[name]]
        return m.max(1) - m.min(1)

    scalars = {
        "t2m_mean": mt2m.mean(1) - KELVIN,
        "t2m_range": mrange("t2m"),
        "t2m_daily_sd": (t2m - clim_t2m).std(1),
        "frost_day_frac": (t2m < KELVIN).mean(1),
        "gdd5": np.maximum(t2m - KELVIN - 5, 0).mean(1) * days_per_year / 1000,
        "d2m_mean": d2m.mean(1) - KELVIN,
        "dewpoint_depression": (t2m - d2m).mean(1),
        "tp_annual_log": np.log1p(np.maximum(p_mm, 0)),
        "tp_seasonality_cv": mtp_mm.std(1) / np.maximum(tp_mean_rate, 0.01),
        "wet_day_frac": (tp * 1000 >= 1.0).mean(1),
        "pev_annual_log": np.log1p(pet_mm),
        "e_annual_log": np.log1p(e_mm),
        "aridity_log": np.log((np.maximum(p_mm, 0) + 10) / (pet_mm + 10)),
        "ro_annual_log": np.log1p(ro_mm),
        "ssrd_mean": ssrd.mean(1) / 1e6,
        "ssrd_range": mrange("ssrd") / 1e6,
        "str_mean": x[:, V["str"]].mean(1) / 1e6,
        "albedo_mean": albedo,
        "albedo_max_month": albedo_max,
        "swvl1_mean": x[:, V["swvl1"]].mean(1),
        "swvl1_range": mrange("swvl1"),
        "swvl2_mean": x[:, V["swvl2"]].mean(1),
        "swvl2_range": mrange("swvl2"),
        "wind_mean": wind,
    }
    assert list(scalars) == [s for s, _ in SCALARS]
    feats = np.concatenate(
        [
            np.stack(list(scalars.values()), axis=1),
            mt2m - KELVIN,
            np.log1p(mtp_mm),
        ],
        axis=1,
    )
    assert feats.shape == (n, D)
    return feats, mon


def months_of(first_day: np.ndarray, num_days: int = NUM_DAYS) -> np.ndarray:
    """``[n, num_days]`` calendar month (0-11) of each day from each first day."""
    days = (first_day[:, None] + np.arange(num_days)[None, :]).astype("datetime64[D]")
    return (days.astype("datetime64[M]").astype(np.int64) % 12).astype(np.int64)


# --------------------------------------------------------------------------- reading


def era5_dir(epsg: int, col: int, row: int, root: str) -> str:
    """The ``era5_365dhistory`` band directory of a window."""
    return os.path.join(
        root, f"EPSG:{epsg}_10_{col}_{row}", "layers", ERA5_LAYER, ERA5_DIR
    )


def read_window(args: tuple[int, int, int, str]) -> tuple[int, np.ndarray | None, int]:
    """``(status, (14, 720) float32 or None, first day since 1970)`` of one window."""
    epsg, col, row, root = args
    path = era5_dir(epsg, col, row, root)
    try:
        data = np.load(os.path.join(path, "data.npy"))
        with open(os.path.join(path, "metadata.json"), "rb") as f:
            head = f.read(2048).decode("utf-8", "replace")
    except FileNotFoundError:
        return NO_LAYER, None, 0
    except Exception:  # noqa: BLE001 - recorded as the window's status
        return READ_ERROR, None, 0
    if data.shape != (len(ERA5_VARS), NUM_DAYS, 1, 1):
        return BAD_SHAPE, None, 0
    m = TS_RE.search(head)
    if m is None:
        return BAD_TIMESTAMP, None, 0
    first = int((np.datetime64(m.group(1), "D") - EPOCH).astype(np.int64))
    x = data[:, :, 0, 0].astype(np.float64)
    x[~np.isfinite(x) | (x == FILL_VALUE)] = np.nan
    if (np.isnan(x).mean(1) > MAX_MISSING_FRAC).any():
        return NO_DATA, None, first
    return OK, x, first


def fill_gaps(x: np.ndarray, month: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Missing (NaN) days of ``[n, 14, T]`` series: the same calendar month's mean.

    The series mean where that month has no valid day. Returns the filled series and
    ``[n]`` the number of filled values per window.
    """
    miss = np.isnan(x)
    if not miss.any():
        return x, np.zeros(len(x), np.int64)
    onehot = (month[:, :, None] == np.arange(12)).astype(np.float64)  # [n, T, 12]
    ok = (~miss).astype(np.float64)
    total = np.einsum("nvt,ntm->nvm", np.where(miss, 0.0, x), onehot)
    count = np.einsum("nvt,ntm->nvm", ok, onehot)
    series_mean = np.nansum(x, 2) / np.maximum(ok.sum(2), 1)  # [n, 14]
    mmean = np.where(count > 0, total / np.maximum(count, 1), series_mean[..., None])
    fill = np.take_along_axis(
        mmean, np.broadcast_to(month[:, None, :], x.shape), axis=2
    )
    return np.where(miss, fill, x), miss.sum((1, 2))


def window_chunk(args: tuple[np.ndarray, str, int]) -> dict[str, np.ndarray]:
    """Read and featurize a chunk of windows (``[k, 3]`` epsg/col/row) in threads."""
    keys, root, threads = args
    k = len(keys)
    status = np.zeros(k, np.int8)
    first = np.zeros(k, np.int64)
    filled = np.zeros(k, np.int32)
    feats = np.full((k, D), np.nan, np.float32)
    monthly = np.full((k, len(ERA5_VARS), 12), np.nan, np.float32)
    with ThreadPoolExecutor(threads) as pool:
        results = list(
            pool.map(read_window, [(int(e), int(c), int(r), root) for e, c, r in keys])
        )
    ok = []
    series = []
    for i, (s, x, f) in enumerate(results):
        status[i], first[i] = s, f
        if s == OK:
            ok.append(i)
            series.append(x)
    if ok:
        idx = np.array(ok)
        month = months_of(first[idx])
        x, filled[idx] = fill_gaps(np.stack(series), month)
        f, mon = window_features(x, month)
        feats[idx] = f.astype(np.float32)
        monthly[idx] = mon.astype(np.float32)
    return dict(status=status, first=first, filled=filled, feats=feats, monthly=monthly)


def check_timestamps(keys: np.ndarray, first: np.ndarray, root: str) -> dict[str, Any]:
    """Full ``metadata.json`` timestamps of some windows: daily, contiguous, from first."""
    bad = []
    for (e, c, r), f in zip(keys, first):
        path = os.path.join(era5_dir(int(e), int(c), int(r), root), "metadata.json")
        with open(path) as fh:
            ts = json.load(fh)["timestamps"]
        if isinstance(ts, str):
            import ast

            ts = ast.literal_eval(ts)
        starts = np.array([np.datetime64(a[0][:10], "D") for a in ts])
        want = np.datetime64(int(f), "D") + np.arange(NUM_DAYS)
        if len(starts) != NUM_DAYS or not (starts == want).all():
            bad.append(f"EPSG:{e}_10_{c}_{r}")
    return {"windows_checked": int(len(keys)), "not_daily_from_first": bad}


def build_window_table(
    keys: np.ndarray, root: str, procs: int, threads: int, chunk: int
) -> dict[str, np.ndarray]:
    """Status, first day, features and monthly means of every window in ``keys``."""
    n = len(keys)
    out = dict(
        status=np.zeros(n, np.int8),
        first=np.zeros(n, np.int64),
        filled=np.zeros(n, np.int32),
        feats=np.full((n, D), np.nan, np.float32),
        monthly=np.full((n, len(ERA5_VARS), 12), np.nan, np.float32),
    )
    starts = list(range(0, n, chunk))
    t0 = time.time()
    done = 0
    with get_context("fork").Pool(procs) as pool:
        jobs = ((keys[s : s + chunk], root, threads) for s in starts)
        for s, res in zip(starts, pool.imap(window_chunk, jobs)):
            for name, arr in res.items():
                out[name][s : s + len(arr)] = arr
            done += len(res["status"])
            if (s // chunk) % 50 == 0:
                rate = done / max(time.time() - t0, 1e-9)
                print(
                    f"windows {done}/{n} ({rate:.0f}/s, eta {(n - done) / rate:.0f}s)",
                    flush=True,
                )
    return out


# --------------------------------------------------------------------------- rows


def row_centres(
    set_dir: str, grid: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Per row: H5 sample index, window-centre lon and lat; and the crop size."""
    from pyproj import Transformer

    meta = json.load(open(os.path.join(set_dir, "meta.json")))
    crop = int(meta["crop_px"])
    si = np.load(os.path.join(set_dir, "index", "source_index.npy")).astype(np.int64)
    hw = np.load(os.path.join(set_dir, "index", "crop_hw.npy")).astype(np.int64)
    if len(si) != int(meta["num_rows"]):
        raise ValueError(
            f"{set_dir}: {len(si)} index rows, meta says {meta['num_rows']}"
        )
    epsg = grid["epsg"][si].astype(np.int64)
    sub = grid["sub"][si].astype(np.int64)
    x0 = grid["col"][si].astype(np.int64) * 256 + (sub % 2) * 128 + hw[:, 1]
    y0 = grid["row"][si].astype(np.int64) * 256 + (sub // 2) * 128 + hw[:, 0]
    lon = np.zeros(len(si))
    lat = np.zeros(len(si))
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{e}", "EPSG:4326", always_xy=True)
        lon[m], lat[m] = tr.transform(
            (x0[m] + crop / 2) * 10.0, -(y0[m] + crop / 2) * 10.0
        )
    stored = np.load(os.path.join(set_dir, "index", "latlon.npy")).astype(np.float64)
    off = np.hypot(stored[:, 0] - lat, (stored[:, 1] - lon) * np.cos(np.radians(lat)))
    if float(off.max()) > 0.025:
        raise ValueError(
            f"{set_dir}: a window centre is {off.max():.4f} deg from its latlon"
        )
    return si, lon, lat, crop


def koppen_at(path: str, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Nearest-pixel Koppen-Geiger class of a global EPSG:4326 raster (0: none)."""
    import rasterio

    with rasterio.open(path) as ds:
        if ds.crs.to_epsg() != 4326:
            raise ValueError(f"{path}: CRS {ds.crs}, expected EPSG:4326")
        band = ds.read(1)
        tr = ds.transform
    col = np.floor((lon - tr.c) / tr.a).astype(np.int64)
    row = np.floor((lat - tr.f) / tr.e).astype(np.int64)
    inside = (col >= 0) & (col < band.shape[1]) & (row >= 0) & (row < band.shape[0])
    out = np.zeros(len(lon), np.uint8)
    out[inside] = band[row[inside], col[inside]]
    out[out > len(KOPPEN_CLASSES)] = 0
    return out


def git_commit() -> str:
    """The builder's repo commit, read from ``.git`` (or 'unknown')."""
    try:
        git = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", ".git"
        )
        with open(os.path.join(git, "HEAD")) as f:
            head = f.read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        path = os.path.join(git, ref)
        if os.path.exists(path):
            with open(path) as f:
                return f.read().strip()
        with open(os.path.join(git, "packed-refs")) as f:
            for line in f:
                if line.strip().endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return "unknown"


def normalization(
    table: dict[str, np.ndarray], sample_window: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-feature mean and s.d. over the H5 samples whose window is valid."""
    weight = np.bincount(sample_window, minlength=len(table["status"])).astype(
        np.float64
    )
    ok = table["status"] == OK
    w = weight * ok
    f = np.where(ok[:, None], table["feats"].astype(np.float64), 0.0)
    total = w.sum()
    mean = (f * w[:, None]).sum(0) / total
    var = (((f - mean) ** 2) * w[:, None]).sum(0) / total
    return mean, np.sqrt(np.maximum(var, 1e-12)), int(total)


def window_cache_path(path: str, limit_windows: int) -> str:
    """The window table's path: ``path``, or ``<path stem>.limit<k>.npz`` for a test run."""
    if not limit_windows:
        return path
    stem = path[: -len(".npz")] if path.endswith(".npz") else path
    return f"{stem}.limit{limit_windows}.npz"


def load_window_cache(
    path: str, keys: np.ndarray, limit_windows: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    """A saved window table (its arrays and info) if ``path`` exists, else None.

    Refused (SystemExit) if it was built for other windows or features, or with
    another ``--limit-windows`` than this run's (a test table marks every window past
    its limit invalid: a full build would write zero targets for those rows).
    """
    if not os.path.exists(path):
        return None
    cache = dict(np.load(path))
    if not np.array_equal(cache["keys"], keys) or list(cache["feature_names"]) != list(
        FEATURE_NAMES
    ):
        raise SystemExit(f"{path} was built for other windows or features")
    info = json.loads(str(cache["info"]))
    built_limit = int(info.get("limit_windows") or 0)
    if built_limit != limit_windows:
        raise SystemExit(
            f"{path} was built with --limit-windows {built_limit}, this run has "
            f"{limit_windows}: delete it or give another --window-cache"
        )
    table = {k: cache[k] for k in ("status", "first", "filled", "feats", "monthly")}
    return table, info


def main() -> None:
    """Read the windows (or the cache), then write each set's row layers."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--set", action="append", required=True, help="name=<parent dir>:<out dir>"
    )
    p.add_argument(
        "--grid", required=True, help="research/eurolu_data/h5_sample_grid.npz"
    )
    p.add_argument("--windows-root", default=WINDOWS_ROOT)
    p.add_argument("--window-cache", required=True, help="per-window table (.npz)")
    p.add_argument("--koppen", default=None, help="Koppen-Geiger GeoTIFF (EPSG:4326)")
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--check-timestamps", type=int, default=300)
    p.add_argument(
        "--limit-windows", type=int, default=0, help="testing: first k windows"
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    specs = {}
    for s in a.set:
        name, dirs = s.split("=", 1)
        parent, out = dirs.split(":", 1)
        if os.path.exists(out) and os.listdir(out) and not a.dry_run:
            raise SystemExit(f"{out} exists and is not empty")
        specs[name] = (os.path.abspath(parent), os.path.abspath(out))
    grid = dict(np.load(a.grid))
    sample_keys = np.stack([grid["epsg"], grid["col"], grid["row"]], 1).astype(np.int64)
    keys, sample_window = np.unique(sample_keys, axis=0, return_inverse=True)
    sample_window = sample_window.reshape(-1)
    print(f"{len(sample_keys)} H5 samples in {len(keys)} windows", flush=True)

    a.window_cache = window_cache_path(a.window_cache, a.limit_windows)
    cached = load_window_cache(a.window_cache, keys, a.limit_windows)
    if cached is not None:
        table, cache_info = cached
        print(f"window table from {a.window_cache}", flush=True)
    else:
        todo = keys if not a.limit_windows else keys[: a.limit_windows]
        table = build_window_table(todo, a.windows_root, a.procs, a.threads, a.chunk)
        if a.limit_windows:
            n = len(keys)
            pad = dict(
                status=np.full(n, READ_ERROR, np.int8),
                first=np.zeros(n, np.int64),
                filled=np.zeros(n, np.int32),
                feats=np.full((n, D), np.nan, np.float32),
                monthly=np.full((n, len(ERA5_VARS), 12), np.nan, np.float32),
            )
            for k, v in table.items():
                pad[k][: len(v)] = v
            table = pad
        ok = np.flatnonzero(table["status"] == OK)
        rng = np.random.default_rng(0)
        pick = rng.choice(ok, size=min(a.check_timestamps, len(ok)), replace=False)
        ts_check = check_timestamps(keys[pick], table["first"][pick], a.windows_root)
        counts = {STATUS_NAMES[s]: int((table["status"] == s).sum()) for s in range(6)}
        cache_info = {
            "windows": int(len(keys)),
            "status_counts": counts,
            "ok_windows_with_filled_days": int((table["filled"] > 0).sum()),
            "filled_values_max": int(table["filled"].max()),
            "timestamp_check": ts_check,
            "windows_root": a.windows_root,
            "seconds": round(time.time() - t0, 1),
            "date_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "limit_windows": a.limit_windows,
            "git_commit": git_commit(),
        }
        print(json.dumps(cache_info, indent=1), flush=True)
        if not a.dry_run:
            os.makedirs(os.path.dirname(os.path.abspath(a.window_cache)), exist_ok=True)
            tmp = a.window_cache + f".tmp-{uuid.uuid4().hex[:8]}.npz"
            np.savez(
                tmp,
                keys=keys,
                feature_names=np.array(FEATURE_NAMES),
                era5_vars=np.array(ERA5_VARS),
                info=np.array(json.dumps(cache_info)),
                **table,
            )
            os.replace(tmp, a.window_cache)

    mean, std, num_samples = normalization(table, sample_window)
    window_ok = table["status"] == OK
    z_windows = np.clip((table["feats"] - mean) / std, -CLIP, CLIP)
    z_windows = np.where(window_ok[:, None], z_windows, 0.0).astype(np.float16)
    feature_stats = []
    for j, (name, desc) in enumerate(FEATURES):
        f = table["feats"][window_ok, j]
        feature_stats.append(
            {
                "name": name,
                "definition": desc,
                "mean": float(mean[j]),
                "std": float(std[j]),
                "window_p01": float(np.percentile(f, 1)),
                "window_p50": float(np.percentile(f, 50)),
                "window_p99": float(np.percentile(f, 99)),
                "clipped_frac": float((np.abs((f - mean[j]) / std[j]) > CLIP).mean()),
            }
        )
    for name, (parent, out) in specs.items():
        pmeta = json.load(open(os.path.join(parent, "meta.json")))
        si, lon, lat, crop = row_centres(parent, grid)
        win = sample_window[si]
        valid = window_ok[win]
        layer = z_windows[win]
        meta: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "layer": LAYER,
            "build_id": uuid.uuid4().hex,
            "parent_dir": parent,
            "parent_build_id": pmeta["build_id"],
            "num_rows": int(len(si)),
            "crop_px": crop,
            "row_layers": {
                LAYER: {
                    "file": f"{LAYER}.npy",
                    "valid_file": "valid.npy",
                    "shape": list(layer.shape),
                    "dtype": "float16",
                    "layout": "(row, feature): z-scored, clipped to +-5, 0 where invalid",
                },
            },
            "features": feature_stats,
            "normalization": {
                "rule": "z = clip((x - mean) / std, -5, 5); mean and std over the H5 "
                "samples (all 1,139,100 of the #705 set) whose window is valid",
                "samples": num_samples,
            },
            "era5": {
                "source": f"{a.windows_root}/<window>/layers/{ERA5_LAYER}/{ERA5_DIR}/data.npy",
                "product": "ERA5-Land daily (rslearn era5land_v1 items), 720 days per window",
                "variables": list(ERA5_VARS),
                "window_table": os.path.abspath(a.window_cache),
                "window_table_info": cache_info,
            },
            "valid_rule": "False if the row's rslearn window has no era5_365dhistory layer, "
            "a malformed one, or a variable missing (-9999 or non-finite) on more than "
            "half of its 720 days (ERA5-Land has no data over water); other missing days "
            "take the window's same-calendar-month mean of that variable",
            "valid_counts": {
                "valid": int(valid.sum()),
                "invalid": int((~valid).sum()),
                **{
                    f"window_{STATUS_NAMES[s]}": int((table["status"][win] == s).sum())
                    for s in range(1, 6)
                },
            },
            "leakage": "no mask: climate variables only (rulings R2/R3 of big_levers.md; "
            "Josiah allowed climate-map targets on 2026-12-26); no lat/lon target",
        }
        kop = None
        if a.koppen:
            kop = koppen_at(a.koppen, lon, lat)
            kvalid = kop > 0
            meta["row_layers"][KOPPEN] = {
                "file": f"{KOPPEN}.npy",
                "valid_file": f"{KOPPEN}_valid.npy",
                "shape": [len(si), 1],
                "dtype": "uint8",
                "layout": "(row, 1): class 1..30 (classes[k - 1]); 0 none (water / outside)",
            }
            meta["koppen"] = {
                "source": os.path.abspath(a.koppen),
                "product": "Beck et al. (2023) Koppen-Geiger 1991-2020, 1 km (0.00833 deg)",
                "licence": "CC BY 4.0",
                "doi": "10.6084/m9.figshare.21789074.v2 (paper: Sci. Data 10, 724)",
                "sampling": "nearest pixel at the row's window centre",
                "classes": list(KOPPEN_CLASSES),
                "valid": int(kvalid.sum()),
                "class_counts": {
                    c: int((kop == k + 1).sum()) for k, c in enumerate(KOPPEN_CLASSES)
                },
            }
        meta["builder"] = {
            "script": "scripts/fast_recipe/build_envctx.py",
            "git_commit": git_commit(),
            "argv": sys.argv,
            "grid": os.path.abspath(a.grid),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "date_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"{name}: {json.dumps(meta['valid_counts'])}", flush=True)
        if a.dry_run:
            continue
        os.makedirs(out, exist_ok=True)
        tmp = os.path.join(out, f".tmp-{uuid.uuid4().hex[:8]}")
        os.makedirs(tmp)
        np.save(os.path.join(tmp, f"{LAYER}.npy"), layer)
        np.save(os.path.join(tmp, "valid.npy"), valid)
        extra = {}
        if kop is not None:
            np.save(os.path.join(tmp, f"{KOPPEN}.npy"), kop[:, None])
            np.save(os.path.join(tmp, f"{KOPPEN}_valid.npy"), kop > 0)
            extra["koppen"] = kop
        np.savez(
            os.path.join(tmp, "stats.npz"),
            window=win.astype(np.int32),
            sample=si.astype(np.int32),
            lon=lon.astype(np.float32),
            lat=lat.astype(np.float32),
            build_id=np.array(meta["build_id"]),
            **extra,
        )
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        for fname in os.listdir(tmp):
            os.replace(os.path.join(tmp, fname), os.path.join(out, fname))
        shutil.rmtree(tmp)
        print(f"{name}: wrote {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
