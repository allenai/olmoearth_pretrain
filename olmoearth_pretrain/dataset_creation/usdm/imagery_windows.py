"""USDM eval with imagery: one-class cell-weeks as 10 m windows at the cell centre.

The ``evalu`` group of the USDM dataset holds one 0.1 deg window per (cell,
anchor) with the ERA5 series alone, and its label is the cell's area-averaged
severity. A 320 m window cannot carry an average over 9 km: where two drought
polygons cross the cell, the window lies in one of them and the label describes
neither. This script therefore keeps only the cell-weeks where every sub-cell
of the ERA5 cell has the same USDM class, both on the anchor map and on the map
``LAG_WEEKS`` weeks earlier. The label (``dpast26``, the class change over those
weeks) is then the same whole number for the window and for the cell, so the
imagery arms and the ERA5 arm answer the same question.

Sampling (the seven-class design of the USDM design study):

* anchors on or after ``--first-anchor`` (Sentinel era), same cell splits and
  water-year splits as the ERA5-only dataset;
* the change over ``LAG_WEEKS`` weeks, clipped to +-3, gives seven classes
  (<= -3, -2, -1, 0, +1, +2, >= +3), each 1/7 of every split;
* the unchanged class has the same severity mix in every split
  (``UNCHANGED_SEVERITY_MIX``: half drought-free, 1/8 each at D0 to D3);
* a cell gives at most one sample per class, and two samples of the same cell
  are at least ``LAG_WEEKS`` weeks apart;
* within those rules, each class is spread over US states: the samples are
  chosen in one exact assignment per split (a small integer program) that
  minimises the samples above an even share per (class, state). A class-by-
  class draw can leave test short; the joint assignment does not.
* if ``--per-class`` cannot be met, every class of that split is cut to the
  largest size that can.

Each sample is written as a ``WINDOW_PX`` x ``WINDOW_PX`` px rslearn window at
10 m on the cell centre, with:

* ``era5_daily``: the ``(14, 448, 1, 1)`` ERA5 series, stored as one pixel
  covering the window (``spatial_size`` [1, 1]), copied from the tables the
  ERA5-only dataset was built from;
* ``label``: a point at the window centre with every target, plus
  ``change_class`` (the seven-class label as text, ``"-3"`` to ``"+3"``) for
  rslearn's ``ClassificationTask``;
* ``sentinel2`` / ``sentinel1``: empty here; ``fetch_imagery.sh`` fills them
  with rslearn (``prepare`` then ``materialize``), as configured in
  ``imagery_dataset.json``: up to 12 mosaics of 30 days from Planetary
  Computer, most recent first, kept as soon as one period holds an image.

A window's time range is its imagery period (``max_matches`` x
``period_duration`` of the Sentinel layers, before the anchor). The ERA5 series
ends on the same day, so no input sees anything after the anchor.

Outputs under ``--out``: ``config.json`` (a copy of ``imagery_dataset.json``),
the ``eval`` windows, ``meta/windows_eval.parquet``, ``meta/label_stats.json``
and the per-map one-class grid (``meta/usdm_uniform.npy`` +
``meta/usdm_uniform_dates.npy``). ``--dry-run`` stops after the draw and only
logs its summary (the one-class grid is still cached under ``--out``).

Usage::

    python -m olmoearth_pretrain.dataset_creation.usdm.imagery_windows --out DIR
    bash olmoearth_pretrain/dataset_creation/usdm/fetch_imagery.sh prepare DIR
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from rslearn.dataset import Dataset, Window
from rslearn.utils.feature import Feature
from rslearn.utils.geometry import WGS84_PROJECTION, Projection, STGeometry
from rslearn.utils.get_utm_ups_crs import get_utm_ups_projection
from rslearn.utils.raster_array import RasterArray, RasterMetadata
from rslearn.utils.raster_format import NumpyRasterFormat
from rslearn.utils.vector_format import GeojsonCoordinateMode, GeojsonVectorFormat
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from shapely.geometry import Point
from upath import UPath

from .common import (
    DEFAULT_ROOT,
    EPOCH,
    EPOCH_DATE,
    ERA5_LAYER,
    ERA5L_BANDS,
    LABEL_LAYER,
    NODATA,
    WINDOW_DAYS,
)
from .rasterize import _init_worker, conus_inside, uniform_map
from .write_windows import CLASS_TARGETS, NUMERIC_TARGETS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATASET_CONFIG = Path(__file__).with_name("imagery_dataset.json")
GROUP = "eval"
WINDOW_PX = 32
RESOLUTION = 10.0
LAG_WEEKS = 26
HEADLINE_TARGET = f"dpast{LAG_WEEKS}"
FIRST_ANCHOR = "2018-01-01"
# Classes of the draw: the class change over LAG_WEEKS, clipped to +-CLASS_CLIP.
CLASS_CLIP = 3
CLASSES = tuple(range(-CLASS_CLIP, CLASS_CLIP + 1))
# Samples per class and split (7 x 142 = 994 per split), and the smaller
# subsets tagged inside the draw.
PER_CLASS = 142
NESTED_SIZES = (750, 500)
# Fewest days between two samples of the same cell.
MIN_GAP_DAYS = 7 * LAG_WEEKS
# Unchanged class: share of each severity at the anchor (0 = none, 1 = D0 ..
# 5 = D4), the same in every split. Without it, unchanged samples are mostly
# drought-free in train and validation but mostly in drought in test (2022).
UNCHANGED_SEVERITY_MIX = (0.5, 0.125, 0.125, 0.125, 0.125, 0.0)
# Candidates kept per (cell, class, severity), at random, before the assignment:
# bounds the size of the integer program.
MAX_PER_STRATUM = 8
SOLVER_SECONDS = 900


def uniform_cells(
    root: Path, first_day: int, workers: int
) -> tuple[np.ndarray, np.ndarray]:
    """Which cells hold a single USDM class, for every weekly map from a date on.

    Args:
        root: ERA5-only USDM dataset root (holds the downloaded maps).
        first_day: Earliest map date needed (days since 1970-01-01).
        workers: Processes.

    Returns:
        ``(map dates [n_maps], one-class flags [n_maps, GRID_ROWS, GRID_COLS])``.
    """
    raw = root / "raw"
    status = pd.read_csv(raw / "download_status.csv")
    status = status[status["status"].isin(["ok", "cached"])].sort_values("date")
    dates = [date.fromisoformat(d) for d in status["date"]]
    dates = [d for d in dates if (d - EPOCH_DATE).days >= first_day]
    paths = [str(raw / "maps" / f"USDM_{d:%Y%m%d}_M.zip") for d in dates]
    inside_fine = conus_inside(raw / "cb_2018_us_state_20m.zip")
    flags = []
    with multiprocessing.get_context("spawn").Pool(
        workers, initializer=_init_worker, initargs=(inside_fine,)
    ) as pool:
        for k, flag in enumerate(pool.imap(uniform_map, paths, chunksize=4), start=1):
            flags.append(flag)
            if k % 100 == 0:
                logger.info("[%d/%d maps]", k, len(paths))
    days = np.array([(d - EPOCH_DATE).days for d in dates])
    return days, np.stack(flags)


def one_class_rows(
    candidates: pd.DataFrame, cells: pd.DataFrame, days: np.ndarray, uniform: np.ndarray
) -> np.ndarray:
    """Candidates whose cell holds one class at the anchor and ``LAG_WEEKS`` before.

    Args:
        candidates: Candidate rows (``cell_id``, ``anchor``).
        cells: Cell table (``cell_id``, ``row``, ``col``).
        days: Map dates of ``uniform``.
        uniform: Output of :func:`uniform_cells`.

    Returns:
        Bool flag per candidate row.
    """
    map_index = pd.Series(np.arange(len(days)), index=days)
    grid = cells.set_index("cell_id")[["row", "col"]]
    rows = grid["row"].reindex(candidates["cell_id"]).to_numpy()
    cols = grid["col"].reindex(candidates["cell_id"]).to_numpy()
    now = map_index.reindex(candidates["anchor"]).to_numpy()
    past = map_index.reindex(candidates["anchor"] - 7 * LAG_WEEKS).to_numpy()
    known = np.isfinite(now) & np.isfinite(past)
    keep = np.zeros(len(candidates), bool)
    k_now, k_past = now[known].astype(int), past[known].astype(int)
    keep[known] = (
        uniform[k_now, rows[known], cols[known]]
        & uniform[k_past, rows[known], cols[known]]
    )
    return keep


def us_states(cells: pd.DataFrame, states_zip: Path) -> pd.Series:
    """US state of every cell centre (the nearest state for coastal cells).

    Args:
        cells: Cell table (``cell_id``, ``lon``, ``lat``).
        states_zip: Census state boundary archive.

    Returns:
        State code (``STUSPS``) indexed by ``cell_id``.
    """
    points = gpd.GeoDataFrame(
        cells[["cell_id"]],
        geometry=gpd.points_from_xy(cells["lon"], cells["lat"]),
        crs="EPSG:4326",
    ).to_crs(5070)
    states = gpd.read_file(f"zip://{states_zip}")[["STUSPS", "geometry"]].to_crs(5070)
    joined = gpd.sjoin_nearest(points, states, how="left")
    return joined.drop_duplicates("cell_id").set_index("cell_id")["STUSPS"]


def change_class(delta: pd.Series) -> pd.Series:
    """Seven-class label of a class change.

    Args:
        delta: Change of the USDM class (whole numbers on one-class cells).

    Returns:
        The change rounded to the nearest class and clipped to ``CLASSES``.
    """
    values = delta.to_numpy(np.float64)
    rounded = np.sign(values) * np.floor(np.abs(values) + 0.5)
    return pd.Series(
        np.clip(rounded, -CLASS_CLIP, CLASS_CLIP).astype(int), index=delta.index
    )


def unchanged_quota(n: int) -> np.ndarray:
    """Samples of the unchanged class per severity, for ``n`` samples in all.

    Args:
        n: Samples of the class.

    Returns:
        Count per severity 0..5 following ``UNCHANGED_SEVERITY_MIX``, rounded
        so they sum to ``n`` (142 gives 71, 18, 18, 18, 17, 0).
    """
    share = np.asarray(UNCHANGED_SEVERITY_MIX)
    exact = n * share
    quota = np.floor(exact).astype(int)
    for level in np.argsort(-(exact - quota), kind="stable"):
        if quota.sum() >= n:
            break
        if share[level] > 0:
            quota[level] += 1
    return quota


def solve_split(part: pd.DataFrame, n: int | None, cap: int) -> tuple[int, np.ndarray]:
    """Joint assignment of one split, as a mixed-integer program.

    One binary per candidate. Constraints: every class gets ``n`` samples; the
    unchanged class meets :func:`unchanged_quota`; a cell gives at most one
    sample per class; two samples of a cell are at least ``MIN_GAP_DAYS``
    apart. With ``n`` given, the objective is the number of samples above an
    even share per (class, US state), which spreads every class over states.
    With ``n`` None, the class size is maximised up to ``cap`` instead.

    Args:
        part: Candidates of one split, in random order, with ``change_class``
            and ``sev_level``.
        n: Samples per class, or None to find the largest feasible one.
        cap: Upper bound of the class size when it is maximised.

    Returns:
        ``(samples per class, chosen flag per row of part)``.
    """
    n_rows = len(part)
    klass = part["change_class"].to_numpy()
    level = part["sev_level"].to_numpy()
    rows: list[np.ndarray] = []
    low: list[float] = []
    high: list[float] = []
    extra: list[tuple[int, int, float]] = []  # (row, column, coefficient)

    def add(idx: np.ndarray, lo: float, hi: float, more: tuple = ()) -> None:
        extra.extend((len(low), col, coef) for col, coef in more)
        rows.append(np.asarray(idx))
        low.append(lo)
        high.append(hi)

    n_col = n_rows  # column of the class size when it is maximised
    n_vars = n_rows + (n is None)
    upper = np.ones(n_rows)
    for value in CLASSES:
        idx = np.flatnonzero(klass == value)
        if n is None:
            add(idx, 0, 0, ((n_col, -1.0),))
        else:
            add(idx, n, n)
    quota = None if n is None else unchanged_quota(n)
    for lv, share in enumerate(UNCHANGED_SEVERITY_MIX):
        idx = np.flatnonzero((klass == 0) & (level == lv))
        if share == 0:
            upper[idx] = 0
        elif quota is None:  # within one sample of share x n
            add(idx, -0.999, 0.999, ((n_col, -share),))
        else:
            add(idx, quota[lv], quota[lv])
    index = pd.Series(np.arange(n_rows), index=part.index)
    for _, group in part.groupby(["cell_id", "change_class"]):
        if len(group) > 1:
            add(index[group.index].to_numpy(), -np.inf, 1)
    for _, group in part.sort_values("anchor").groupby("cell_id"):
        # Anchors closer than MIN_GAP_DAYS form cliques: at most one of each.
        anchors, idx = group["anchor"].to_numpy(), index[group.index].to_numpy()
        ends = np.searchsorted(anchors, anchors + MIN_GAP_DAYS, "left")
        reach = 0
        for j, stop in enumerate(ends):
            if stop - j >= 2 and stop > reach:
                add(idx[j:stop], -np.inf, 1)
            reach = max(reach, stop)
    if n is not None:
        n_states = part.groupby("change_class")["us_state"].nunique()
        for (value, _), group in part.groupby(["change_class", "us_state"]):
            share = int(np.ceil(n / n_states[value]))
            add(index[group.index].to_numpy(), -np.inf, share, ((n_vars, -1.0),))
            n_vars += 1
    r = np.concatenate([np.full(len(idx), i) for i, idx in enumerate(rows)])
    c = np.concatenate(rows)
    if extra:
        er, ec, ev = (np.array(v) for v in zip(*extra))
        r, c = np.concatenate([r, er]), np.concatenate([c, ec])
        vals = np.concatenate([np.ones(len(r) - len(ev)), ev])
    else:
        vals = np.ones(len(r))
    matrix = csr_matrix((vals, (r, c)), shape=(len(low), n_vars))
    cost = np.zeros(n_vars)
    lower = np.zeros(n_vars)
    upper_all = np.full(n_vars, np.inf)
    upper_all[:n_rows] = upper
    integrality = np.zeros(n_vars)
    integrality[:n_rows] = 1
    if n is None:
        cost[n_col], upper_all[n_col], integrality[n_col] = -1, cap, 1
    else:
        cost[n_rows:] = 1
    res = milp(
        cost,
        constraints=LinearConstraint(matrix, np.array(low), np.array(high)),
        integrality=integrality,
        bounds=Bounds(lower, upper_all),
        options={"time_limit": SOLVER_SECONDS},
    )
    if res.x is None:
        return 0, np.zeros(n_rows, bool)
    if res.status != 0:
        logger.warning(
            "solver stopped early (%s); using its best assignment", res.message
        )
    size = int(round(res.x[n_col])) if n is None else n
    return size, res.x[:n_rows] > 0.5


def draw_order(chosen: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Rank of every sample within its class, for the nested subsets.

    Samples are interleaved across severities in proportion to their counts
    (random order within a severity), so the first ``m`` of a class keep its
    severity mix, including the unchanged class's quota.

    Args:
        chosen: Selected rows of one split.
        rng: Random generator.

    Returns:
        Rank within the class, 0 first.
    """
    key = pd.Series(rng.random(len(chosen)), index=chosen.index)
    strata = chosen.groupby(["change_class", "sev_level"])
    position = key.groupby([chosen["change_class"], chosen["sev_level"]]).rank() - 0.5
    key = position / strata["cell_id"].transform("size") + 1e-9 * key
    return key.groupby(chosen["change_class"]).rank(method="first").to_numpy() - 1


def select_eval(pool: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """The eval subset: per split, ``per_class`` samples of each change class.

    Args:
        pool: One-class candidates in the Sentinel era, with ``us_state``.
        per_class: Samples wanted per class and split.
        seed: Sampling seed.

    Returns:
        Selected rows with their ``change_class``, ``sev_level`` and their
        rank within the class (``class_rank``).
    """
    pool = pool.assign(
        change_class=change_class(pool[HEADLINE_TARGET]),
        sev_level=pool["sev"].round().astype(int),
    )
    parts = []
    for split in ("train", "val", "test"):
        rng = np.random.default_rng(seed)
        part = pool[pool["split"] == split]
        part = part.sample(frac=1.0, random_state=rng.integers(2**31))
        part = part.groupby(["cell_id", "change_class", "sev_level"]).head(
            MAX_PER_STRATUM
        )
        n, chosen = solve_split(part, per_class, per_class)
        if not chosen.any():
            n, _ = solve_split(part, None, per_class)
            logger.warning("%s: %d per class is infeasible; every class cut to %d",
                           split, per_class, n)  # fmt: skip
            n, chosen = solve_split(part, n, per_class)
        rows = part[chosen]
        logger.info("%s: %d candidates, %d per class", split, len(part), n)
        parts.append(rows.assign(class_rank=draw_order(rows, rng)))
    return pd.concat(parts, ignore_index=True)


def summarize(selected: pd.DataFrame) -> dict[str, Any]:
    """Per-split summary of a draw.

    Args:
        selected: Rows from :func:`select_eval`.

    Returns:
        Per split: windows, cells, water years, per class the windows, cells,
        US states and severity mix (whole draw and ``n500`` subset), the
        largest US-state shares, the smallest gap between two samples of a
        cell, and the means of the headline target and of the severity.
    """
    stats = {}
    for split, part in selected.groupby("split"):
        gaps = part.sort_values("anchor").groupby("cell_id")["anchor"].diff()
        by_class = part.groupby("change_class")
        stats[split] = {
            "windows": len(part), "cells": int(part["cell_id"].nunique()),
            "water_years": sorted(int(y) for y in part["wy"].unique()),
            "classes": {
                f"{int(k):+d}": dict(
                    windows=len(g), cells=int(g["cell_id"].nunique()),
                    us_states=int(g["us_state"].nunique()),
                    sev_mean=round(float(g["sev_level"].mean()), 2),
                    sev_counts=np.bincount(g["sev_level"], minlength=6).tolist(),
                    n500_sev_counts=np.bincount(
                        g.loc[g["class_rank"] < 500 // len(CLASSES), "sev_level"],
                        minlength=6).tolist(),
                )
                for k, g in by_class
            },
            "us_states": int(part["us_state"].nunique()),
            "top_us_states": {
                k: round(float(v), 3)
                for k, v in part["us_state"].value_counts(normalize=True).head(4).items()
            },
            "min_gap_days_same_cell": None if gaps.isna().all() else int(gaps.min()),
            HEADLINE_TARGET: dict(mean=float(part[HEADLINE_TARGET].mean()),
                                  std=float(part[HEADLINE_TARGET].std())),
            "sev": dict(mean=float(part["sev"].mean()), std=float(part["sev"].std())),
        }  # fmt: skip
    return stats


def window_geometry(lon: float, lat: float) -> tuple[Projection, tuple[int, ...]]:
    """UTM projection and pixel bounds of a window centred on a point.

    Args:
        lon: Longitude of the centre (deg).
        lat: Latitude of the centre (deg).

    Returns:
        ``(projection, (x0, y0, x1, y1))`` with the point in the centre pixel.
    """
    projection = get_utm_ups_projection(lon, lat, RESOLUTION, -RESOLUTION)
    centre = STGeometry(WGS84_PROJECTION, Point(lon, lat), None)
    centre = centre.to_projection(projection)
    x0 = int(np.floor(centre.shp.x)) - WINDOW_PX // 2
    y0 = int(np.floor(centre.shp.y)) - WINDOW_PX // 2
    return projection, (x0, y0, x0 + WINDOW_PX, y0 + WINDOW_PX)


def write_window(
    dataset: Dataset,
    name: str,
    lon: float,
    lat: float,
    anchor: int,
    block: np.ndarray,
    targets: dict[str, Any],
    options: dict[str, Any],
) -> None:
    """Save one window with its ERA5 series and label point.

    Args:
        dataset: The imagery dataset.
        name: Window name.
        lon: Longitude of the window centre and of the label point (deg).
        lat: Latitude of the window centre and of the label point (deg).
        anchor: Anchor date (days since 1970-01-01); every input ends there.
        block: ``(448, 14)`` ERA5 rows ending the day before the anchor.
        targets: Label properties.
        options: Window options.
    """
    query = dataset.layers["sentinel2"].data_source.query_config
    end = EPOCH + timedelta(days=int(anchor))
    projection, bounds = window_geometry(lon, lat)
    window = Window(
        storage=dataset.storage,
        group=GROUP,
        name=name,
        projection=projection,
        bounds=bounds,
        time_range=(end - query.max_matches * query.period_duration, end),
        options=options,
    )
    window.save()
    era5_start = end - timedelta(days=WINDOW_DAYS)
    raster = RasterArray(
        array=np.ascontiguousarray(block.T)[:, :, None, None].astype(np.float32),
        timestamps=[
            (era5_start + timedelta(days=k), era5_start + timedelta(days=k + 1))
            for k in range(WINDOW_DAYS)
        ],
        metadata=RasterMetadata(nodata_value=NODATA),
    )
    # One pixel covering the window, placed as rslearn places a spatial_size
    # [1, 1] layer when it materializes one.
    band_set = dataset.layers[ERA5_LAYER].band_sets[0]
    era5_projection, era5_bounds = band_set.get_final_projection_and_bounds(
        projection, bounds
    )
    NumpyRasterFormat().encode_raster(
        window.get_raster_dir(ERA5_LAYER, list(ERA5L_BANDS)),
        era5_projection,
        era5_bounds,
        raster,
    )
    window.mark_layer_completed(ERA5_LAYER)
    point = STGeometry(WGS84_PROJECTION, Point(lon, lat), (era5_start, end))
    GeojsonVectorFormat(coordinate_mode=GeojsonCoordinateMode.WGS84).encode_vector(
        window.get_layer_dir(LABEL_LAYER), [Feature(point, targets)]
    )
    window.mark_layer_completed(LABEL_LAYER)


def write_cell(job: tuple[dict[str, Any], list[dict[str, Any]], str, str]) -> int:
    """Worker: write every selected window of one cell.

    Args:
        job: ``(cell row, candidate rows, source meta dir, dataset path)``.

    Returns:
        Windows written.
    """
    cell, rows, meta_dir, ds_path = job
    series = np.load(Path(meta_dir) / "era5" / f"{cell['cell_id']}.npy", mmap_mode="r")
    dataset = Dataset(UPath(ds_path))
    for row in rows:
        end = EPOCH + timedelta(days=int(row["anchor"]))
        targets: dict[str, Any] = {t: float(row[t]) for t in NUMERIC_TARGETS}
        targets.update({t: str(row[t]) for t in CLASS_TARGETS})
        label = f"{int(row['change_class']):+d}"
        options: dict[str, Any] = dict(
            split=row["split"], cell_id=row["cell_id"], block=row["block"],
            region=row["region"], us_state=row["us_state"], wy=str(int(row["wy"])),
            change_class=label, anchor_date=end.strftime("%Y-%m-%d"), **targets,
        )  # fmt: skip
        for size in NESTED_SIZES:
            if row["class_rank"] < size // len(CLASSES):
                options[f"n{size}"] = "1"
        t0 = int(row["t0"])
        write_window(
            dataset,
            f"{row['cell_id']}_{end:%Y%m%d}",
            float(cell["lon"]),
            float(cell["lat"]),
            int(row["anchor"]),
            np.asarray(series[t0 : t0 + WINDOW_DAYS]),
            {**targets, "change_class": label},
            options,
        )
    return len(rows)


def write_all(
    out: Path,
    source_meta: Path,
    selected: pd.DataFrame,
    cells: pd.DataFrame,
    workers: int,
) -> None:
    """Write the dataset config, the windows and their summary tables.

    Args:
        out: Root of the new dataset.
        source_meta: ``meta`` dir of the ERA5-only USDM dataset.
        selected: Rows from :func:`select_eval`.
        cells: Cell table (coordinates).
        workers: Processes.
    """
    shutil.copyfile(DATASET_CONFIG, out / "config.json")
    bands = Dataset(UPath(out)).layers[ERA5_LAYER].band_sets[0].bands
    if list(bands) != list(ERA5L_BANDS):
        raise ValueError(f"{DATASET_CONFIG.name}: ERA5 bands {bands} != series order")
    cell_rows = cells.set_index("cell_id").to_dict("index")
    jobs = [
        (dict(cell_rows[cell_id], cell_id=cell_id), part.to_dict("records"),
         str(source_meta), str(out))
        for cell_id, part in selected.groupby("cell_id")
    ]  # fmt: skip
    written = 0
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for k, n in enumerate(pool.imap_unordered(write_cell, jobs), start=1):
            written += n
            if k % 200 == 0:
                logger.info("[%d/%d cells] %d windows", k, len(jobs), written)
    selected.to_parquet(out / "meta" / "windows_eval.parquet")
    stats = summarize(selected)
    (out / "meta" / "label_stats.json").write_text(json.dumps(stats, indent=2))
    logger.info(
        "%d windows written to %s\n%s", written, out, json.dumps(stats, indent=2)
    )


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="ERA5-only dataset root")
    ap.add_argument("--out", required=True, help="root of the new imagery dataset")
    ap.add_argument("--first-anchor", default=FIRST_ANCHOR, help="earliest anchor date")
    ap.add_argument("--per-class", type=int, default=PER_CLASS)
    ap.add_argument(
        "--dry-run", action="store_true", help="draw and summarize, write no window"
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="pilot: only this many windows"
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    first = (datetime.fromisoformat(args.first_anchor).replace(tzinfo=UTC) - EPOCH).days
    cells = pd.read_parquet(root / "meta" / "cells_split.parquet")
    cells["us_state"] = cells["cell_id"].map(
        us_states(cells, root / "raw" / "cb_2018_us_state_20m.zip")
    )
    candidates = pd.read_parquet(root / "meta" / "candidates.parquet")
    candidates = candidates[
        (candidates["anchor"] >= first) & (candidates["split"] != "none")
    ].reset_index(drop=True)
    candidates["us_state"] = candidates["cell_id"].map(
        cells.set_index("cell_id")["us_state"]
    )

    grid_path = out / "meta" / "usdm_uniform.npy"
    dates_path = out / "meta" / "usdm_uniform_dates.npy"
    if grid_path.exists() and dates_path.exists():
        days, uniform = np.load(dates_path), np.load(grid_path)
    else:
        days, uniform = uniform_cells(root, first - 7 * LAG_WEEKS, args.workers)
        np.save(grid_path, uniform)
        np.save(dates_path, days)
    keep = one_class_rows(candidates, cells, days, uniform)
    logger.info(
        "%d candidates from %s on: %d one-class at both dates (%.1f %%)",
        len(candidates), args.first_anchor, int(keep.sum()), 100 * keep.mean(),
    )  # fmt: skip
    selected = select_eval(candidates[keep], args.per_class, args.seed)
    if args.dry_run:
        logger.info(
            "dry run, no window written\n%s", json.dumps(summarize(selected), indent=2)
        )
        return
    if args.limit:
        selected = selected.sample(args.limit, random_state=args.seed)
    write_all(out, root / "meta", selected.reset_index(drop=True), cells, args.workers)


if __name__ == "__main__":
    main()
