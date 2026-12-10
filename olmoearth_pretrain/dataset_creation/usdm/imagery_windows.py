"""USDM eval with imagery: one-class cell-weeks as 10 m chips at the cell centre.

The ``evalu`` group of the USDM dataset holds one 0.1 deg window per (cell,
anchor) with the ERA5 series alone, and its label is the cell's area-averaged
severity. A 320 m chip cannot carry an average over 9 km: where two drought
polygons cross the cell, the chip lies in one of them and the label describes
neither. This stage therefore keeps only the cell-weeks where every sub-cell of
the ERA5 cell has the same USDM class, both on the anchor map and on the map
``LAG_WEEKS`` weeks earlier. The label (``dpast26``, the class change over those
weeks) is then the same whole number for the chip and for the cell, so the
imagery arms and the ERA5 arm answer the same question.

Sampling:

* anchors on or after ``--first-anchor`` (Sentinel era), same cell splits and
  water-year splits as the ERA5-only dataset;
* cell-weeks with no change are capped, because they dominate the pool (36 to
  54 % of a split): the five classes of the change (<= -2, -1, 0, +1, >= +2)
  each get 20 % of a split. This is the ``class5`` draw of
  ``scripts/era5_supervised/v0/usdm/alt_eval_tables.py``, applied here to the
  one-class pool;
* within a class, round-robin over cells and water years.

Each sample is written as a ``CHIP`` x ``CHIP`` px window at 10 m on the cell
centre (see ``imagery_chips``), with the ERA5 series and every target copied
from the tables the ERA5-only dataset was built from.

Outputs under ``--out``: ``config.json``, the ``eval`` windows,
``meta/windows_eval.parquet``, ``meta/label_stats.json`` and the per-map
one-class grid (``meta/usdm_uniform.npy`` + ``meta/usdm_uniform_dates.npy``).

Usage::

    python -m olmoearth_pretrain.dataset_creation.usdm.imagery_windows --out DIR
    rslearn dataset prepare --root DIR --workers 64
    rslearn dataset materialize --root DIR --workers 64
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..imagery_chips import (
    CHIP,
    MIN_MATCHES,
    MOSAICS,
    PERIOD_DAYS,
    SPLIT_SIZE,
    ChipWriter,
    dataset_config,
    nested_size_tags,
)
from .common import DEFAULT_ROOT, EPOCH, EPOCH_DATE, WINDOW_DAYS
from .rasterize import _init_worker, conus_inside, uniform_map
from .write_windows import CLASS_TARGETS, NUMERIC_TARGETS, balanced_subset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

GROUP = "eval"
LAG_WEEKS = 26
HEADLINE_TARGET = f"dpast{LAG_WEEKS}"
FIRST_ANCHOR = "2018-01-01"
# Classes of the draw: the class change over LAG_WEEKS, clipped to +-CLASS_CLIP.
CLASS_CLIP = 2
CLASSES = tuple(range(-CLASS_CLIP, CLASS_CLIP + 1))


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


def change_class(delta: pd.Series) -> pd.Series:
    """Five-class label of a class change.

    Args:
        delta: Change of the USDM class (whole numbers on one-class cells).

    Returns:
        The change rounded to the nearest class and clipped to ``[-2, 2]``.
    """
    values = delta.to_numpy(np.float64)
    rounded = np.sign(values) * np.floor(np.abs(values) + 0.5)
    return pd.Series(
        np.clip(rounded, -CLASS_CLIP, CLASS_CLIP).astype(int), index=delta.index
    )


def select_eval(pool: pd.DataFrame, quotas: dict[str, int], seed: int) -> pd.DataFrame:
    """The eval subset: per split, every class of the change at 20 %, cell-balanced.

    Args:
        pool: One-class candidates in the Sentinel era.
        quotas: Windows per split.
        seed: Sampling seed.

    Returns:
        Selected rows with their ``change_class`` and their position in that
        class's draw (``class_rank``).
    """
    pool = pool.assign(change_class=change_class(pool[HEADLINE_TARGET]))
    parts = []
    for split, n in quotas.items():
        want = n // len(CLASSES)
        for value in CLASSES:
            part = pool[(pool["split"] == split) & (pool["change_class"] == value)]
            if len(part) < want:
                logger.warning(
                    "%s class %+d: %d candidates < %d wanted",
                    split, value, len(part), want,
                )  # fmt: skip
            picked = balanced_subset(part, want, seed)
            # Round-robin order: the first rows are a cell-balanced draw too.
            parts.append(picked.assign(class_rank=np.arange(len(picked))))
    return pd.concat(parts, ignore_index=True)


def write_cell(
    job: tuple[dict[str, Any], list[dict[str, Any]], str, str, int, int],
) -> int:
    """Worker: write every selected window of one cell.

    Args:
        job: ``(cell row, candidate rows, source meta dir, dataset path, chip
            side, imagery days)``.

    Returns:
        Windows written.
    """
    cell, rows, meta_dir, ds_path, chip, imagery_days = job
    series = np.load(Path(meta_dir) / "era5" / f"{cell['cell_id']}.npy", mmap_mode="r")
    writer = ChipWriter(ds_path, chip, imagery_days)
    for row in rows:
        end = EPOCH + timedelta(days=int(row["anchor"]))
        targets: dict[str, Any] = {t: float(row[t]) for t in NUMERIC_TARGETS}
        targets.update({t: str(row[t]) for t in CLASS_TARGETS})
        options: dict[str, Any] = dict(
            split=row["split"], cell_id=row["cell_id"], block=row["block"],
            region=row["region"], wy=str(int(row["wy"])),
            change_class=f"{int(row['change_class']):+d}",
            anchor_date=end.strftime("%Y-%m-%d"), **targets,
        )  # fmt: skip
        options.update(nested_size_tags(int(row["class_rank"]), len(CLASSES)))
        t0 = int(row["t0"])
        writer.write(
            GROUP,
            f"{row['cell_id']}_{end:%Y%m%d}",
            float(cell["lon"]),
            float(cell["lat"]),
            int(row["anchor"]),
            np.asarray(series[t0 : t0 + WINDOW_DAYS]),
            targets,
            options,
        )
    return len(rows)


def write_all(
    out: Path,
    source_meta: Path,
    selected: pd.DataFrame,
    cells: pd.DataFrame,
    config: dict[str, Any],
    chip: int,
    imagery_days: int,
    workers: int,
) -> None:
    """Write the dataset config, the windows and their summary tables.

    Args:
        out: Root of the new dataset.
        source_meta: ``meta`` dir of the ERA5-only USDM dataset.
        selected: Rows from :func:`select_eval`.
        cells: Cell table (coordinates).
        config: Rslearn dataset config.
        chip: Chip side (pixels at 10 m).
        imagery_days: Length of the imagery period before the anchor (days).
        workers: Processes.
    """
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    cell_rows = cells.set_index("cell_id").to_dict("index")
    jobs = []
    for cell_id, part in selected.groupby("cell_id"):
        cell = dict(cell_rows[cell_id], cell_id=cell_id)
        jobs.append(
            (cell, part.to_dict("records"), str(source_meta), str(out), chip, imagery_days)
        )  # fmt: skip
    written = 0
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for k, n in enumerate(pool.imap_unordered(write_cell, jobs), start=1):
            written += n
            if k % 200 == 0:
                logger.info("[%d/%d cells] %d windows", k, len(jobs), written)
    # Written last: its presence marks the windows as complete (the fetch job
    # skips this stage on a retry when it exists).
    selected.to_parquet(out / "meta" / "windows_eval.parquet")
    stats = {
        split: {
            "windows": len(part), "cells": int(part["cell_id"].nunique()),
            "water_years": sorted(int(y) for y in part["wy"].unique()),
            "change_classes": {
                f"{int(k):+d}": int(v)
                for k, v in part["change_class"].value_counts().sort_index().items()
            },
            HEADLINE_TARGET: dict(mean=float(part[HEADLINE_TARGET].mean()),
                                  std=float(part[HEADLINE_TARGET].std())),
            "sev": dict(mean=float(part["sev"].mean()), std=float(part["sev"].std())),
        }
        for split, part in selected.groupby("split")
    }  # fmt: skip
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
    ap.add_argument("--n-train", type=int, default=SPLIT_SIZE)
    ap.add_argument("--n-val", type=int, default=SPLIT_SIZE)
    ap.add_argument("--n-test", type=int, default=SPLIT_SIZE)
    ap.add_argument("--chip", type=int, default=CHIP, help="chip side (px at 10 m)")
    ap.add_argument("--mosaics", type=int, default=MOSAICS)
    ap.add_argument("--period-days", type=int, default=PERIOD_DAYS)
    ap.add_argument(
        "--min-matches",
        type=int,
        default=MIN_MATCHES,
        help="fewest periods with an image for a window to get a Sentinel layer",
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
    candidates = pd.read_parquet(root / "meta" / "candidates.parquet")
    candidates = candidates[
        (candidates["anchor"] >= first) & (candidates["split"] != "none")
    ].reset_index(drop=True)

    grid_path = out / "meta" / "usdm_uniform.npy"
    dates_path = out / "meta" / "usdm_uniform_dates.npy"
    if grid_path.exists() and dates_path.exists():
        days, uniform = np.load(dates_path), np.load(grid_path)
    else:
        days, uniform = uniform_cells(root, first - 7 * LAG_WEEKS, args.workers)
        np.save(grid_path, uniform)
        np.save(dates_path, days)
    keep = one_class_rows(candidates, cells, days, uniform)
    whole = np.isclose(candidates["sev"], candidates["sev"].round()) & np.isclose(
        candidates[f"sev_m{LAG_WEEKS}"], candidates[f"sev_m{LAG_WEEKS}"].round()
    )
    logger.info(
        "%d candidates from %s on: %d one-class at both dates (%.1f %%); "
        "%d have whole-number averages without being one-class",
        len(candidates), args.first_anchor, int(keep.sum()), 100 * keep.mean(),
        int((whole & ~keep).sum()),
    )  # fmt: skip
    quotas = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    selected = select_eval(candidates[keep], quotas, args.seed)
    if args.limit:
        selected = selected.sample(args.limit, random_state=args.seed)
    config = dataset_config(args.mosaics, args.period_days, args.min_matches)
    write_all(
        out,
        root / "meta",
        selected.reset_index(drop=True),
        cells,
        config,
        args.chip,
        args.mosaics * args.period_days,
        args.workers,
    )


if __name__ == "__main__":
    main()
