"""Independent alternative eval-window tables, to check that eval results replicate.

Draws a window table from the same candidates and splits as the ``eval`` group,
excluding its windows (and those of any ``--exclude`` tables), so a probe result
can be re-measured on an independent sample (embeddings dumped with
``dump_embeddings.py --table``, probed with ``emb_probe.py --table``):

* ``--mode stratified``: the ``eval`` recipe (``write_windows.select_eval``,
  stratified by drought state x dynamics);
* ``--mode uniform``: no stratification (cell- and water-year-balanced
  round-robin over all candidates of each split), i.e. the natural mix;
* ``--mode class5``: five classes of the rounded ``--balance-target`` change
  (<= -2, -1, 0, +1, >= +2) at 20 % of each split, each class drawn round-robin
  over cells and water years. A uniform draw holds about 42 % of windows whose
  26-week change is exactly 0; this one holds about 18 %;
* ``--mode class7``: the same with seven classes (<= -3, -2, ..., +2, >= +3) at
  one seventh of each split. The +-3 classes have candidates to spare in every
  split (at least 2,400 for the 214 wanted), but they come from fewer cells and
  mostly from one water year (val, >= +3: 52-68 % from water year 2024), which
  the class report logged with the table shows;
* ``--mode copy``: the rows of ``--source`` unchanged, to give an existing draw
  the long-lag targets under a new name (its dumped embeddings stay valid: the
  probe joins on ``cell_id, anchor``).

Every table written here also carries the long-lag targets ``sev_m<L>`` and
``dpast<L>`` for ``--long-lags`` (default 39 and 52 weeks), which
``candidates.parquet`` stops short of (its longest lag is 26 weeks). They come
from the rasterized maps, as the candidates' own lags do, and are NaN where the
map ``L`` weeks before the anchor predates the record (52 weeks: anchors before
2001-01-02, train only).

No rslearn windows are written; the tables carry ``t0`` so the dump reads the
cell series directly. An existing table is never overwritten (the run is
skipped). Written so far: ``windows_eval_s1`` (stratified, seed 1),
``windows_eval_u0`` (uniform, seed 0), ``windows_eval_u1`` (uniform, seed 1,
excluding ``s1`` and ``u0``), ``windows_eval_c0`` (class5 on ``dpast26``, seed
0, excluding ``s1``, ``u0`` and ``u1``), ``windows_eval_c1`` (seed 1, excluding
``c0`` too), ``windows_eval_u0_lags`` / ``_u1_lags`` (copies of ``u0`` / ``u1``),
and the sets balanced on the change they are scored on,
``windows_eval_k<5|7>w<26|39|52>_<0|1>`` (``run_design.sh classes``; ``c0`` and
``c1`` are ``k5w26_0`` and ``k5w26_1``).

Run on a table that exists, the class modes only log its class report.

Usage (repo root)::

    python scripts/era5_supervised/v0/usdm/alt_eval_tables.py --name windows_eval_u1 --mode uniform --seed 1 --exclude windows_eval_s1,windows_eval_u0
    python scripts/era5_supervised/v0/usdm/alt_eval_tables.py --name windows_eval_c0 --mode class5 --seed 0 --exclude windows_eval_s1,windows_eval_u0,windows_eval_u1
    python scripts/era5_supervised/v0/usdm/alt_eval_tables.py --name windows_eval_u0_lags --mode copy --source windows_eval_u0
    python scripts/era5_supervised/v0/usdm/alt_eval_tables.py --name windows_eval_k7w52_0 --mode class7 --balance-target dpast52 --seed 0 --exclude windows_eval_s1,windows_eval_u0,windows_eval_u1
"""

from __future__ import annotations

import argparse
import logging
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from olmoearth_pretrain.dataset_creation.usdm.common import DEFAULT_ROOT
from olmoearth_pretrain.dataset_creation.usdm.write_windows import (
    balanced_subset,
    cell_severity,
    select_eval,
    shifted,
    stratum_of,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

QUOTAS = {"train": 4000, "val": 1500, "test": 1500}
# Classes of the class draws: the rounded change, clipped to +- this value.
CLASS_CLIP = {"class5": 2, "class7": 3}


def change_class(delta: pd.Series, clip: int) -> pd.Series:
    """Class label of a severity change.

    Args:
        delta: Severity change (USDM categories).
        clip: Largest class (2: five classes, 3: seven).

    Returns:
        The change rounded to the nearest category (halves away from zero, so
        class 0 is ``|change| < 0.5``, the ``tpast8`` convention) and clipped to
        ``[-clip, clip]``.
    """
    values = delta.to_numpy(np.float64)
    rounded = np.sign(values) * np.floor(np.abs(values) + 0.5)
    return pd.Series(np.clip(rounded, -clip, clip).astype(int), index=delta.index)


def select_classes(
    pool: pd.DataFrame, quotas: dict[str, int], target: str, seed: int, clip: int
) -> pd.DataFrame:
    """A draw with every class of the rounded change at the same share of each split.

    Args:
        pool: Candidate rows.
        quotas: Windows per split.
        target: Change column the classes are built on.
        seed: Sampling seed.
        clip: Largest class (2: five classes, 3: seven).

    Returns:
        Selected rows (cell- and water-year-balanced within each class). A
        class short of candidates keeps what it has (logged).
    """
    classes = range(-clip, clip + 1)
    parts = []
    for split, n in quotas.items():
        part = pool[(pool["split"] == split) & pool[target].notna()]
        klass = change_class(part[target], clip)
        want = n // len(classes)
        for value in classes:
            members = part[(klass == value).to_numpy()]
            if len(members) < want:
                logger.warning(
                    "%s class %+d: %d candidates < %d wanted",
                    split,
                    value,
                    len(members),
                    want,
                )
            parts.append(balanced_subset(members, want, seed))
    return pd.concat(parts, ignore_index=True)


def class_report(frame: pd.DataFrame, target: str, clip: int) -> pd.DataFrame:
    """How each class of a draw is spread over cells and water years.

    Args:
        frame: Rows of a window table.
        target: Change column the classes are built on.
        clip: Largest class.

    Returns:
        One row per (split, class): windows, share of the split, distinct cells
        and water years, the water year with the most windows and its share.
    """
    rows = []
    defined = frame[frame[target].notna()]
    klass = change_class(defined[target], clip)
    for (split, value), part in defined.groupby([defined["split"], klass]):
        years = part["wy"].value_counts(normalize=True)
        rows.append(
            {
                "split": split,
                "change_class": int(value),
                "windows": len(part),
                "share": round(len(part) / (defined["split"] == split).sum(), 3),
                "cells": part["cell_id"].nunique(),
                "water_years": part["wy"].nunique(),
                "top_water_year": int(years.index[0]),
                "top_share": round(float(years.iloc[0]), 2),
            }
        )
    return pd.DataFrame(rows)


def add_long_lags(frame: pd.DataFrame, root: Path, lags: list[int]) -> pd.DataFrame:
    """Add ``sev_m<L>`` and ``dpast<L>`` for lags the candidates table lacks.

    Args:
        frame: Rows with ``cell_id``, ``anchor`` and ``sev``.
        root: Dataset root (rasterized maps and cell table under ``meta``).
        lags: Lags in weeks.

    Returns:
        ``frame`` with the new float32 columns (NaN where the earlier map does
        not exist).
    """
    cells = pd.read_parquet(root / "meta" / "cells_split.parquet")
    dates, sev = cell_severity(root, cells)
    map_index = {int(d): k for k, d in enumerate(dates)}
    cell_index = {c: k for k, c in enumerate(cells["cell_id"])}
    k = frame["anchor"].map(map_index).to_numpy()
    j = frame["cell_id"].map(cell_index).to_numpy()
    if not np.allclose(sev[k, j], frame["sev"].to_numpy()):
        raise ValueError("rasterized severity does not match the table's sev")
    frame = frame.copy()
    for lag in lags:
        past = shifted(sev, dates, -lag)[k, j]
        frame[f"sev_m{lag}"] = past
        frame[f"dpast{lag}"] = (frame["sev"].to_numpy() - past).astype(np.float32)
    return frame


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--name", required=True, help="output table name under meta")
    ap.add_argument(
        "--mode",
        choices=["stratified", "uniform", "class5", "class7", "copy"],
        required=True,
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--exclude", default="", help="comma list of other tables whose windows to skip"
    )
    ap.add_argument(
        "--balance-target", default="dpast26", help="class modes: change to balance"
    )
    ap.add_argument("--source", default=None, help="copy: table whose rows to keep")
    ap.add_argument(
        "--long-lags", default="39,52", help="comma list of extra past lags (weeks)"
    )
    args = ap.parse_args()
    root = Path(args.root)
    meta = root / "meta"
    out = meta / f"{args.name}.parquet"
    clip = CLASS_CLIP.get(args.mode)
    if out.exists():
        logger.info("%s exists: kept as it is", out)
        if clip:
            report = class_report(pd.read_parquet(out), args.balance_target, clip)
            logger.info("classes of %s:\n%s", args.balance_target, report.to_string())
        return
    lags = [int(v) for v in args.long_lags.split(",") if v]
    if args.mode == "copy":
        if not args.source:
            raise ValueError("--mode copy needs --source")
        source = pd.read_parquet(meta / f"{args.source}.parquet")
        frame = add_long_lags(source, root, lags)
        if "stratum" not in frame.columns:
            frame = frame.assign(stratum=stratum_of(frame))
    else:
        candidates = pd.read_parquet(meta / "candidates.parquet")
        excluded = [pd.read_parquet(meta / "eval_keys.parquet")[["cell_id", "anchor"]]]
        excluded += [
            pd.read_parquet(meta / f"{name}.parquet")[["cell_id", "anchor"]]
            for name in args.exclude.split(",")
            if name
        ]
        keys = pd.concat(excluded).drop_duplicates()
        used = candidates.merge(
            keys.assign(_used=1), on=["cell_id", "anchor"], how="left"
        )
        pool = candidates[used["_used"].isna().to_numpy()]
        if args.mode == "stratified":
            frame = select_eval(pool, QUOTAS, seed=args.seed)
        elif args.mode == "uniform":
            frame = pd.concat(
                [
                    balanced_subset(pool[pool["split"] == split], n, seed=args.seed)
                    for split, n in QUOTAS.items()
                ],
                ignore_index=True,
            )
            frame = frame.assign(stratum=stratum_of(frame))
        else:
            pool = pool[pool["split"].isin(list(QUOTAS))]
            if args.balance_target not in pool.columns:
                pool = add_long_lags(pool, root, lags)
            frame = select_classes(pool, QUOTAS, args.balance_target, args.seed, clip)
            frame = frame.assign(stratum=stratum_of(frame))
        frame = add_long_lags(
            frame, root, [lag for lag in lags if f"dpast{lag}" not in frame.columns]
        )
    # Written to a side file, then renamed: jobs that need the same table may
    # build it at the same time (the draw is deterministic).
    part = out.with_suffix(f".parquet.part{uuid.uuid4().hex}")
    frame.to_parquet(part)
    part.rename(out)
    zero = {
        t: round(float((frame[t].dropna() == 0).mean()), 3)
        for t in ["dpast26"] + [f"dpast{lag}" for lag in lags]
    }
    logger.info(
        "%s: %s; strata %s; share of exact zeros %s",
        args.name,
        frame["split"].value_counts().to_dict(),
        frame["stratum"].value_counts(normalize=True).round(3).to_dict(),
        zero,
    )
    if clip:
        report = class_report(frame, args.balance_target, clip)
        logger.info("classes of %s:\n%s", args.balance_target, report.to_string())


if __name__ == "__main__":
    main()
