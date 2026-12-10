"""FLUXNET eval with imagery: the eval samples again as 10 m chips on the tower.

The ``eval`` group of the FLUXNET dataset holds one 0.1 deg window per (tower,
anchor) with the ERA5 series alone, and 39 % of its anchors pre-date 2017, when
Sentinel imagery is missing or sparse. This stage draws a new eval subset from
the anchors on or after ``--first-anchor`` (same towers, same tower splits,
spread evenly over towers) and writes each sample as a ``CHIP`` x ``CHIP`` px
window at 10 m centred on the tower (see ``imagery_chips``). The ERA5 series and
the targets are copied from the tables the ERA5-only dataset was built from, so
both datasets give the same label and the same weather for a (tower, anchor).

Only anchors with relative GPP and the three flux targets are kept, so every
window serves the headline task (``rgpp``, one value per window).

Outputs under ``--out``: ``config.json``, the ``eval`` windows, and
``meta/windows_eval.parquet`` + ``meta/label_stats.json``. A fixed subset can be
replayed with ``--keys`` (a ``windows_eval.parquet`` of an earlier run).

Usage::

    python -m olmoearth_pretrain.dataset_creation.fluxnet.imagery_windows --out DIR
    rslearn dataset prepare --root DIR --workers 64
    rslearn dataset materialize --root DIR --workers 64
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..imagery_chips import (
    CHIP,
    EPOCH,
    MIN_MATCHES,
    MOSAICS,
    PERIOD_DAYS,
    SPLIT_SIZE,
    ChipWriter,
    dataset_config,
    nested_size_tags,
)
from .common import DEFAULT_ROOT, WINDOW_DAYS
from .write_windows import EVAL_REQUIRED, TARGETS, balanced_subset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

GROUP = "eval"
HEADLINE_TARGET = "rgpp"
FIRST_ANCHOR = "2017-01-01"
PRESENCE_TAGS = {"gpp_anom": "has_anom", "le": "has_le", "rgpp": "has_rgpp"}


def select_eval(
    candidates: pd.DataFrame,
    first_anchor: int,
    quotas: dict[str, int],
    seed: int,
    keys: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The eval subset: per split, anchors in the Sentinel era spread over towers.

    Args:
        candidates: ``meta/candidates.parquet`` of the FLUXNET dataset.
        first_anchor: Earliest anchor kept (days since 1970-01-01).
        quotas: Windows per split.
        seed: Sampling seed.
        keys: ``site_id, anchor, draw_rank`` of a fixed subset; when given, it
            replaces the seeded selection.

    Returns:
        The selected candidate rows, with their position in the draw
        (``draw_rank``, per split).
    """
    if keys is not None:
        rows = candidates.merge(
            keys[["site_id", "anchor", "draw_rank"]], on=["site_id", "anchor"]
        )
        if len(rows) != len(keys):
            raise ValueError(f"{len(keys) - len(rows)} keys are not candidates")
        return rows
    required = [*EVAL_REQUIRED, HEADLINE_TARGET]
    eligible = candidates[
        candidates[required].notna().all(axis=1)
        & (candidates["anchor"] >= first_anchor)
    ]
    parts = []
    for split, n in quotas.items():
        pool = eligible[eligible["split"] == split]
        if len(pool) < n:
            logger.warning("%s: %d candidates < %d wanted", split, len(pool), n)
        part = balanced_subset(pool, n, seed)
        # Round-robin order: the first rows are a tower-balanced draw too.
        parts.append(part.assign(draw_rank=np.arange(len(part))))
    return pd.concat(parts, ignore_index=True)


def write_site(
    job: tuple[dict[str, Any], list[dict[str, Any]], str, str, int, int],
) -> int:
    """Worker: write every selected window of one tower.

    Args:
        job: ``(site row, candidate rows, source meta dir, dataset path, chip
            side, imagery days)``.

    Returns:
        Windows written.
    """
    site, rows, meta_dir, ds_path, chip, imagery_days = job
    series = np.load(Path(meta_dir) / "era5" / f"{site['site_id']}.npy")
    writer = ChipWriter(ds_path, chip, imagery_days)
    for row in rows:
        end = EPOCH + timedelta(days=int(row["anchor"]))
        targets = {t: float(row[t]) for t in TARGETS if np.isfinite(row[t])}
        options: dict[str, Any] = dict(
            split=row["split"], site_id=row["site_id"], igbp=str(site["igbp"]),
            region=row["region"], hub=row["hub"], site_group=str(row["site_group"]),
            anchor_date=end.strftime("%Y-%m-%d"), **targets,
        )  # fmt: skip
        options.update(nested_size_tags(int(row["draw_rank"])))
        # Same presence tags as the ERA5-only dataset, so its task configs apply.
        for target, tag in PRESENCE_TAGS.items():
            if target in targets:
                options[tag] = "1"
        t0 = int(row["t0"])
        writer.write(
            GROUP,
            f"{row['site_id']}_{end:%Y%m%d}",
            float(site["lon"]),
            float(site["lat"]),
            int(row["anchor"]),
            series[t0 : t0 + WINDOW_DAYS],
            targets,
            options,
        )
    return len(rows)


def write_all(
    out: Path,
    source_meta: Path,
    selected: pd.DataFrame,
    sites: pd.DataFrame,
    config: dict[str, Any],
    chip: int,
    imagery_days: int,
    workers: int,
) -> None:
    """Write the dataset config, the windows and their summary tables.

    Args:
        out: Root of the new dataset.
        source_meta: ``meta`` dir of the ERA5-only FLUXNET dataset.
        selected: Rows from :func:`select_eval`.
        sites: Site table (coordinates).
        config: Rslearn dataset config.
        chip: Chip side (pixels at 10 m).
        imagery_days: Length of the imagery period before the anchor (days).
        workers: Processes.
    """
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    site_rows = sites.set_index("site_id").to_dict("index")
    jobs = []
    for site_id, part in selected.groupby("site_id"):
        site = dict(site_rows[site_id], site_id=site_id)
        jobs.append(
            (site, part.to_dict("records"), str(source_meta), str(out), chip, imagery_days)
        )  # fmt: skip
    written = 0
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for k, n in enumerate(pool.imap_unordered(write_site, jobs), start=1):
            written += n
            if k % 100 == 0:
                logger.info("[%d/%d towers] %d windows", k, len(jobs), written)
    # Written last: its presence marks the windows as complete (the fetch job
    # skips this stage on a retry when it exists).
    selected.to_parquet(out / "meta" / "windows_eval.parquet")
    stats = {
        split: {
            "windows": len(part), "sites": int(part["site_id"].nunique()),
            **{t: dict(n=int(part[t].notna().sum()), mean=float(part[t].mean()),
                       std=float(part[t].std())) for t in TARGETS},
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
    ap.add_argument("--keys", default=None, help="table fixing the subset")
    ap.add_argument(
        "--limit", type=int, default=0, help="pilot: only this many windows"
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    source_meta = Path(args.root) / "meta"
    candidates = pd.read_parquet(source_meta / "candidates.parquet")
    sites = pd.read_parquet(source_meta / "sites_split.parquet")
    first = (datetime.fromisoformat(args.first_anchor).replace(tzinfo=UTC) - EPOCH).days
    quotas = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    keys = pd.read_parquet(args.keys) if args.keys else None
    selected = select_eval(candidates, first, quotas, args.seed, keys)
    if args.limit:
        selected = selected.sample(args.limit, random_state=args.seed)
    config = dataset_config(args.mosaics, args.period_days, args.min_matches)
    write_all(
        Path(args.out),
        source_meta,
        selected.reset_index(drop=True),
        sites,
        config,
        args.chip,
        args.mosaics * args.period_days,
        args.workers,
    )


if __name__ == "__main__":
    main()
