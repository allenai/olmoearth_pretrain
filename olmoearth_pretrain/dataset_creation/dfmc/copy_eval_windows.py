"""DFMC gravimetric eval as its own rslearn dataset, with three splits.

The DFMC dataset (``SOURCE``) holds 27,208 windows of 1000-hour dead fuel
moisture from every measurement method, split by spatial cell (``split_cell``).
Its probe eval used the 2,752 gravimetric windows with a complete 448-day ERA5
history, marked ``oep_eval_train`` (1,845) and ``oep_eval_val`` (907: the
original validation 514 and test 393 merged).

This script copies those 2,752 windows into a new dataset with three splits of
1,549 / 599 / 604. The 21 cells in ``MOVED_CELLS`` go from train to validation
or test; they were chosen (2026-12-12, seed 0 of a random search over whole
train cells) so that each split's DFMC distribution and US-state mix are close
to those of all 2,752 windows. Whole cells move, so no site is in two splits.

In the copy, ``split`` holds the new split and ``split_original`` the source's;
the ``oep_eval_*`` markers are dropped, since every window is in the eval. The
source dataset is not changed. Its supervised entry (``dfmc1000h``, every
method) keeps the old split, so its training windows include the new
validation and test sites: do not score it on this copy.

Usage::

    python -m olmoearth_pretrain.dataset_creation.dfmc.copy_eval_windows [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SOURCE = Path("/weka/dfive-default/rslearn-eai/datasets/dfmc/h1000")
OUT = Path("/weka/dfive-default/rslearn-eai/datasets/dfmc/h1000_grav_eval")
GROUP = "spatial_split"
MOVED_CELLS = {
    "val": [
        "EPSG:32611_272_-4232", "EPSG:32611_459_-3859", "EPSG:32612_418_-3919",
        "EPSG:32613_341_-3419", "EPSG:32613_490_-4136",
    ],
    "test": [
        "EPSG:32610_377_-4115", "EPSG:32610_408_-3430", "EPSG:32610_528_-4095",
        "EPSG:32611_252_-3179", "EPSG:32611_364_-3853", "EPSG:32611_460_-3815",
        "EPSG:32611_542_-3958", "EPSG:32612_220_-4187", "EPSG:32612_228_-4105",
        "EPSG:32612_249_-4152", "EPSG:32612_312_-4003", "EPSG:32612_366_-4036",
        "EPSG:32612_557_-2887", "EPSG:32613_234_-3835", "EPSG:32613_479_-4107",
        "EPSG:32619_436_-3839",
    ],
}  # fmt: skip
EVAL_MARKERS = ("oep_eval_train", "oep_eval_val")


def in_eval(options: dict) -> bool:
    """Whether a source window belongs to the gravimetric probe eval."""
    return (
        options.get("method") == "Gravimetric"
        and options.get("era5_448d_complete") == "complete"
        and any(m in options for m in EVAL_MARKERS)
    )


def new_split(options: dict) -> str:
    """The window's split after moving ``MOVED_CELLS``."""
    for split, cells in MOVED_CELLS.items():
        if options["split_cell"] in cells:
            return split
    return options["split"]


def copy_window(src: Path, dst: Path) -> dict:
    """Copy one window and rewrite its options; skip it if already copied.

    Args:
        src: Source window directory.
        dst: Destination window directory.

    Returns:
        The copied window's options.
    """
    if (dst / "metadata.json").exists():
        return json.loads((dst / "metadata.json").read_text())["options"]
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    meta = json.loads((tmp / "metadata.json").read_text())
    options = meta["options"]
    options["split_original"] = options["split"]
    options["split"] = new_split(options)
    for marker in EVAL_MARKERS:
        options.pop(marker, None)
    (tmp / "metadata.json").write_text(json.dumps(meta))
    tmp.rename(dst)
    return options


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=str(SOURCE))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    source, out = Path(args.source), Path(args.out)

    names = sorted(p.name for p in (source / "windows" / GROUP).iterdir())

    def options_of(name: str) -> dict:
        path = source / "windows" / GROUP / name / "metadata.json"
        return json.loads(path.read_text())["options"]

    with ThreadPoolExecutor(args.workers) as pool:
        keep = [n for n, o in zip(names, pool.map(options_of, names)) if in_eval(o)]
    print(f"{len(keep)} eval windows of {len(names)} in {source}")

    (out / "windows" / GROUP).mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    shutil.copy(source / "config.json", out / "config.json")
    jobs = [(source / "windows" / GROUP / n, out / "windows" / GROUP / n) for n in keep]
    with ThreadPoolExecutor(args.workers) as pool:
        copied = list(pool.map(lambda j: copy_window(*j), jobs))

    summary: dict = {"source": str(source), "moved_cells": MOVED_CELLS, "splits": {}}
    for split in ("train", "val", "test"):
        rows = [o for o in copied if o["split"] == split]
        values = np.array([float(o["dfmc_value"]) for o in rows])
        summary["splits"][split] = {
            "windows": len(rows),
            "from_original": dict(Counter(o["split_original"] for o in rows)),
            "dfmc_mean": float(values.mean()),
            "dfmc_std": float(values.std()),
        }
    (out / "meta" / "splits.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
