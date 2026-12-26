"""DFMC gravimetric eval as its own rslearn dataset, with three splits.

The DFMC dataset (``SOURCE``) holds 27,208 windows of 1000-hour dead fuel
moisture from every measurement method, split by spatial cell (``split_cell``).
Its probe eval used the 2,752 gravimetric windows with a complete 448-day ERA5
history, marked ``oep_eval_train`` (1,845) and ``oep_eval_val`` (907: the
original validation 514 and test 393 merged).

This script copies those windows into a new dataset with three splits of whole
spatial cells, so no site is in two splits. The cells of each split are in
``split_cells.json``, chosen by ``choose_split_cells.py`` (2026-12-25) so that
each split's DFMC values, US states, months and years match those of all
windows; every cell not listed for val or test goes to train. The window listed
in ``dropped_windows`` (a 129.4 % reading) is left out: 2,751 windows, split
1,534 / 609 / 608. Run on an existing copy, the script rewrites each window's
split and removes dropped windows, so the copy always matches
``split_cells.json``. (The first version, 2026-12-12, moved 21 train cells to
val / test instead: 1,549 / 599 / 604.)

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
SPLIT_CELLS = Path(__file__).with_name("split_cells.json")
EVAL_MARKERS = ("oep_eval_train", "oep_eval_val")


def in_eval(options: dict) -> bool:
    """Whether a source window belongs to the gravimetric probe eval."""
    return (
        options.get("method") == "Gravimetric"
        and options.get("era5_448d_complete") == "complete"
        and any(m in options for m in EVAL_MARKERS)
    )


def new_split(options: dict, split_cells: dict) -> str:
    """The window's split: val or test if its cell is listed there, else train."""
    for split in ("val", "test"):
        if options["split_cell"] in split_cells[split]:
            return split
    return "train"


def copy_window(src: Path, dst: Path, split_cells: dict) -> dict:
    """Copy one window with rewritten options, or update the split of a copied one.

    Args:
        src: Source window directory.
        dst: Destination window directory.
        split_cells: The contents of ``split_cells.json``.

    Returns:
        The copied window's options.
    """
    if (dst / "metadata.json").exists():
        meta = json.loads((dst / "metadata.json").read_text())
        split = new_split(meta["options"], split_cells)
        if meta["options"]["split"] != split:
            meta["options"]["split"] = split
            (dst / "metadata.json").write_text(json.dumps(meta))
        return meta["options"]
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    meta = json.loads((tmp / "metadata.json").read_text())
    options = meta["options"]
    options["split_original"] = options["split"]
    options["split"] = new_split(options, split_cells)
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

    split_cells = json.loads(SPLIT_CELLS.read_text())
    dropped = set(split_cells["dropped_windows"])
    with ThreadPoolExecutor(args.workers) as pool:
        keep = [n for n, o in zip(names, pool.map(options_of, names)) if in_eval(o)]
    keep = [n for n in keep if n not in dropped]
    print(f"{len(keep)} eval windows of {len(names)} in {source}")

    (out / "windows" / GROUP).mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    shutil.copy(source / "config.json", out / "config.json")
    for name in dropped:
        shutil.rmtree(out / "windows" / GROUP / name, ignore_errors=True)
    jobs = [(source / "windows" / GROUP / n, out / "windows" / GROUP / n) for n in keep]
    with ThreadPoolExecutor(args.workers) as pool:
        copied = list(pool.map(lambda j: copy_window(*j, split_cells), jobs))

    summary: dict = {"source": str(source), "split_cells": split_cells, "splits": {}}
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
