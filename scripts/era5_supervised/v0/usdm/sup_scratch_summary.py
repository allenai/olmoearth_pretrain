"""Summarize the from-scratch supervised runs of ``sup_scratch.py``.

For each window table, target and readout, the runs are grouped by learning
rate. The learning rate with the highest mean (over seeds) best-validation R2
is kept, and the row reports, at that learning rate, the mean and the standard
deviation over seeds of each run's best validation R2 and of its test R2 at
that same epoch. The test scores play no part in the choice.

Usage (repo root)::

    python scripts/era5_supervised/v0/usdm/sup_scratch_summary.py [--root <root>] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

USDM_ROOT = Path("/weka/dfive-default/rslearn-eai/datasets/usdm")
KEYS = ["table", "target", "readout"]


def load_runs(results_dir: Path) -> pd.DataFrame:
    """Every run record of a results folder, without the per-epoch curves.

    Args:
        results_dir: Folder of ``<table>__<target>.jsonl`` files.

    Returns:
        One row per run.
    """
    rows = []
    for path in sorted(results_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            record.pop("curve")
            record.pop("n")
            rows.append(record)
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Scores at the learning rate chosen on validation.

    Args:
        runs: Output of ``load_runs``.

    Returns:
        One row per (table, target, readout): chosen ``lr``, ``seeds``,
        ``val`` / ``test`` (means over seeds), ``val_sd`` / ``test_sd``,
        ``best_epoch`` (mean) and ``lr_val`` (mean validation R2 of every
        learning rate tried).
    """
    rows = []
    for key, group in runs.groupby(KEYS):
        by_lr = group.groupby("lr")["val"].mean()
        chosen = group[group["lr"] == by_lr.idxmax()]
        rows.append(
            {
                **dict(zip(KEYS, key)),
                "lr": by_lr.idxmax(),
                "seeds": len(chosen),
                "val": chosen["val"].mean(),
                "test": chosen["test"].mean(),
                "val_sd": chosen["val"].std(),
                "test_sd": chosen["test"].std(),
                "best_epoch": chosen["best_epoch"].mean(),
                "lr_val": " ".join(f"{lr:g}:{v:.3f}" for lr, v in by_lr.items()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", default=str(USDM_ROOT))
    ap.add_argument("--results-dir", default=None, help="default <root>/sup_scratch")
    ap.add_argument("--csv", default=None, help="also write the table here")
    args = ap.parse_args()
    results_dir = Path(args.results_dir or Path(args.root) / "sup_scratch")
    table = summarize(load_runs(results_dir))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(table.round(3).to_string(index=False))
    if args.csv:
        table.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
