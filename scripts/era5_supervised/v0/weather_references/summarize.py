"""The weather-reference table, from the result files of the three scripts.

One row per eval of ``tasks.json``, scored on the eval's metric (R2, or the
PRAUC averaged over the classes for a classification eval). Columns:

* Pretrained, reference recipe: for each of the recipe's three pretraining
  runs, the probe learning rate with the best val score is kept; the cell is
  the mean and standard deviation of the three test scores.
* Pretrained, recipe picked on val: the same, for the recipe of
  ``checkpoints.json`` whose three runs have the best mean val score.
* Random init: the same, for the three untrained encoders.
* Ridge on weather summaries: test at the regularisation strength with the
  best val score.
* From scratch: the learning rate with the best mean val score over the three
  seeds; mean and standard deviation of the three test scores at that rate
  (each run at its own best val epoch).

A cell reads ``test mean ± SD (val mean)``. The table goes to
``<root>/table.md`` and, with every recipe's scores, to ``<root>/table.json``.

Usage (repo root)::

    python scripts/era5_supervised/v0/weather_references/summarize.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import eval_data

HERE = Path(__file__).resolve().parent
CHECKPOINTS = json.loads((HERE / "checkpoints.json").read_text())
SEEDS = len(CHECKPOINTS["untrained_seeds"])


def read(path: Path) -> list[dict]:
    """The records of a JSON-lines file.

    Args:
        path: File, which may not exist yet.

    Returns:
        One dict per line.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def cell(scores: list[tuple[float, float]]) -> dict[str, float]:
    """Mean val, mean test and the spread of test over a group of runs.

    Args:
        scores: ``(val, test)`` per run.

    Returns:
        ``{val, test, test_sd, runs}``.
    """
    tests = [test for _, test in scores]
    return {
        "val": statistics.mean(val for val, _ in scores),
        "test": statistics.mean(tests),
        "test_sd": statistics.stdev(tests) if len(tests) > 1 else 0.0,
        "runs": len(scores),
    }


def probe_cells(records: list[dict], key: str) -> dict[str, dict[str, float]]:
    """One cell per recipe (and ``untrained``), from the probe records of an eval.

    Args:
        records: Lines of ``probe/*.jsonl`` for the eval.
        key: The eval's metric.

    Returns:
        Recipe -> cell, each run scored at its val-picked probe learning rate.
    """
    scores = defaultdict(list)
    for record in records:
        best = max(record["lrs"].values(), key=lambda r: r["val"][key])
        scores[record["recipe"]].append((best["val"][key], best["test"][key]))
    return {recipe: cell(pairs) for recipe, pairs in scores.items()}


def scratch_cell(records: list[dict], key: str) -> dict[str, float] | None:
    """The from-scratch cell of an eval, at the val-picked learning rate.

    Args:
        records: Lines of ``scratch/<eval>.jsonl``.
        key: The eval's metric.

    Returns:
        The cell with its learning rate, or None until one learning rate has
        every seed.
    """
    scores = defaultdict(list)
    for record in records:
        if "val" in record:
            scores[record["lr"]].append((record["val"][key], record["test"][key]))
    cells = {lr: cell(pairs) for lr, pairs in scores.items() if len(pairs) == SEEDS}
    if not cells:
        return None
    lr = max(cells, key=lambda value: cells[value]["val"])
    return {**cells[lr], "lr": lr}


def show(value: dict[str, float] | None, note: str | None = None) -> str:
    """A cell as text.

    Args:
        value: Cell, or None when the result is missing.
        note: Text appended to the cell (recipe or learning rate).

    Returns:
        ``test ± SD (val)``, or ``pending``.
    """
    if value is None:
        return "pending"
    spread = f" ± {value['test_sd']:.3f}" if value.get("runs", 1) > 1 else ""
    text = f"{value['test']:.3f}{spread} ({value['val']:.3f})"
    return f"{text}, {note}" if note else text


def main() -> None:
    """Build and print the table."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(eval_data.ROOT))
    args = ap.parse_args()
    root = Path(args.root)
    probes = [r for path in sorted(root.glob("probe/*.jsonl")) for r in read(path)]
    ridge = {r["task"]: r for r in read(root / "ridge.jsonl")}
    counts = json.loads((root / "data" / "counts.json").read_text())
    table = {}
    lines = [
        "| Eval | Metric | Train / val / test windows | Pretrained, reference recipe "
        "| Pretrained, recipe picked on val | Random init | Ridge on weather summaries "
        "| From scratch |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, entry in eval_data.tasks().items():
        key = eval_data.metric(entry)
        recipes = probe_cells([r for r in probes if r["task"] == name], key)
        untrained = recipes.pop("untrained", None)
        full = {r: c for r, c in recipes.items() if c["runs"] == SEEDS}
        picked = max(full, key=lambda r: full[r]["val"]) if full else None
        row = {
            "metric": key,
            "windows": [counts[name][s]["windows"] for s in eval_data.SPLITS],
            "reference": full.get(CHECKPOINTS["reference"]),
            "picked_recipe": picked,
            "picked": full.get(picked),
            "untrained": untrained,
            "ridge": (
                {s: ridge[name][s][key] for s in ("val", "test")}
                if name in ridge
                else None
            ),
            "scratch": scratch_cell(read(root / "scratch" / f"{name}.jsonl"), key),
            "recipes": recipes,
        }
        table[name] = row
        lr = f"learning rate {row['scratch']['lr']:g}" if row["scratch"] else None
        lines.append(
            f"| {name} | {key} | {' / '.join(f'{n:,}' for n in row['windows'])} "
            f"| {show(row['reference'])} | {show(row['picked'], picked)} "
            f"| {show(untrained)} | {show(row['ridge'])} | {show(row['scratch'], lr)} |"
        )
    (root / "table.json").write_text(json.dumps(table, indent=2))
    (root / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
