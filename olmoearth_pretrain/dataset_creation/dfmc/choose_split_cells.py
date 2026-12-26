"""Choose which whole spatial cells of the DFMC gravimetric eval go to train / val / test.

Writes ``split_cells.json`` beside this file, which ``copy_eval_windows.py`` applies.
Decided 2026-12-25:

- The window of 129.4 % (GNF Signal Peak, New Mexico, 2022-12-06, one sample) is
  dropped: the only value above 100 % of 2,752, between 27.3 % eight days earlier
  and 65.0 % six days later at the same site, too fast a swing for 1000-hour fuels.
- GNF Signal Peak's cell stays in train. Its 51 windows (median 28 %, against 12 %
  overall) held two thirds of the validation labels' variance.
- Validation and test hold 600 +- 10 windows each. Every split should look like all
  windows in DFMC value (Kolmogorov-Smirnov distance on 40 quantile bins), US state
  (total variation distance, weighted twice), month and year (total variation).

Whole cells move, so no site is in two splits. The assignment is found by simulated
annealing from 24 random starts (seeds 0-23); the best start is kept.

Usage::

    python -m olmoearth_pretrain.dataset_creation.dfmc.choose_split_cells
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from olmoearth_pretrain.dataset_creation.dfmc.copy_eval_windows import (
    GROUP,
    SOURCE,
    in_eval,
)

OUT_JSON = Path(__file__).with_name("split_cells.json")
DROPPED_WINDOWS = ["dfmc_281753525be7ea5eaa75abc2"]  # 129.4 %, GNF Signal Peak
FIXED_TRAIN_CELLS = ["EPSG:32612_595_-2851"]  # GNF Signal Peak
TARGET, TOLERANCE = 600, 10
WEIGHTS = {"value": 1.0, "state": 2.0, "month": 1.0, "year": 1.0}
SPLITS = ("train", "val", "test")


def load_rows() -> list[dict]:
    """Options of the source's gravimetric eval windows, minus the dropped one."""
    root = SOURCE / "windows" / GROUP

    def options_of(name: str) -> dict:
        options = json.loads((root / name / "metadata.json").read_text())["options"]
        return {**options, "name": name}

    with ThreadPoolExecutor(64) as pool:
        rows = list(pool.map(options_of, sorted(p.name for p in root.iterdir())))
    return [r for r in rows if in_eval(r) and r["name"] not in DROPPED_WINDOWS]


def cell_features(rows: list[dict]) -> tuple[list[str], dict[str, np.ndarray]]:
    """Per-cell window counts by DFMC-value bin, state, month and year."""
    values = np.array([float(r["dfmc_value"]) for r in rows])
    edges = np.quantile(values, np.linspace(0, 1, 41)[1:-1])
    cells = sorted({r["split_cell"] for r in rows})
    states = sorted({"|".join(r["states"]) for r in rows})
    years = sorted({r["sampling_date"][:4] for r in rows})
    index = {c: i for i, c in enumerate(cells)}
    feat = {
        "value": np.zeros((len(cells), len(edges) + 1)),
        "state": np.zeros((len(cells), len(states))),
        "month": np.zeros((len(cells), 12)),
        "year": np.zeros((len(cells), len(years))),
    }
    for r in rows:
        c = index[r["split_cell"]]
        feat["value"][
            c, np.searchsorted(edges, float(r["dfmc_value"]), side="right")
        ] += 1
        feat["state"][c, states.index("|".join(r["states"]))] += 1
        feat["month"][c, int(r["sampling_date"][5:7]) - 1] += 1
        feat["year"][c, years.index(r["sampling_date"][:4])] += 1
    return cells, feat


def anneal(
    cells: list[str], feat: dict[str, np.ndarray], seed: int, steps: int = 60000
) -> tuple[float, np.ndarray]:
    """One annealing run; returns (cost, split index per cell) of its best feasible state."""
    size = feat["state"].sum(1)
    ref = {k: v.sum(0) / v.sum() for k, v in feat.items()}
    fixed = np.array([c in FIXED_TRAIN_CELLS for c in cells])

    def split_cost(sums: dict[str, np.ndarray], n: float) -> float:
        if n == 0:
            return 10.0
        cost = (
            WEIGHTS["value"] * np.abs(np.cumsum(sums["value"] / n - ref["value"])).max()
        )
        for k in ("state", "month", "year"):
            cost += WEIGHTS[k] * 0.5 * np.abs(sums[k] / n - ref[k]).sum()
        return cost

    def total_cost(sums: list[dict], ns: list[float]) -> float:
        cost = 0.5 * split_cost(sums[0], ns[0])
        for s in (1, 2):
            cost += split_cost(sums[s], ns[s])
            cost += 0.05 * max(0.0, abs(ns[s] - TARGET) - TOLERANCE)
        return cost

    def move(
        sums: list[dict], ns: list[float], assign: np.ndarray, c: int, s: int
    ) -> None:
        o = assign[c]
        for k in feat:
            sums[o][k] = sums[o][k] - feat[k][c]
            sums[s][k] = sums[s][k] + feat[k][c]
        ns[o] -= size[c]
        ns[s] += size[c]
        assign[c] = s

    rng = np.random.default_rng(seed)
    assign = rng.choice(3, len(cells), p=[0.56, 0.22, 0.22])
    assign[fixed] = 0
    sums = [{k: feat[k][assign == s].sum(0) for k in feat} for s in range(3)]
    ns = [float(size[assign == s].sum()) for s in range(3)]
    current = total_cost(sums, ns)
    best = (np.inf, assign.copy())
    free = np.where(~fixed)[0]
    for t in range(steps):
        temperature = 0.05 * 1e-3 ** (t / steps)
        if rng.random() < 0.5:
            c = rng.choice(free)
            changes = [(c, rng.choice([s for s in range(3) if s != assign[c]]))]
        else:
            a, b = rng.choice(free, 2, replace=False)
            if assign[a] == assign[b]:
                continue
            changes = [(a, assign[b]), (b, assign[a])]
        undo = [(c, assign[c]) for c, _ in changes]
        for c, s in changes:
            move(sums, ns, assign, c, s)
        cost = total_cost(sums, ns)
        if cost <= current or rng.random() < np.exp((current - cost) / temperature):
            current = cost
            feasible = all(abs(ns[s] - TARGET) <= TOLERANCE for s in (1, 2))
            if feasible and cost < best[0]:
                best = (cost, assign.copy())
        else:
            for c, s in reversed(undo):
                move(sums, ns, assign, c, s)
    return best


def main() -> None:
    """CLI entry point."""
    rows = load_rows()
    cells, feat = cell_features(rows)
    runs = sorted(
        ((*anneal(cells, feat, seed), seed) for seed in range(24)), key=lambda r: r[0]
    )
    cost, assign, seed = runs[0]
    result = {
        "seed": int(seed),
        "cost": round(float(cost), 6),
        "dropped_windows": DROPPED_WINDOWS,
        "fixed_train_cells": FIXED_TRAIN_CELLS,
        **{
            split: sorted(c for c, a in zip(cells, assign) if a == i)
            for i, split in enumerate(SPLITS)
            if split != "train"
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=1) + "\n")
    windows = {
        split: int(feat["state"][assign == i].sum()) for i, split in enumerate(SPLITS)
    }
    print(f"seed {seed}, cost {cost:.4f}, windows {windows}; wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
