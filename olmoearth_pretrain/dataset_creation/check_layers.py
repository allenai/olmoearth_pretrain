"""Check that every window of an rslearn dataset has its layers.

rslearn has no status command, and ``prepare`` / ``materialize`` log a window
that fails and carry on, so a job can end without error with windows left
undone. This prints, per layer, how many windows are prepared (the layer is in
the window's ``items.json``; layers without a data source count as prepared)
and materialized (every mosaic carries rslearn's ``completed`` marker), and how
many windows got each number of mosaics. It exits 1 when a window is not done
for ``--stage``; rerunning the same rslearn command then picks up only those
windows.

Usage::

    python -m olmoearth_pretrain.dataset_creation.check_layers --root DIR [--stage prepare]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from rslearn.dataset import Dataset, Window
from upath import UPath


def window_layers(window: Window, layers: dict) -> dict[str, tuple[int | None, bool]]:
    """Mosaic count and completion of every layer of one window.

    Args:
        window: The window.
        layers: The dataset's layer configs.

    Returns:
        ``{layer: (mosaics, materialized)}``; ``mosaics`` is None when the layer
        is not prepared, and 1 for a layer without a data source.
    """
    datas = window.load_layer_datas()
    completed = set(window.list_completed_layers())
    out = {}
    for name, config in layers.items():
        if config.data_source is None:
            out[name] = (1, (name, 0) in completed)
        elif name not in datas:
            out[name] = (None, False)
        else:
            n = len(datas[name].serialized_item_groups)
            out[name] = (n, all((name, k) in completed for k in range(n)))
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="rslearn dataset root")
    ap.add_argument("--group", default=None, help="only this window group")
    ap.add_argument(
        "--stage", choices=("prepare", "materialize"), default="materialize"
    )
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    dataset = Dataset(UPath(args.root))
    windows = dataset.load_windows(groups=[args.group] if args.group else None)
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda w: window_layers(w, dataset.layers), windows))
    print(f"{len(windows)} windows in {args.root}")
    print(
        f"{'layer':12s} {'prepared':>9s} {'materialized':>13s}  windows per mosaic count"
    )
    incomplete = False
    for name in dataset.layers:
        counts = Counter(row[name][0] for row in rows)
        prepared = len(rows) - counts.pop(None, 0)
        materialized = sum(row[name][1] for row in rows)
        histogram = " ".join(f"{k}:{counts[k]}" for k in sorted(counts))
        print(f"{name:12s} {prepared:9d} {materialized:13d}  {histogram}")
        done = materialized if args.stage == "materialize" else prepared
        incomplete |= done < len(rows)
    if incomplete:
        print(f"INCOMPLETE: rerun rslearn dataset {args.stage} on {args.root}")
        sys.exit(1)


if __name__ == "__main__":
    main()
