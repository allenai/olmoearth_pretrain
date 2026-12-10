"""Share out and check the Sentinel imagery of a chip dataset.

Two commands, both used by ``scripts/era5_supervised/v0/imagery/launch_fetch.sh``:

* ``shard`` writes the window names of one share of the dataset to a file, so
  that several ``rslearn dataset materialize`` jobs on different nodes each take
  a disjoint set of windows (``--window $(cat <file>)``).
* ``report`` counts, per Sentinel layer, the windows whose scene search is
  recorded (``rslearn dataset prepare``) and the mosaics that are written
  (``rslearn dataset materialize``). With ``--require`` it exits non-zero while
  that stage is incomplete. rslearn logs a failed search or download and moves
  on, so without this check a rate-limited job ends as if it had succeeded.

A layer is "prepared" for a window once ``items.json`` lists it, even with zero
mosaics (no acquisition in any period). A mosaic is "written" once its layer
folder holds rslearn's ``completed`` marker.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .imagery_chips import S1_LAYER, S2_LAYER

GROUP = "eval"
LAYERS = (S2_LAYER, S1_LAYER)
STAGES = ("prepared", "materialized")


def select_windows(root: Path, group: str, index: int, count: int) -> list[str]:
    """List the windows of one share of a dataset.

    The names are sorted and dealt out in turn, so every share gets about the
    same number of windows and the windows of one site are spread over shares.

    Args:
        root: dataset root.
        group: window group to list.
        index: which share, from 0 to ``count - 1``.
        count: number of shares; 1 lists every window.

    Returns:
        the window names of that share, sorted.
    """
    if not 0 <= index < count:
        raise ValueError(f"share index {index} is outside 0..{count - 1}")
    names = sorted(
        path.name for path in (root / "windows" / group).iterdir() if path.is_dir()
    )
    return names[index::count]


def window_coverage(window_dir: Path) -> dict[str, Any]:
    """Count the prepared and written mosaics of one window.

    Args:
        window_dir: the window's folder.

    Returns:
        ``name`` plus, per Sentinel layer, ``{"mosaics": n, "written": m}``;
        ``mosaics`` is None when the scene search of that layer is not recorded.
    """
    groups: dict[str, int] = {}
    items_path = window_dir / "items.json"
    if items_path.exists():
        try:
            layer_datas = json.loads(items_path.read_text())
        except json.JSONDecodeError:
            # Being rewritten by a running job: count it as not prepared yet.
            layer_datas = []
        for layer_data in layer_datas:
            groups[layer_data["layer_name"]] = len(layer_data["serialized_item_groups"])

    row: dict[str, Any] = {"name": window_dir.name}
    for layer in LAYERS:
        mosaics = groups.get(layer)
        written = 0
        for idx in range(mosaics or 0):
            folder = layer if idx == 0 else f"{layer}.{idx}"
            if (window_dir / "layers" / folder / "completed").exists():
                written += 1
        row[layer] = {"mosaics": mosaics, "written": written}
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-window coverage into one report.

    Args:
        rows: output of ``window_coverage`` for every window checked.

    Returns:
        the number of windows and, per Sentinel layer, the windows not prepared,
        the windows with no mosaic, the mosaics found and written, the windows
        with every mosaic written, and how many windows have each mosaic count.
    """
    report: dict[str, Any] = {"windows": len(rows)}
    for layer in LAYERS:
        prepared = [row[layer] for row in rows if row[layer]["mosaics"] is not None]
        histogram = Counter(entry["mosaics"] for entry in prepared)
        report[layer] = {
            "not_prepared": len(rows) - len(prepared),
            "no_mosaic": histogram.get(0, 0),
            "mosaics": sum(entry["mosaics"] for entry in prepared),
            "mosaics_written": sum(entry["written"] for entry in prepared),
            "windows_complete": sum(
                entry["written"] == entry["mosaics"] for entry in prepared
            ),
            "windows_by_mosaics": {
                str(mosaics): histogram[mosaics] for mosaics in sorted(histogram)
            },
        }
    return report


def stage_complete(report: dict[str, Any], stage: str) -> bool:
    """Tell whether a fetch stage is complete in a coverage report.

    Args:
        report: output of ``summarize``.
        stage: "prepared" (every scene search recorded) or "materialized"
            (also every mosaic written).

    Returns:
        True when nothing of that stage is left to do.
    """
    for layer in LAYERS:
        entry = report[layer]
        if entry["not_prepared"]:
            return False
        if stage == "materialized" and entry["mosaics_written"] < entry["mosaics"]:
            return False
    return True


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=("shard", "report"))
    ap.add_argument("--root", required=True, help="dataset root")
    ap.add_argument("--group", default=GROUP, help="window group")
    ap.add_argument("--index", type=int, default=0, help="which share (from 0)")
    ap.add_argument("--count", type=int, default=1, help="number of shares")
    ap.add_argument("--out", default=None, help="file to write the result to")
    ap.add_argument(
        "--require",
        choices=STAGES,
        default=None,
        help="report: exit 1 while this stage is incomplete",
    )
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    root = Path(args.root)
    names = select_windows(root, args.group, args.index, args.count)
    if args.command == "shard":
        if args.out is None:
            raise SystemExit("shard needs --out")
        Path(args.out).write_text("\n".join(names) + "\n")
        print(f"share {args.index} of {args.count}: {len(names)} windows", flush=True)
        return

    window_dirs = [root / "windows" / args.group / name for name in names]
    with multiprocessing.Pool(args.workers) as pool:
        rows = pool.map(window_coverage, window_dirs, chunksize=16)
    report = summarize(rows)
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.out is not None:
        Path(args.out).write_text(text + "\n")
    if args.require is not None and not stage_complete(report, args.require):
        print(f"INCOMPLETE: not every window is {args.require}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
