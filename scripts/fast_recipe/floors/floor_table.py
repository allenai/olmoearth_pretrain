"""Per-config table of the untrained floors against the reference, as markdown.

    python scripts/fast_recipe/floors/floor_table.py raw=fr_floor_raw stats=fr_floor_stats \
        vit=fr_floor_vit_random [--pixel stats] [--cache F] [--refresh] [--within 2.0]

Each ``label=[project:]prefix`` is an eval set (runs ``<prefix>_one`` / ``_p<i>`` in the
final_evals / screen_evals groups, read like ``score.py``). Prints, per config, the
reference (``final_stack10b``) and each floor's headline score (x100) with its gap, and
for the 26 AEF kNN configs the AEF ridge balanced trial (a linear readout of the same
int8 embeddings); then the 32-config means, the means without Ethiopia, and which
configs each floor gets within ``--within`` points of the reference.

``--pixel LABEL`` marks a per-pixel floor evaluated on ``--bins pixel`` (20 configs): its
12 ps2/ps4 proj128 configs are filled from their ps1 proj128 twin
(``eval_bins.PIXEL_TWIN_OF``) and marked ``‡`` -- exact for the kNN configs, up to the
probe's shuffle RNG for PASTIS.
"""

import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_bins import FINAL_TASKS, PIXEL_TWIN_OF  # noqa: E402
from score import REFERENCE, Store, arm_metrics, family, short  # noqa: E402


def ridge_key(config: str) -> str:
    """W&B key of a config's AEF ridge balanced trial."""
    return f"eval/{config}_aeftrial_ridge"


def main() -> int:
    """Print the tables."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("arms", nargs="+", help="label=[project:]prefix")
    p.add_argument("--cache", help="JSON cache of W&B summaries (read if present)")
    p.add_argument("--refresh", action="store_true", help="ignore the cache's contents")
    p.add_argument("--within", type=float, default=2.0, help="points")
    p.add_argument(
        "--pixel",
        action="append",
        default=[],
        help="label of a per-pixel floor run on --bins pixel (repeatable)",
    )
    a = p.parse_args()
    store = Store(a.cache, a.refresh)

    _, ref_m, _ = arm_metrics(store, REFERENCE, test=False)
    arms = []
    filled: dict[str, set[str]] = {}
    for spec in a.arms:
        label, _, arm = spec.partition("=")
        _, m, runs = arm_metrics(store, arm, test=False)
        print(f"<!-- {label}: {arm} runs {runs} -->")
        m = dict(m)
        filled[label] = set()
        if label in a.pixel:
            for twin, src in PIXEL_TWIN_OF.items():
                if f"eval/{twin}" not in m and f"eval/{src}" in m:
                    filled[label].add(twin)
                    for key in (f"eval/{src}", ridge_key(src)):
                        if key in m:
                            m[key.replace(src, twin)] = m[key]
        arms.append((label, m))
    configs = sorted(FINAL_TASKS)

    def score(m: dict, c: str) -> float | None:
        v = m.get(f"eval/{c}")
        return None if v is None else 100 * v

    def fmt(v: float | None) -> str:
        return "–" if v is None else f"{v:.2f}"

    head = "| Config | Reference |"
    rule = "|---|---|"
    for label, _ in arms:
        head += f" {label} | Δ |"
        rule += "---|---|"
    head += " Ridge trial: reference | " + " | ".join(label for label, _ in arms) + " |"
    rule += "---|" * (len(arms) + 1)
    print(head)
    print(rule)
    for c in configs:
        r = score(ref_m, c)
        row = f"| {short(c)} | {fmt(r)} |"
        for label, m in arms:
            v = score(m, c)
            d = None if v is None or r is None else v - r
            mark = " ✓" if d is not None and d >= -a.within else ""
            twin = "‡" if c in filled[label] else ""
            row += f" {fmt(v)}{twin} | {'–' if d is None else f'{d:+.2f}'}{mark} |"
        cells = [ref_m.get(ridge_key(c))] + [m.get(ridge_key(c)) for _, m in arms]
        row += (
            " " + " | ".join(fmt(None if x is None else 100 * x) for x in cells) + " |"
        )
        print(row)

    print()
    print("| Set | Reference | " + " | ".join(label for label, _ in arms) + " |")
    print("|---|---|" + "---|" * len(arms))
    for name, cs in (
        (f"{len(configs)}-config mean", configs),
        (
            "without Ethiopia",
            [c for c in configs if family(c) != "ethiopia_crops"],
        ),
    ):
        cells = []
        for m in [ref_m] + [m for _, m in arms]:
            have = [score(m, c) for c in cs if score(m, c) is not None]
            n = "" if len(have) == len(cs) else f" ({len(have)}/{len(cs)})"
            cells.append(f"{st.mean(have):.2f}{n}" if have else "–")
        print(f"| {name} | " + " | ".join(cells) + " |")

    print()
    for label, m in arms:
        near = [
            short(c)
            for c in configs
            if score(m, c) is not None
            and score(ref_m, c) is not None
            and score(m, c) >= score(ref_m, c) - a.within  # type: ignore[operator]
        ]
        print(f"- {label}: {len(near)} within {a.within} points: {', '.join(near)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
