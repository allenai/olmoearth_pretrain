"""Score final (or screening) evals against the reference, in the PR #707 format.

    python scripts/fast_recipe/score.py ARM [ARM ...] [--configs all|screen|screen2] [--cache F]
    python scripts/fast_recipe/score.py --list [--project P]   # finished eval sets per project

ARM is a run-name prefix, optionally with its W&B project: ``fr_small_s0`` or
``josiahs_fast_recipe:fr_small_s0``. An arm's runs are every finished run in group
final_evals / screen_evals of that project named ``<prefix>_p<i>``, ``<prefix>_one``,
``<prefix>_pixel``, ``<prefix>_screen``, ``<prefix>_screen2`` or ``<prefix>_screen2x``
(``_test`` names are skipped unless --test);
later runs win per metric, so a ``screen`` run plus a ``screen2x`` run make a full
``screen2``. Several ARMs are also averaged (e.g. two seeds: pass = 2-seed mean >= 65.3).
``--configs screen`` / ``screen2`` score that subset and add its predicted 32-config mean
(eval_bins.SCREENS), shown only when all its configs are present.

The reference is ``final_stack10b_*`` (v13_speedup_full_stack10_b, W&B
josiahs_v1_3_full_validation/ugufln9r at step 667,200: 65.61); ``final_refv2_*``
(rpjc5up2: 65.73) is shown for context. Each config is scored on its headline
``eval/<config>`` key (not the ``_aeftrial_*`` balanced trials), mean x100.
Ethiopia's headline kNN is noise (val split 849/9/13/107 per class), so its balanced
trials (mean of ridge/knn5/knn20 over its 4 configs) are printed beside it.
1.4 points is the per-config gap between two seeds at 30k steps.
"""

import argparse
import collections
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_bins import FINAL_TASKS, SCREENS  # noqa: E402

ENTITY = "eai-ai2"
REF_PROJECT = "josiahs_v1_3_full_validation"
DEFAULT_PROJECT = "josiahs_fast_recipe"
REFERENCE = f"{REF_PROJECT}:final_stack10b"
CONTEXT = f"{REF_PROJECT}:final_refv2"
GROUPS = ("final_evals", "screen_evals")
SEED_GAP = 1.4  # points
# Run-name suffixes of one arm's eval jobs (launch_final_evals.sh --bins ...).
RUN_KINDS = r"p\d+|one|pixel|screen|screen2|screen2x|screen3|pastis"
FAMILY_LABELS = {
    "ethiopia_crops": "Ethiopia crops",
    "m-eurosat": "EuroSAT",
    "pastis": "PASTIS",
    "glance": "GLANCE",
    "us_trees": "US trees",
    "canada_crops_fine": "Canada crops, fine",
    "descals": "Descals",
    "africa_crop_mask": "Africa crop mask",
    "canada_crops_coarse": "Canada crops, coarse",
    "lcmap_lu": "LCMAP land use",
}


def family(config: str) -> str:
    """Task family of a config name (pastis_year_aligned_* and catalog pastis -> PASTIS)."""
    if config in ("pastis", "m-eurosat"):
        return config
    return config.split("_year_aligned")[0]


def short(config: str) -> str:
    """Config name without the shared year-aligned/S1+S2+Landsat infix."""
    return config.replace("_year_aligned_ws16_", " ").replace(
        "_sentinel1_sentinel2_landsat", ""
    )


class Store:
    """W&B summaries of finished eval runs, optionally cached in a JSON file."""

    def __init__(self, cache: str | None, refresh: bool):
        """Load the cache unless ``refresh``."""
        self.cache = cache
        self.data: dict = {}
        if cache and Path(cache).exists() and not refresh:
            self.data = json.load(open(cache))
        self._api = None
        # {project: run-name prefixes}: when set, only those runs are fetched (and not cached).
        self.prefixes: dict[str, set[str]] = collections.defaultdict(set)

    @property
    def api(self):
        """The W&B API, created on first use."""
        if self._api is None:
            import wandb

            self._api = wandb.Api(timeout=180)
        return self._api

    def _runs(self, path: str, filters: dict):
        """The runs listing with each run's summary (one query per page, not per run).

        wandb >= 0.21 lists runs lazily by default: reading ``summary`` then fetches each
        run on its own.
        """
        try:
            return self.api.runs(path, filters=filters, lazy=False)
        except TypeError:  # an older wandb: listings always carry the summary
            return self.api.runs(path, filters=filters)

    def project_runs(self, project: str) -> list[dict]:
        """Finished eval runs in the project's eval groups: name, id, created, metrics."""
        if project in self.data:
            return self.data[project]
        names = sorted(self.prefixes.get(project, ()))
        out = []
        for group in GROUPS:
            filters: dict = {"group": group}
            if names:
                alts = "|".join(re.escape(n) for n in names)
                filters["display_name"] = {"$regex": f"^({alts})_"}
            for r in self._runs(f"{ENTITY}/{project}", filters):
                if r.state != "finished":
                    continue
                # A full (lazy=False) listing carries the summary, as a JSON string.
                summary = r.summary._json_dict
                if isinstance(summary, str):
                    try:
                        summary = json.loads(summary)
                    except ValueError:
                        summary = self.api.run("/".join(r.path)).summary._json_dict
                out.append(
                    {
                        "name": r.name,
                        "id": r.id,
                        "group": group,
                        "created": r.created_at,
                        "eval": {
                            k: v
                            for k, v in summary.items()
                            if k.startswith("eval/") and isinstance(v, int | float)
                        },
                    }
                )
        self.data[project] = out
        if self.cache and not names:
            json.dump(self.data, open(self.cache, "w"))
        return out


def arm_metrics(store: Store, arm: str, test: bool) -> tuple[str, dict, list[str]]:
    """(label, {eval key: value}, run names) for ``[project:]prefix``."""
    project, _, prefix = arm.rpartition(":")
    project = project or DEFAULT_PROJECT
    suffix = "_test" if test else ""
    pat = re.compile(rf"^{re.escape(prefix)}_({RUN_KINDS}){suffix}$")
    runs = sorted(
        (r for r in store.project_runs(project) if pat.match(r["name"])),
        key=lambda r: r["created"],
    )
    metrics: dict = {}
    for r in runs:  # later runs win
        metrics.update(r["eval"])
    return prefix, metrics, [f"{r['name']}({r['id']})" for r in runs]


def headline(metrics: dict, configs) -> dict:
    """{config: headline score x100} for the configs present."""
    return {c: metrics[f"eval/{c}"] * 100 for c in configs if f"eval/{c}" in metrics}


def ethiopia_trials(metrics: dict) -> float | None:
    """Mean balanced-trial score x100 over Ethiopia's configs and ridge/knn5/knn20."""
    vals = [
        v * 100
        for k, v in metrics.items()
        if k.startswith("eval/ethiopia_crops")
        and "_aeftrial_" in k
        and not k.startswith("eval/test/")
    ]
    return st.mean(vals) if vals else None


def main() -> int:
    """Print the comparison."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("arms", nargs="*")
    p.add_argument("--configs", choices=("all", *SCREENS), default="all")
    p.add_argument("--ref", default=REFERENCE, help="[project:]prefix of the reference")
    p.add_argument(
        "--context",
        default=CONTEXT,
        help="[project:]prefix shown for context ('' for none)",
    )
    p.add_argument(
        "--test", action="store_true", help="score the *_test runs' headline (val) keys"
    )
    p.add_argument("--cache", help="JSON cache of W&B summaries (read if present)")
    p.add_argument("--refresh", action="store_true", help="ignore the cache's contents")
    p.add_argument(
        "--list", action="store_true", help="list eval sets (prefixes) per project"
    )
    p.add_argument("--project", default=DEFAULT_PROJECT, help="for --list")
    a = p.parse_args()
    store = Store(a.cache, a.refresh)

    if a.list:
        sets = collections.defaultdict(set)
        for r in store.project_runs(a.project):
            m = re.match(rf"^(.*)_({RUN_KINDS})(_test)?$", r["name"])
            if m:
                sets[m.group(1)].update(
                    c for c in FINAL_TASKS if f"eval/{c}" in r["eval"]
                )
        for prefix, cs in sorted(sets.items()):
            print(f"{a.project}:{prefix}  {len(cs)}/32 configs")
        return 0
    if not a.arms:
        p.error("give at least one ARM (or --list)")

    if not a.cache:  # fetch only the runs this comparison needs
        for arm in (*a.arms, a.ref, a.context):
            if arm:
                project, _, prefix = arm.rpartition(":")
                store.prefixes[project or DEFAULT_PROJECT].add(prefix)
    screen_fit = None if a.configs == "all" else SCREENS[a.configs][1]
    configs = list(FINAL_TASKS if a.configs == "all" else SCREENS[a.configs][0])
    ref_label, ref_m, ref_runs = arm_metrics(store, a.ref, test=False)
    ref = headline(ref_m, configs)
    if len(ref) != len(configs):
        print(
            f"reference {a.ref} has {len(ref)}/{len(configs)} configs; runs {ref_runs}"
        )
        return 1
    ctx = None
    if a.context:
        _, ctx_m, _ = arm_metrics(store, a.context, test=False)
        ctx = (a.context.rpartition(":")[2], headline(ctx_m, configs), ctx_m)

    arms = []
    for arm in a.arms:
        label, m, runs = arm_metrics(store, arm, a.test)
        h = headline(m, configs)
        missing = [c for c in configs if c not in h]
        print(f"{label}: {len(runs)} runs {runs}")
        if missing:
            print(
                f"  MISSING {len(missing)}/{len(configs)} configs: {[short(c) for c in missing]}"
            )
        arms.append((label, h, m))
    if len(arms) > 1:
        common = [c for c in configs if all(c in h for _, h, _ in arms)]
        mean_h = {c: st.mean(h[c] for _, h, _ in arms) for c in common}
        merged = {}
        for _, _, m in arms:
            for k, v in m.items():
                merged.setdefault(k, []).append(v)
        arms.append(
            (
                f"mean of {len(arms)}",
                mean_h,
                {k: st.mean(v) for k, v in merged.items() if len(v) == len(arms)},
            )
        )

    n = len(configs)
    print(
        f"\nReference: {ref_label} (v13_speedup_full_stack10_b, step 667,200). {n} configs, headline keys, x100."
    )
    if screen_fit is not None:
        b0, b1 = screen_fit
        print(
            f"{a.configs}: predicted 32-config mean = {b0:.3f} + {b1:.4f} x {a.configs} mean"
        )
    print()
    hdr = "| | {n}-config mean | Diff from `stack10_b` | Within 1.4 | Worse by >1.4 | Better by >1.4 |"
    if screen_fit is not None:
        hdr += " Predicted 32-config mean |"
    print(hdr.format(n=n))
    print("|---" * (hdr.count("|") - 1) + "|")
    rows = []
    if ctx is not None and len(ctx[1]) == n:
        rows.append((f"`{ctx[0]}` (rpjc5up2, context)", ctx[1]))
    rows.append(("`stack10_b` (reference)", ref))
    rows += [(f"`{label}`", h) for label, h, _ in arms]
    for label, h in rows:
        cs = [c for c in configs if c in h]
        if not cs:
            print(f"| {label} | – | – | – | – | – |")
            continue
        mean = st.mean(h[c] for c in cs)
        d = [h[c] - ref[c] for c in cs]
        within = sum(abs(x) <= SEED_GAP for x in d)
        worse = sum(x < -SEED_GAP for x in d)
        better = sum(x > SEED_GAP for x in d)
        flag = "" if len(cs) == n else f" ({len(cs)}/{n} configs)"
        line = f"| {label} | {mean:.2f}{flag} | {mean - st.mean(ref[c] for c in cs):+.2f} | {within} of {len(cs)} ({sum(x >= 0 for x in d)} at or above) | {worse} | {better} |"
        if screen_fit is not None:
            pred = screen_fit[0] + screen_fit[1] * mean
            line += f" {pred:.2f} |" if len(cs) == n else " – (incomplete) |"
        print(line)
    if a.configs == "all":
        no_eth = [c for c in configs if family(c) != "ethiopia_crops"]
        for label, h, _ in arms:
            cs = [c for c in no_eth if c in h]
            if cs:
                d = st.mean(h[c] - ref[c] for c in cs)
                within = sum(abs(h[c] - ref[c]) <= SEED_GAP for c in cs)
                print(
                    f"| `{label}`, without Ethiopia ({len(cs)} configs) | – | {d:+.2f} | {within} of {len(cs)} | | |"
                )

    # Per task family.
    print(
        "\n| Task | Configs | `stack10_b` | "
        + " | ".join(f"`{label}`" for label, _, _ in arms)
        + " | Diff |"
    )
    print("|---|---|---|" + "---|" * len(arms) + "---|")
    fams = collections.defaultdict(list)
    for c in configs:
        fams[family(c)].append(c)
    last_h = arms[-1][1]
    order = sorted(
        fams,
        key=lambda f: st.mean(last_h[c] - ref[c] for c in fams[f] if c in last_h)
        if any(c in last_h for c in fams[f])
        else 0,
    )
    for f in order:
        cs = fams[f]
        r = st.mean(ref[c] for c in cs)
        cells = []
        for _, h, _ in arms:
            have = [c for c in cs if c in h]
            cells.append(f"{st.mean(h[c] for c in have):.2f}" if have else "–")
        have = [c for c in cs if c in last_h]
        diff = f"{st.mean(last_h[c] - ref[c] for c in have):+.2f}" if have else "–"
        print(
            f"| {FAMILY_LABELS.get(f, f)} | {len(cs)} | {r:.2f} | "
            + " | ".join(cells)
            + f" | {diff} |"
        )
    eth_ref = ethiopia_trials(ref_m)
    if eth_ref is not None and any(family(c) == "ethiopia_crops" for c in configs):
        cells = []
        for _, _, m in arms:
            e = ethiopia_trials(m)
            cells.append(f"{e:.2f}" if e is not None else "–")
        e_last = ethiopia_trials(arms[-1][2])
        diff = f"{e_last - eth_ref:+.2f}" if e_last is not None else "–"
        print(
            f"| Ethiopia, balanced trials (ridge/knn5/knn20) | 4 | {eth_ref:.2f} | "
            + " | ".join(cells)
            + f" | {diff} |"
        )

    # Per config.
    print(
        "\n| Config | `stack10_b` | "
        + " | ".join(f"`{label}`" for label, _, _ in arms)
        + " | Diff |"
    )
    print("|---|---|" + "---|" * len(arms) + "---|")
    for c in sorted(configs):
        cells = [f"{h[c]:.2f}" if c in h else "–" for _, h, _ in arms]
        diff = f"{last_h[c] - ref[c]:+.2f}" if c in last_h else "–"
        mark = " *" if c in last_h and abs(last_h[c] - ref[c]) > SEED_GAP else ""
        print(
            f"| {short(c)} | {ref[c]:.2f} | " + " | ".join(cells) + f" | {diff}{mark} |"
        )
    print(
        "\n* = more than 1.4 points (the per-config gap between two seeds at 30k steps) from the reference."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
