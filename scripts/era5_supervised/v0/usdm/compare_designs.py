"""Compare USDM eval designs (draw x target x readout) on what an eval needs.

Reads ``emb_probe.py`` results of several designs, each a results directory
labelled ``<draw>/<readout>`` (e.g. ``u0/last4=probe_results_u0_last4``), and
prints for every (design, task), at the task's registry probe LR (or
``--lr task=value``):

* ``F`` / ``F_test``: between-arm variance over seed variance of val / test R2
  across the step-50k arms with at least two seeds (how well the design tells
  pretraining recipes apart), with its p-value;
* ``seed_sd`` / ``seed_sd_test``: SD of val / test R2 between the seeds of an
  arm, pooled over the arms;
* ``floor``: the random-init encoders (``init_*``), ``ref``: the reference arm,
  ``gain`` = ref - floor, ``gain_z`` = gain over the two groups' seed SD, and
  ``gain_sd`` / ``gain_sd_test`` = gain over ``seed_sd`` / ``seed_sd_test``;
* ``ridge`` / ``ridge_test`` (``--baselines <draw>=<table>``): val / test R2 of
  the encoder-free ridge regression on the window summaries (``baselines.py``,
  ``window/linear``), fitted on the same train windows: what a simple model
  reaches on that draw and target;
* ``plateau_lr`` and ``F_plateau``: the LR with the best median val R2 over the
  arms and F there, to see whether the registry LR sits off the plateau;
* ``n``: windows used per split (targets undefined on some windows).

Then, per task and readout, the Spearman correlation of arm means between
draws (does the ranking replicate on another sample?), and the correlation of
each design's arm means with the other ERA5 evals: the snow evals and FLUXNET
relative GPP from their probe results at their registry LRs, and the six older
in-loop evals from ``old_evals.json`` (late-window means, by four-digit arm id).

One arm far from the others can carry most of F (the 128-wide encoder of
v1.5 here): ``--exclude-arms`` leaves arms out of every statistic, to read F
among recipes of similar quality.

Usage (repo root)::

    python scripts/era5_supervised/v0/usdm/compare_designs.py \
        --results u0/last4=probe_results_u0_last4 u0/pooled=probe_results_u0 \
                  c0/last4=probe_results_c0_last4 c0/pooled=probe_results_c0 \
        --baselines u0=windows_eval_u0_lags c0=windows_eval_c0 \
        --tasks usdm_dpast26_eval,usdm_dpast52_eval --out designs.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

USDM_ROOT = Path("/weka/dfive-default/rslearn-eai/datasets/usdm")
SNOW_ROOT = Path("/weka/dfive-default/rslearn-eai/datasets/snow")
FLUX_DIR = Path("/weka/dfive-default/rslearn-eai/datasets/fluxnet/probe_results")
OLD_EVALS = Path("/weka/dfive-default/hadriens/scratch/usdm/old_evals.json")
SEED_RE = re.compile(r"_seed\d+$")
# Runs that are pretraining arms: v1.4-v1.6, not the v1.3 curve runs.
ARM_RE = re.compile(r"era5enc_1[4-6]\d\d")
REFERENCE = "era5enc_1601_doyc"
# Other probe-based evals: (label, results dir under its root, task, registry LR).
SNOW_EVALS = (
    ("snow melt dating p30 (last4)", "probe_results_evalx_last4", "snow_sdd_anom_p30_eval", 0.003),
    ("snow melt anomaly l0 (last4)", "probe_results_evalx_last4", "snow_sdd_anom_l0_eval", 0.003),
    ("snow-covered days (pooled)", "probe_results_evalx_mean", "snow_scd_post_eval", 0.1),
)  # fmt: skip
FLUX_EVAL = ("FLUXNET rgpp", "fluxnet_rgpp_eval", 0.03)


def load(results_dir: Path) -> pd.DataFrame:
    """One row per (run, step, task, lr) of a directory of evaluator JSONL files.

    Args:
        results_dir: Directory of ``*.jsonl`` files.

    Returns:
        Columns ``run, step, task, lr, registry, val, test, n_train, n_val,
        n_test`` (R2; ``registry`` marks the record's own probe LR).
    """
    rows = []
    for path in sorted(results_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            n = rec.get("n") or {}
            base = dict(
                run=rec["run"], step=rec["step"], task=rec["task"],
                n_train=n.get("train"), n_val=n.get("val"), n_test=n.get("test"),
            )  # fmt: skip
            val, test = rec.get("val") or {}, rec.get("test") or {}
            rows.append(dict(base, lr=float(rec["probe_lr"]), registry=True,
                             val=val.get("r2"), test=test.get("r2")))  # fmt: skip
            for lr, res in (rec.get("lrsweep") or {}).items():
                v, t = res.get("val") or {}, res.get("test") or {}
                rows.append(dict(base, lr=float(lr), registry=False,
                                 val=v.get("r2"), test=t.get("r2")))  # fmt: skip
    frame = pd.DataFrame(rows)
    return frame.drop_duplicates(["run", "step", "task", "lr", "registry"], keep="last")


def arm_of(run: str) -> str:
    """Arm of a run: its name without the probe suffix and the seed suffix.

    Args:
        run: Run name, e.g. ``era5enc_1601_doyc_seed1_flux``.

    Returns:
        ``era5enc_1601_doyc``.
    """
    return SEED_RE.sub("", re.sub(r"_(flux|reprobe)$", "", run))


def at_lr(frame: pd.DataFrame, task: str, lr: float | None) -> pd.DataFrame:
    """A task's rows at one probe LR.

    Args:
        frame: Output of :func:`load`.
        task: Task name.
        lr: Probe LR read from the sweep (None: each record's own LR).

    Returns:
        The matching rows.
    """
    part = frame[frame["task"] == task]
    if lr is None:
        return part[part["registry"]]
    return part[(~part["registry"]) & np.isclose(part["lr"], lr)]


def arm_rows(values: pd.DataFrame) -> pd.DataFrame:
    """Rows of the pretraining arms at each run's last checkpoint.

    Args:
        values: Rows of one task at one LR.

    Returns:
        Those rows with an ``arm`` column.
    """
    arms = values[values["run"].map(lambda r: bool(ARM_RE.match(r)))]
    arms = arms[(arms["step"] > 0) & ~arms["run"].str.contains("_init")]
    arms = arms[arms.groupby("run")["step"].transform("max") == arms["step"]]
    return arms.assign(arm=arms["run"].map(arm_of))


def f_stat(groups: list[np.ndarray]) -> dict[str, float]:
    """Between-arm over within-arm (seed) variance, arms with >= 2 seeds.

    Args:
        groups: Values per arm.

    Returns:
        ``F``, its p-value, the pooled seed SD and the number of arms.
    """
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 3:
        return dict(F=np.nan, p=np.nan, pooled_sd=np.nan, arms=len(groups))
    n = np.array([len(g) for g in groups])
    means = np.array([g.mean() for g in groups])
    grand = np.average(means, weights=n)
    between = np.sum(n * (means - grand) ** 2) / (len(groups) - 1)
    within = np.sum([((g - g.mean()) ** 2).sum() for g in groups]) / (
        n.sum() - len(groups)
    )
    f = between / within
    return dict(
        F=float(f),
        p=float(stats.f.sf(f, len(groups) - 1, n.sum() - len(groups))),
        pooled_sd=float(np.sqrt(within)),
        arms=len(groups),
    )


def design_row(frame: pd.DataFrame, task: str, lr: float | None) -> tuple[dict, dict]:
    """Summary of one (design, task) and its arm means.

    Args:
        frame: The design's results (:func:`load`).
        task: Task name.
        lr: Probe LR (None: the registry LR of the records).

    Returns:
        ``(summary, {arm: mean val R2})``, the means for arms with >= 2 seeds.
    """
    values = at_lr(frame, task, lr)
    arms = arm_rows(values)
    floor = values[values["run"].str.startswith("init_")]
    ref = arms[arms["arm"] == REFERENCE]
    by_arm = arms.groupby("arm")
    f_val = f_stat([g["val"].to_numpy() for _, g in by_arm])
    f_test = f_stat([g["test"].to_numpy() for _, g in by_arm])
    sweep = arm_rows(frame[(frame["task"] == task) & ~frame["registry"]])
    plateau = sweep.groupby("lr")["val"].median()
    plateau_lr = float(plateau.idxmax()) if len(plateau) else np.nan
    f_plateau = (
        f_stat([g["val"].to_numpy() for _, g in arm_rows(at_lr(frame, task, plateau_lr)).groupby("arm")])
        if len(plateau) else {"F": np.nan}
    )  # fmt: skip

    def mean_sd(part: pd.DataFrame, column: str) -> tuple[float, float]:
        """Mean and seed SD of a column.

        Args:
            part: Rows.
            column: ``val`` or ``test``.

        Returns:
            ``(mean, sd)`` (NaN when missing).
        """
        v = part[column].to_numpy(dtype=float)
        return (
            float(v.mean()) if len(v) else np.nan,
            float(v.std(ddof=1)) if len(v) > 1 else np.nan,
        )

    floor_val, floor_sd = mean_sd(floor, "val")
    ref_val, ref_sd = mean_sd(ref, "val")
    floor_test, _ = mean_sd(floor, "test")
    ref_test, _ = mean_sd(ref, "test")
    used = values.iloc[0] if len(values) else {}
    summary = dict(
        lr=float(values["lr"].iloc[0]) if len(values) else np.nan,
        arms=f_val["arms"], F=f_val["F"], p=f_val["p"], F_test=f_test["F"],
        seed_sd=f_val["pooled_sd"], seed_sd_test=f_test["pooled_sd"],
        floor=floor_val, floor_sd=floor_sd, ref=ref_val, ref_sd=ref_sd,
        gain=ref_val - floor_val,
        gain_z=(ref_val - floor_val) / np.sqrt((floor_sd**2 + ref_sd**2) / 2),
        gain_sd=(ref_val - floor_val) / f_val["pooled_sd"],
        floor_test=floor_test, ref_test=ref_test, gain_test=ref_test - floor_test,
        gain_sd_test=(ref_test - floor_test) / f_test["pooled_sd"],
        best_arm=float(by_arm["val"].mean().max()) if len(arms) else np.nan,
        plateau_lr=plateau_lr, F_plateau=f_plateau["F"],
        n_train=used.get("n_train"), n_val=used.get("n_val"), n_test=used.get("n_test"),
    )  # fmt: skip
    # Arm means of the arms F is computed on (at least two seeds).
    seeded = by_arm["val"].agg(["mean", "size"])
    return summary, seeded.loc[seeded["size"] > 1, "mean"].to_dict()


def reference_evals(
    snow_root: Path, flux_dir: Path, old_evals: Path
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Arm means of the other ERA5 evals.

    Args:
        snow_root: Snow dataset root (probe results under it).
        flux_dir: FLUXNET probe-results directory.
        old_evals: ``old_evals.json`` (in-loop evals by four-digit arm id).

    Returns:
        ``({eval: {arm name: mean}}, {eval: {arm id: mean}})``: the probe-based
        evals by arm name, the older in-loop evals by four-digit id (higher is
        better for every metric). Missing sources are skipped.
    """
    by_name: dict[str, dict[str, float]] = {}
    for label, sub, task, lr in SNOW_EVALS:
        if (snow_root / sub).exists():
            arms = arm_rows(at_lr(load(snow_root / sub), task, lr))
            by_name[label] = arms.groupby("arm")["val"].mean().to_dict()
    if flux_dir.exists():
        label, task, lr = FLUX_EVAL
        frame = load(flux_dir)
        arms = arm_rows(at_lr(frame[frame["run"].str.endswith("_flux")], task, lr))
        by_name[label] = arms.groupby("arm")["val"].mean().to_dict()
    by_id: dict[str, dict[str, float]] = {}
    if old_evals.exists():
        for task, arms_old in json.loads(old_evals.read_text()).items():
            by_id[task] = {
                a: float(np.mean(v["late_mean"])) for a, v in arms_old.items()
            }
    return by_name, by_id


def spearman(a: dict[str, float], b: dict[str, float]) -> tuple[float, int]:
    """Spearman correlation over the keys two dicts share.

    Args:
        a: Values by arm.
        b: Values by arm.

    Returns:
        ``(rho, number of shared arms)`` (NaN under 6 arms).
    """
    common = sorted(set(a) & set(b))
    if len(common) < 6:
        return np.nan, len(common)
    rho = stats.spearmanr([a[k] for k in common], [b[k] for k in common])[0]
    return float(rho), len(common)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", default=str(USDM_ROOT))
    ap.add_argument(
        "--results", nargs="+", required=True, help="<draw>/<readout>=<results dir>"
    )
    ap.add_argument("--tasks", default=None, help="comma list (default: all found)")
    ap.add_argument("--lr", nargs="*", default=[], help="task=lr overrides")
    ap.add_argument("--snow-root", default=str(SNOW_ROOT))
    ap.add_argument("--flux-dir", default=str(FLUX_DIR))
    ap.add_argument("--old-evals", default=str(OLD_EVALS))
    ap.add_argument(
        "--exclude-arms",
        default="",
        help="comma list of arms to leave out (e.g. an outlier)",
    )
    ap.add_argument(
        "--baselines",
        nargs="*",
        default=[],
        help="<draw>=<window table>: add the ridge-on-window-summaries R2 of that table",
    )
    ap.add_argument("--out", default=None, help="also write everything as JSON here")
    args = ap.parse_args()
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_columns", 50)
    root = Path(args.root)
    lrs = {k: float(v) for k, v in (item.split("=") for item in args.lr)}
    excluded = {arm for arm in args.exclude_arms.split(",") if arm}
    ridge: dict[str, dict] = {}
    for item in args.baselines:
        draw, _, table_name = item.partition("=")
        path = root / "meta" / f"baselines_{table_name}.json"
        if path.exists():
            ridge[draw] = json.loads(path.read_text())
    rows, means = [], {}
    for item in args.results:
        label, _, sub = item.partition("=")
        draw, _, readout = label.partition("/")
        frame = load(root / sub)
        frame = frame[~frame["run"].map(arm_of).isin(excluded)]
        tasks = args.tasks.split(",") if args.tasks else sorted(frame["task"].unique())
        for task in tasks:
            if task not in set(frame["task"]):
                continue
            summary, arm_means = design_row(frame, task, lrs.get(task))
            target = re.fullmatch(r"usdm_(.+)_eval", task)
            scores = (
                ridge.get(draw, {}).get(target.group(1), {}).get("window/linear")
                if target
                else None
            )
            if draw in ridge:
                summary["ridge"] = scores["val"] if scores else np.nan
                summary["ridge_test"] = scores["test"] if scores else np.nan
            rows.append(dict(draw=draw, readout=readout, task=task, **summary))
            means[(draw, readout, task)] = arm_means
    table = pd.DataFrame(rows)
    print("== designs (val R2 unless marked test)")
    print(table.round(3).to_string(index=False))

    print("\n== replication: Spearman of arm means between draws")
    replication = []
    keys = sorted(means)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if a[1:] == b[1:]:
                rho, n = spearman(means[a], means[b])
                replication.append(dict(task=a[2], readout=a[1], draw_a=a[0], draw_b=b[0], rho=rho, arms=n))  # fmt: skip
    if replication:
        print(pd.DataFrame(replication).round(2).to_string(index=False))

    by_name, by_id = reference_evals(
        Path(args.snow_root), Path(args.flux_dir), Path(args.old_evals)
    )
    agreement = []
    for key in keys:
        row = dict(draw=key[0], readout=key[1], task=key[2])
        for label, ref in by_name.items():
            row[label], _ = spearman(means[key], ref)
        # The older evals are keyed by four-digit arm id; two arms share 1406,
        # the last in name order stands for it (as in the first read-out).
        ids = {arm.replace("era5enc_", "")[:4]: v for arm, v in sorted(means[key].items())}  # fmt: skip
        for label, ref in by_id.items():
            row[label.replace("_eval", "")], _ = spearman(ids, ref)
        agreement.append(row)
    if by_name or by_id:
        print("\n== rank agreement with the other evals (Spearman over arms)")
        print(pd.DataFrame(agreement).round(2).to_string(index=False))
    if args.out:
        Path(args.out).write_text(json.dumps(dict(
            designs=rows, replication=replication, agreement=agreement,
            arm_means={"|".join(k): v for k, v in means.items()},
        ), indent=1, default=float))  # fmt: skip


if __name__ == "__main__":
    main()
