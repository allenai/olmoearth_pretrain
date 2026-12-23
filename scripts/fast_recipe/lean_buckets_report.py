r"""Shape-distribution report for the lean bucket presets and curricula (CPU, seconds).

For each bucket of a preset: patch size, grid, timesteps, location-query patch size,
static encoder/decoder token bounds (``token_bounds`` with the v1.3 tokenization and
masking), the per-step time measured on an H100 by ``lean_bench.py`` (``--timing`` JSONs;
buckets missing from them can be given an estimate with ``--estimate``), and the sampling
probability. Then the share of steps, samples and GPU time per patch size and per
eval-likeness class, and for each curriculum in ``lean.curriculum.CURRICULA`` the mixture
against the time progress: group shares, mean step time, samples/s, and the whole-run
totals (steps are spread over the wall-clock budget, so the share of a run's steps at
progress ``p`` is proportional to ``1 / step_time(p)``).

Usage (from the repo root; ``name@batch=json``: a timing set measured at that global
batch, the first one also sets the samples columns)::

    python scripts/fast_recipe/lean_buckets_report.py \
        --timing vitb@64=/weka/.../runs/fact/fr_fact_bench_v1/v13_b64.json \
        --timing vits_exact@128=/weka/.../runs/fact/fr_fact2_bench_v3/vs_exact.json \
        --preset v13_like --preset v13_like_eval \
        --estimate vitb:ps1_g16_t12_q1_b8=225 --estimate vitb:ps2_g8_t12_q1_b32=135
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_bench  # noqa: E402
import numpy as np  # noqa: E402
import recipe_common as rc  # noqa: E402

from olmoearth_pretrain.data.constants import MAX_SEQUENCE_LENGTH  # noqa: E402
from olmoearth_pretrain.train.lean.buckets import (  # noqa: E402
    BUCKET_PRESETS,
    EncodableUnit,
    LeanBucket,
    TokenBounds,
    token_bounds,
)
from olmoearth_pretrain.train.lean.curriculum import (  # noqa: E402
    CURRICULA,
    EVAL_PATCH_SIZES,
    EVAL_PIXELS,
    BucketSchedule,
    is_eval_geometry,
    is_eval_like,
    patch_size_group,
)
from olmoearth_pretrain.train.lean.gpu_batch import build_layouts  # noqa: E402

MT = ["sentinel2_l2a", "sentinel1", "landsat"]
PROGRESS_ROWS = (0.0, 0.25, 0.5, 0.7, 0.75, 0.8, 1.0)


def bounds_fn() -> Any:
    """``bucket -> TokenBounds`` with the v1.3 tokenization and masking."""
    common = lean_bench.common_components("lean_buckets_report")
    strategy = rc.v13.build_dataloader_config(common).masking_config.build()
    layouts = build_layouts(
        common.training_modalities,
        MT,
        list(strategy.only_decode_modalities),
        common.tokenization_config,
        [],
    )
    encodable = [
        EncodableUnit(m.name, k, m.multitemporal)
        for m in layouts
        if not m.decode_only
        for k in range(m.num_bandsets)
    ]
    decode_only = {
        m.name: (m.multitemporal, m.num_bandsets) for m in layouts if m.decode_only
    }

    def bounds(bucket: LeanBucket) -> TokenBounds:
        return token_bounds(
            bucket,
            encodable,
            {
                n: ((bucket.timesteps if mt else 1), nb)
                for n, (mt, nb) in decode_only.items()
            },
            strategy.encode_ratio,
            strategy.decode_ratio,
        )

    return bounds


def eval_class(bucket: LeanBucket) -> str:
    """The most eval-like class a bucket reaches (see the report's legend)."""
    if bucket.patch_size not in EVAL_PATCH_SIZES:
        return "other ps"
    if bucket.timesteps != MAX_SEQUENCE_LENGTH:
        return "eval ps"
    if bucket.query_patch_size != 1:
        return "eval ps + 12 t"
    if bucket.pixels != EVAL_PIXELS:
        return "eval ps + 12 t + px queries"
    return "eval geometry"


EVAL_CLASSES = (
    "other ps",
    "eval ps",
    "eval ps + 12 t",
    "eval ps + 12 t + px queries",
    "eval geometry",
)


class Timing:
    """Per-bucket ms per step of one model/setting, measured at one global batch."""

    def __init__(self, name: str, batch: int, ms: dict[str, float]) -> None:
        """Store the table."""
        self.name = name
        self.batch = batch
        self.ms = ms
        # Buckets whose ms come from the linear cost model (--fill-linear).
        self.estimated: set[str] = set()

    def fill_linear(self, buckets: list[LeanBucket], bounds: Any) -> None:
        """Estimate the missing full-batch buckets with a linear cost model.

        ``ms ~ a + b * encoder bound + c * decoder bound + d * location queries``,
        fitted on this timing's measured full-batch buckets (on ``v13_like`` with the
        ViT-B tables: RMSE ~1.5 ms, worst 4.4 ms). Not for reduced-batch or very long
        (quadratic-attention) shapes such as the 16x16 px ps1 bucket.
        """

        def features(b: LeanBucket) -> list[float]:
            bd = bounds(b)
            return [1.0, bd.encoder, bd.decoder, b.num_location_queries]

        known = {
            str(b): b
            for preset in BUCKET_PRESETS.values()
            for b in preset
            if b.batch_size is None and str(b) in self.ms
        }
        x = np.array([features(b) for b in known.values()])
        y = np.array([self.ms[k] for k in known])
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        for b in buckets:
            if str(b) not in self.ms and b.batch_size is None:
                self.ms[str(b)] = float(np.array(features(b)) @ coef)
                self.estimated.add(str(b))

    def cost(self, buckets: list[LeanBucket]) -> np.ndarray:
        """Ms per step of each bucket (nan where unknown)."""
        return np.array([self.ms.get(str(b), np.nan) for b in buckets])

    def batches(self, buckets: list[LeanBucket]) -> np.ndarray:
        """Samples per step of each bucket at this timing's global batch."""
        return np.array([b.resolved_batch_size(self.batch) for b in buckets], float)


def load_timings(specs: list[str], estimates: list[str]) -> list[Timing]:
    """Timings from ``name@batch=bench.json`` specs plus ``name:bucket=ms`` estimates."""
    out: dict[str, Timing] = {}
    for spec in specs:
        key, path = spec.split("=", 1)
        name, batch = key.split("@", 1)
        data = json.loads(Path(path).read_text())
        if "buckets" in data:  # a lean_bench.py JSON
            ms = {
                k: float(v["lean_ms"])
                for k, v in data["buckets"].items()
                if "lean_ms" in v
            }
        else:  # {"ms": {bucket: ms per step}, ...}
            ms = {k: float(v) for k, v in data["ms"].items()}
        out[name] = Timing(name, int(batch), ms)
    for spec in estimates:
        key, value = spec.split("=", 1)
        name, bucket = key.split(":", 1)
        out[name].ms[bucket] = float(value)
    return list(out.values())


def pct(x: float) -> str:
    """A share as a percentage."""
    return f"{100 * x:.1f}%"


def share_by(
    buckets: list[LeanBucket], weights: np.ndarray, key: Any
) -> dict[Any, float]:
    """Sum of ``weights`` per ``key(bucket)``, normalized."""
    out: dict[Any, float] = {}
    for b, w in zip(buckets, weights):
        out[key(b)] = out.get(key(b), 0.0) + float(w)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def preset_report(
    name: str, buckets: list[LeanBucket], timings: list[Timing], bounds: Any
) -> list[str]:
    """Markdown lines for one preset."""
    lead = timings[0]
    lines = [f"## Preset `{name}` ({len(buckets)} buckets)", ""]
    weights = np.array([b.weight for b in buckets])
    probs = weights / weights.sum()
    batch = lead.batches(buckets)
    cost = {t.name: t.cost(buckets) for t in timings}
    usable = {t: c for t, c in cost.items() if not np.isnan(c).any()}
    missing = sorted(set(cost) - set(usable))
    names = list(usable)
    batches = {t.name: t.batches(buckets) for t in timings}
    header = (
        f"| bucket | ps | grid | px | T | q | queries | enc/dec bound | batch at {lead.batch} "
        "| P(step) | "
        + " | ".join(f"ms {t}" for t in cost)
        + " | "
        + " | ".join(f"rel cost {t}" for t in names)
        + " | "
        + " | ".join(f"time share {t}" for t in names)
        + " |"
    )
    lines += [header, "|" + "---|" * (header.count("|") - 1)]
    mean = {t: float(probs @ c) for t, c in usable.items()}
    for i, b in enumerate(buckets):
        bd = bounds(b)
        ms = " | ".join(
            (
                "-"
                if np.isnan(c[i])
                else ("~" if str(b) in t.estimated else "") + f"{c[i]:.1f}"
            )
            for t, c in zip(timings, cost.values())
        )
        rel = " | ".join(f"{usable[t][i] / mean[t]:.2f}" for t in names)
        share = " | ".join(pct(probs[i] * usable[t][i] / mean[t]) for t in names)
        lines.append(
            f"| {b} | {b.patch_size} | {b.grid} | {b.pixels} | {b.timesteps} | "
            f"{b.query_patch_size} | {b.num_location_queries} | {bd.encoder}/{bd.decoder} | "
            f"{int(batch[i])} | {pct(probs[i])} | {ms} | {rel} | {share} |"
        )
    lines.append("")
    reference = BUCKET_PRESETS["v13_like"]
    ref_probs = np.array([b.weight for b in reference])
    ref_probs = ref_probs / ref_probs.sum()
    for t in names:
        per_step = float(probs @ batches[t])
        line = (
            f"Mean step ({t}): {mean[t]:.1f} ms, {per_step:.1f} samples/step, "
            f"{per_step / mean[t] * 1e3:.0f} samples/s"
        )
        timing = next(x for x in timings if x.name == t)
        ref_cost = timing.cost(reference)
        if not np.isnan(ref_cost).any():
            ref_ms = float(ref_probs @ ref_cost)
            ref_sps = float(ref_probs @ timing.batches(reference)) / ref_ms * 1e3
            line += (
                f"; vs v13_like {mean[t] / ref_ms:.2f}x the step time, "
                f"{per_step / mean[t] * 1e3 / ref_sps:.2f}x the samples/s"
            )
        lines.append(line + ".")
    estimated = sorted(
        {k for t in timings for k in t.estimated if k in map(str, buckets)}
    )
    if estimated:
        lines.append(f"~ = linear cost-model estimate (not measured): {estimated}.")
    if missing:
        lines.append(f"No timing for every bucket in: {missing}.")
    lines.append("")

    def shares_table(key: Any, title: str, order: Any) -> None:
        step = share_by(buckets, probs, key)
        sample = share_by(buckets, probs * batch, key)
        time = {t: share_by(buckets, probs * usable[t], key) for t in names}
        head = (
            f"| {title} | steps | samples at {lead.batch} | "
            + " | ".join(f"time {t}" for t in names)
            + " |"
        )
        lines.extend([head, "|" + "---|" * (head.count("|") - 1)])
        for k in order:
            if k not in step:
                continue
            lines.append(
                f"| {k} | {pct(step[k])} | {pct(sample[k])} | "
                + " | ".join(pct(time[t][k]) for t in names)
                + " |"
            )
        lines.append("")

    shares_table(lambda b: b.patch_size, "patch size", range(1, 9))
    shares_table(
        lambda b: b.timesteps, "timesteps", sorted({b.timesteps for b in buckets})
    )
    shares_table(eval_class, "eval-likeness", EVAL_CLASSES)
    return lines


def curriculum_report(
    preset: str, buckets: list[LeanBucket], timings: list[Timing]
) -> list[str]:
    """Markdown lines: each curriculum's mixture against progress on one preset."""
    lead = timings[0]
    batch = lead.batches(buckets)
    batches = {t.name: t.batches(buckets) for t in timings}
    cost = {t.name: t.cost(buckets) for t in timings}
    cost = {t: c for t, c in cost.items() if not np.isnan(c).any()}
    names = list(cost)
    weights = np.array([b.weight for b in buckets])
    base = weights / weights.sum()
    lines = [f"## Curricula on `{preset}`", ""]
    grid = np.linspace(0.0, 1.0, 1001)

    def group_share(probs: np.ndarray, pred: Any) -> float:
        return float(sum(p for p, b in zip(probs, buckets) if pred(b)))

    fine = lambda b: patch_size_group(b) == "fine"  # noqa: E731
    coarse = lambda b: patch_size_group(b) == "coarse"  # noqa: E731
    full_year = lambda b: b.timesteps == MAX_SEQUENCE_LENGTH  # noqa: E731
    eval_geom = is_eval_geometry
    base_ms = {t: float(base @ c) for t, c in cost.items()}
    for cname, curriculum in CURRICULA.items():
        schedule = BucketSchedule(curriculum, buckets)
        head = (
            "| progress | ps 1-2 | ps 3 | ps >= 4 | 12 t | eval-like (ps 1/2/4, 12 t) | "
            f"eval geometry | samples/step at {lead.batch} | "
            + " | ".join(f"ms/step {t} (vs base)" for t in names)
            + " |"
        )
        lines += [f"### `{cname}`", "", head, "|" + "---|" * (head.count("|") - 1)]
        for p in PROGRESS_ROWS:
            probs = schedule.probs(p)
            ms = " | ".join(
                f"{probs @ c:.1f} ({probs @ c / base_ms[t]:.2f}x)"
                for t, c in cost.items()
            )
            f, c = group_share(probs, fine), group_share(probs, coarse)
            lines.append(
                f"| {p:.2f} | {pct(f)} | {pct(1 - f - c)} | {pct(c)} | "
                f"{pct(group_share(probs, full_year))} | {pct(group_share(probs, is_eval_like))} | "
                f"{pct(group_share(probs, eval_geom))} | {probs @ batch:.1f} | {ms} |"
            )
        lines.append("")
        table = np.stack([schedule.probs(p) for p in grid])  # [P, N]
        for t, c in cost.items():
            step_ms = table @ c  # [P]
            step_density = 1.0 / step_ms  # steps per ms of budget at each progress
            steps = np.trapezoid(step_density, grid)
            base_steps = 1.0 / base_ms[t]
            run_probs = (
                np.trapezoid(table * step_density[:, None], grid, axis=0) / steps
            )
            run_time = np.trapezoid(table * c[None, :] / step_ms[:, None], grid, axis=0)
            samples = np.trapezoid((table @ batches[t]) * step_density, grid)
            base_samples = float(base @ batches[t]) * base_steps
            lines.append(
                f"* {t}: whole run {steps / base_steps:.3f}x the base mixture's steps, "
                f"{samples / base_samples:.3f}x its samples; run shares of steps / GPU time: "
                f"ps 1-2 {pct(group_share(run_probs, fine))} / "
                f"{pct(float(sum(v for v, b in zip(run_time, buckets) if fine(b))))}, "
                f"eval-like {pct(group_share(run_probs, is_eval_like))} / "
                f"{pct(float(sum(v for v, b in zip(run_time, buckets) if is_eval_like(b))))} "
                f"(base: ps 1-2 {pct(group_share(base, fine))} / "
                f"{pct(float(sum(base[i] * c[i] for i, b in enumerate(buckets) if fine(b)) / base_ms[t]))}, "
                f"eval-like {pct(group_share(base, is_eval_like))} / "
                f"{pct(float(sum(base[i] * c[i] for i, b in enumerate(buckets) if is_eval_like(b)) / base_ms[t]))})."
            )
        lines.append("")
    return lines


def main() -> None:
    """Print (and optionally write) the report."""
    p = argparse.ArgumentParser()
    p.add_argument("--preset", action="append", default=[])
    p.add_argument("--timing", action="append", default=[], help="name=bench.json")
    p.add_argument(
        "--estimate", action="append", default=[], help="name:bucket=ms (no bench)"
    )
    p.add_argument(
        "--fill-linear",
        action="append",
        default=[],
        help="timing name: estimate its missing full-batch buckets (linear model)",
    )
    p.add_argument("--out", default=None)
    args = p.parse_args()
    timings = load_timings(args.timing, args.estimate)
    bounds = bounds_fn()
    wanted = [
        b for preset in args.preset or ["v13_like"] for b in BUCKET_PRESETS[preset]
    ]
    for timing in timings:
        if timing.name in args.fill_linear:
            timing.fill_linear(wanted, bounds)
    lines: list[str] = []
    for preset in args.preset or ["v13_like"]:
        buckets = list(BUCKET_PRESETS[preset])
        lines += preset_report(preset, buckets, timings, bounds)
        lines += curriculum_report(preset, buckets, timings)
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
