"""GPU probe of the lean step's aux-head cost (fast-recipe code review P2).

Builds a recipe configuration exactly as a run does (its ``FR_*`` environment through
``recipe_common`` / ``lean_common`` and the recipe module's model; the real loader with
its side/row layers and timeline inputs; CUDA graphs, ``compile_glue``, bf16), prepares
the given buckets (warm-up + capture) and, per bucket, times graph replays of one real
batch (CUDA events), then runs one eager step from a fixed seed and saves its metric
vector and gradients (to compare variants). Variants are separate processes (the P2
switches ``FR_P2_COMPILE_TERMS`` / ``FR_P2_FP32_BINS`` are read at build time).

    python scripts/fast_recipe/aux_term_bench.py --out DIR/base.json --buckets ps1_g4_t12_q1
    python scripts/fast_recipe/aux_term_bench.py --compare DIR/base.json DIR/p2.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

log = logging.getLogger("aux_term_bench")


def find_step(loader: Any, index: int) -> int:
    """The first epoch step that draws bucket ``index`` from its own source."""
    bucket = loader.buckets[index]
    for step in range(loader.total_batches):
        drawn, _ = loader.draw_bucket(step, loader.step_rng(step))
        if drawn == index and loader.step_source(bucket, step) == bucket.source:
            return step
    raise AssertionError(f"no step of {bucket}")


def month_slot_counts(loader: Any, steps: int) -> int:
    """Most valid stored slots of one calendar month in a row (timeline inputs)."""
    worst = 0
    for step in range(steps):
        batch = loader._make_batch(step).data
        if batch.timeline_valid is None:
            return -1
        valid = batch.timeline_valid.numpy()  # [B, M, 12]
        month = batch.timeline_month.numpy()
        for m in range(12):
            worst = max(worst, int(((month == m) & valid).sum(-1).max()))
    return worst


def run(args: argparse.Namespace) -> None:
    import lean_bench as lb
    import lean_common as lc

    recipe = importlib.import_module(args.module)
    cuda = not args.cpu
    device = torch.device("cuda", 0) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    common = lb.common_components("aux_term_bench")
    torch.manual_seed(0)
    model = recipe.build_model_config(common).build().to(device)
    config = lc.build_train_module_config(common, args.batch, recipe.LR, recipe.WARMUP)
    config.scheduler = None
    config.dp_config = None
    if not cuda:
        # Smoke test of the script: eager fp32 CPU steps (timings meaningless).
        config.compile_model = False
        config.compile_glue = False
        config.autocast_precision = None
        config.cuda_graphs = False
    loader_config = lc.build_dataloader_config(common, args.batch)
    loader = loader_config.build(lc.build_dataset_config(common).build())
    loader.reshuffle(1)
    module = config.build(model, device=device)
    module._trainer = lb.StubTrainer(loader)
    module.attach_lean_loader(loader)
    names = [str(b) for b in loader.buckets]
    out: dict[str, Any] = {
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith("FR_") and "TOKEN" not in k and "KEY" not in k
        },
        "gpu": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": torch.__version__,
        "buckets": {},
    }
    if args.month_check_steps:
        out["max_valid_slots_per_month"] = month_slot_counts(
            loader, args.month_check_steps
        )
        log.info(f"max valid slots per month: {out['max_valid_slots_per_month']}")
    arrays: dict[str, np.ndarray] = {}
    for name in args.buckets.split(","):
        index = names.index(name)
        t0 = time.monotonic()
        state = module._state(index)
        prep_s = time.monotonic() - t0
        batch = loader._make_batch(find_step(loader, index))
        tensors = batch.data.tensors()
        for key, tensor in tensors.items():
            state.inputs[key].copy_(tensor)
        windows = []
        if cuda:
            torch.cuda.synchronize()
            assert state.graph is not None
            for _ in range(args.warmup):
                state.graph.replay()
            torch.cuda.synchronize()
            for _ in range(args.windows):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.steps):
                    state.graph.replay()
                end.record()
                torch.cuda.synchronize()
                windows.append(start.elapsed_time(end) / args.steps)
        else:
            t1 = time.monotonic()
            module._step(state)
            windows.append((time.monotonic() - t1) * 1000)
        # One eager step from a fixed seed (the same compiled code and draws).
        values = []
        for repeat in range(2):
            torch.manual_seed(1234)
            module._step(state)
            if cuda:
                torch.cuda.synchronize()
            values.append(state.out.float().cpu().numpy().copy())
            if repeat == 0:
                assert module._grad_params is not None
                pnames = {id(q): n for n, q in module.model.named_parameters()}
                for p in module._grad_params:
                    arrays[f"{name}/grad/{pnames[id(p)]}"] = (
                        p.grad.float().cpu().numpy().copy()
                    )
        arrays[f"{name}/metrics"] = values[0]
        out["buckets"][name] = {
            "prepare_s": prep_s,
            "replay_ms_windows": windows,
            "replay_ms_median": float(np.median(windows)),
            "metric_names": state.metric_names,
            "eager_repeat_max_abs_diff": float(np.abs(values[0] - values[1]).max()),
        }
        log.info(f"{name}: replay {np.median(windows):.3f} ms ({windows})")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    np.savez(args.out[: -len(".json")] + ".npz", **arrays)


def compare(a_path: str, b_path: str) -> None:
    a, b = json.load(open(a_path)), json.load(open(b_path))
    na = np.load(a_path[: -len(".json")] + ".npz")
    nb = np.load(b_path[: -len(".json")] + ".npz")
    result: dict[str, Any] = {}
    for name, entry in a["buckets"].items():
        other = b["buckets"].get(name)
        if other is None:
            continue
        metrics_a, metrics_b = na[f"{name}/metrics"], nb[f"{name}/metrics"]
        diff = np.abs(metrics_a - metrics_b)
        worst_metric = entry["metric_names"][int(diff.argmax())]
        gdiff, gname, grel = 0.0, "", 0.0
        for key in na.files:
            if key.startswith(f"{name}/grad/") and key in nb.files:
                d = float(np.abs(na[key] - nb[key]).max())
                if d > gdiff:
                    gdiff, gname = d, key
                    grel = d / max(float(np.abs(na[key]).max()), 1e-30)
        result[name] = {
            "replay_ms_a": entry["replay_ms_median"],
            "replay_ms_b": other["replay_ms_median"],
            "gain_ms": entry["replay_ms_median"] - other["replay_ms_median"],
            "metric_max_abs_diff": float(diff.max()),
            "metric_worst": worst_metric,
            "grad_max_abs_diff": gdiff,
            "grad_worst": gname,
            "grad_worst_rel": grel,
            "eager_repeat_noise_a": entry["eager_repeat_max_abs_diff"],
        }
    print(json.dumps(result, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", default="lean_v13_small")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--buckets", default="ps1_g4_t12_q1")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--windows", type=int, default=5)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--month-check-steps", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--compare", nargs=2, default=None)
    p.add_argument("--cpu", action="store_true", help="smoke test (eager, CPU)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.compare:
        compare(*args.compare)
    else:
        assert args.out and args.out.endswith(".json")
        run(args)


if __name__ == "__main__":
    main()
