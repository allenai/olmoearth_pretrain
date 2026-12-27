"""Throughput profile of a fast recipe's lean step, built exactly as the training job builds it.

Unlike ``lean_speed_bench.py`` (its own loader over the main compact set), this builds the
dataset and loader with the recipe's own ``lean_common`` builders, so every ``FR_*`` flag
applies to the data too (``FR_LEAN_EXTRA_ROWS`` EuroCrops rows and their side layers,
wide buckets, local cache, ...). No olmo-core Trainer (a stub stands in). Phases:

* ``prepare``: the bucket warm-ups (compile) and graph captures, timed (start-up cost);
* ``attrib`` (eager, between warm-up and capture, ``--attrib-buckets``): GPU ms per model
  component (``lean_speed_bench.attribute``);
* ``replay``: per bucket, on one real batch of that bucket: the captured graph alone,
  the optimizer step alone, the full step (input copy + replay + optimizer), and the
  GPU kernel time by category and by kernel family;
* ``optim``: one profiled optimizer step, by kernel;
* ``mixed``: the real loader, steps as the Trainer runs them (``train_batch``,
  ``optim_step``, ``zero_grads``): steps/s, samples/s, loader wait, and a profiled window.

Usage (repo root, with the recipe's FR_* environment)::

    python scripts/fast_recipe/tput_bench.py --batch 256 --lr 3e-4 --out /weka/.../x.json
"""

import argparse
import json
import logging
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_bench as lb  # noqa: E402
import lean_common as lc  # noqa: E402
import lean_speed_bench as lsb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

log = logging.getLogger("tput_bench")


def kernel_family(name: str) -> str:
    """A finer split than ``lsb.kernel_category``: what a Triton kernel computes."""
    cat = lsb.kernel_category(name)
    n = name.lower()
    if cat != "triton":
        if cat == "elementwise/other" and "copy" in n:
            return "eager:copy"
        if cat == "elementwise/other" and ("add" in n or "mul" in n):
            return "eager:add/mul"
        return cat
    if "cos" in n and "sin" in n:
        return "triton:rope"
    if "gelu" in n:
        return "triton:gelu"
    if "layer_norm" in n:
        return "triton:layernorm"
    if "softmax" in n or "logsumexp" in n or re.search(r"_exp(_|$)", n):
        return "triton:softmax/exp"
    if "bernoulli" in n or "rand" in n:
        return "triton:rand"
    if n.startswith("triton_red") or n.startswith("triton_per"):
        return "triton:other_reduction"
    return "triton:other_pointwise"


def families(acts: list[tuple[str, float, float]], steps: int) -> dict[str, float]:
    """GPU ms per step by :func:`kernel_family`."""
    out: dict[str, float] = defaultdict(float)
    for name, start, end in acts:
        out[kernel_family(name)] += (end - start) / 1e3 / steps
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def main() -> None:
    """Run the benchmark."""
    p = argparse.ArgumentParser()
    p.add_argument("--module", default="scripts/fast_recipe/lean_v13_small.py")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--phases", default="prepare,replay,optim,mixed")
    p.add_argument("--steps", type=int, default=20, help="timed replays per bucket")
    p.add_argument("--mixed-steps", type=int, default=600)
    p.add_argument("--mixed-warmup", type=int, default=30)
    p.add_argument("--profile-steps", type=int, default=40)
    p.add_argument("--attrib-buckets", default="", help="bucket indices for attrib")
    p.add_argument(
        "--eagerops-buckets",
        default="",
        help="bucket indices: GPU time of one eager step by launching op and shapes",
    )
    p.add_argument("--only-buckets", default=None, help="replay only these indices")
    p.add_argument(
        "--warm-buckets",
        default=None,
        help="warm up and capture only these indices (diagnosis; no mixed phase)",
    )
    p.add_argument("--trace", action="store_true", help="export the mixed trace")
    p.add_argument(
        "--digest-buckets",
        default="",
        help="bucket indices: one seeded step's metrics and gradient norms (to compare "
        "variants' numerics)",
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--setup-only", action="store_true", help="build and draw batches, then exit"
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", 0) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)
    results: dict[str, Any] = {
        "args": vars(args),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("FR_", "TORCH")) and "TOKEN" not in k and "KEY" not in k
        },
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if cuda else "cpu",
    }

    def save() -> None:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, default=str)

    t_start = time.monotonic()
    torch.manual_seed(0)
    common = lb.common_components("tput_bench")
    dataset = lc.build_dataset_config(common).build()
    dl_config = lc.build_dataloader_config(common, args.batch)
    dl_config.work_dir = os.path.join(tempfile.gettempdir(), "tput_bench")
    loader = dl_config.build(dataset)
    loader.reshuffle(1)
    buckets = loader.buckets
    probs = np.asarray(loader.bucket_probs, dtype=np.float64)
    recipe = lb.load_recipe(args.module)
    model = recipe.build_model_config(common).build().to(device)
    config = lc.build_train_module_config(common, args.batch, args.lr, 2000)
    config.dp_config = None
    if not cuda:
        config.compile_model = False
        config.autocast_precision = None
        config.cuda_graphs = False
    module = config.build(model, device=device)
    module._trainer = lb.StubTrainer(loader)  # type: ignore[assignment]
    if module.scheduler is not None:
        # The wall-clock schedule reads the Trainer's clock: a fixed LR here.
        module.scheduler = None
    module.attach_lean_loader(loader)
    results["setup_s"] = time.monotonic() - t_start
    results["model_params"] = sum(p.numel() for p in model.parameters())
    results["optimizer"] = type(module.optimizer).__name__
    results["buckets"] = {
        str(b): {
            "index": i,
            "prob": float(probs[i]),
            "batch": loader.microbatch_rows(b),
        }
        for i, b in enumerate(buckets)
    }
    save()

    # One real batch per bucket: the first step of the epoch that draws it.
    batches: dict[int, Any] = {}
    for step in range(20000):
        i, _ = loader.draw_bucket(step, loader.step_rng(step))
        if i not in batches:
            batches[i] = loader._make_batch(step)
            if len(batches) == len(buckets) or (args.setup_only and len(batches) >= 3):
                break
    log.info(f"real batches for {len(batches)} of {len(buckets)} buckets")
    results["real_batch_rows"] = {
        str(buckets[i]): int(b.data.batch_size) for i, b in batches.items()
    }
    results["real_batch_extra_rows"] = {
        str(buckets[i]): str(getattr(b.data, "extra_rows", None))
        for i, b in batches.items()
    }
    save()
    if args.setup_only:
        print(json.dumps(results, indent=1, default=str)[:4000])
        return

    from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

    # Warm-ups (compile) of every bucket, then optional eager attribution, then captures.
    t0 = time.monotonic()
    warm = (
        [int(x) for x in args.warm_buckets.split(",")]
        if args.warm_buckets
        else list(range(len(buckets)))
    )
    if args.warm_buckets:
        args.mixed_steps = 0
        args.only_buckets = args.only_buckets or args.warm_buckets
    loader.prefetch_mock_batches(warm)
    for i in warm:
        module._states[i] = module._warm_up(i)
    results["warmup_s"] = time.monotonic() - t0
    results["warmup_s_per_bucket"] = {
        str(s.bucket): s.warmup_s for s in module._states.values()
    }
    try:
        # Where the warm-up (compile) time went: Dynamo, AOT, Inductor phases.
        results["compile_times"] = torch._dynamo.utils.compile_times(repr="csv")
    except Exception as exc:  # pragma: no cover - internal API
        results["compile_times"] = repr(exc)
    save()

    def load_inputs(i: int) -> Any:
        state = module._states[i]
        for key, tensor in batches[i].data.tensors().items():
            state.inputs[key].copy_(tensor)
        return state

    if args.attrib_buckets:
        ann = lsb.annotate_model(module)
        try:
            for i in [int(x) for x in args.attrib_buckets.split(",")]:
                entry = results["buckets"][str(buckets[i])]
                state = load_inputs(i)
                module._step(state)
                sync()
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                ) as prof:
                    module._step(state)
                    sync()
                detail: dict[str, Any] = {}
                entry["attrib_ms"] = lsb.attribute(prof, detail)
                entry["attrib_ops"] = detail
                entry["attrib_total_ms"] = sum(entry["attrib_ms"].values())
                acts = lsb.device_activities(prof)
                entry["eager_families"] = families(acts, 1)
                del prof
                log.info(f"attrib {buckets[i]}: {entry['attrib_total_ms']:.1f} ms")
                save()
        finally:
            ann.remove()
        sync()

    if args.eagerops_buckets:
        for i in [int(x) for x in args.eagerops_buckets.split(",")]:
            entry = results["buckets"][str(buckets[i])]
            state = load_inputs(i)
            module._step(state)
            sync()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True,
            ) as prof:
                module._step(state)
                sync()
            ops: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
            total = 0.0
            for evt in prof.events():
                if not evt.kernels:
                    continue
                ms = sum(k.duration for k in evt.kernels) / 1e3
                total += ms
                cats = sorted({lsb.kernel_category(k.name) for k in evt.kernels})
                parent = evt.cpu_parent.name if evt.cpu_parent is not None else ""
                key = (
                    f"{parent[:60]} > {evt.name[:80]} {str(evt.input_shapes)[:140]} "
                    f"[{','.join(cats)}]"
                )
                ops[key][0] += ms
                ops[key][1] += 1
            entry["eagerops_total_ms"] = total
            entry["eagerops"] = [
                {"op": k, "ms": v[0], "calls": v[1]}
                for k, v in sorted(ops.items(), key=lambda kv: -kv[1][0])[:80]
            ]
            entry["eagerops_families"] = families(lsb.device_activities(prof), 1)
            del prof
            log.info(f"eagerops {buckets[i]}: {total:.1f} ms")
            save()

    torch.cuda.empty_cache()
    t0 = time.monotonic()
    for state in module._states.values():
        if state.graph is None:
            module._capture(state)
    results["capture_s"] = time.monotonic() - t0
    results["peak_mem_gib_after_capture"] = torch.cuda.max_memory_allocated() / 2**30
    save()

    if args.digest_buckets:
        # The same batch and seeds in every variant: metrics and gradient norms per
        # parameter group, to check that an option keeps the step's numerics.
        names = {id(p): n for n, p in module.model.named_parameters()}
        results["digest"] = {}
        for i in [int(x) for x in args.digest_buckets.split(",")]:
            torch.manual_seed(4321)
            torch.cuda.manual_seed(4321)
            _, values = module._run_batch(batches[i].data)
            sync()
            state = module._states[i]
            groups: dict[str, float] = defaultdict(float)
            for p in module._grad_params or []:
                if p.grad is None:
                    continue
                name = names[id(p)]
                key = ".".join(name.split(".")[:2])
                groups[key] += float(p.grad.float().square().sum())
            results["digest"][str(buckets[i])] = {
                "metrics": dict(zip(state.metric_names, values.tolist())),
                "grad_norms": {k: v**0.5 for k, v in sorted(groups.items())},
            }
            module.zero_grads()
        save()

    def timed(fn: Any, n: int) -> float:
        sync()
        start = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        return (time.perf_counter() - start) / n * 1e3

    if "replay" in args.phases:
        keep = (
            {int(x) for x in args.only_buckets.split(",")}
            if args.only_buckets
            else set(range(len(buckets)))
        )
        for i, bucket in enumerate(buckets):
            if i not in keep:
                continue
            entry = results["buckets"][str(bucket)]
            state = load_inputs(i)
            graph = state.graph
            for _ in range(3):
                module._run_batch(batches[i].data)
                module.optim_step()
            entry["replay_ms"] = timed(graph.replay, args.steps)
            entry["optim_ms"] = timed(module.optim_step, args.steps)

            def full(i: int = i) -> None:
                module.train_batch(batches[i])
                module.optim_step()
                module.zero_grads()

            entry["step_ms"] = timed(full, args.steps)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    full()
                sync()
            acts = lsb.device_activities(prof)
            entry["kernels"] = lsb.summarize_kernels(acts, 3)
            entry["families"] = families(acts, 3)
            entry["busy"] = lsb.busy_and_gaps(acts)
            del prof
            log.info(
                f"replay {bucket}: graph {entry['replay_ms']:.2f} optim "
                f"{entry['optim_ms']:.2f} step {entry['step_ms']:.2f} ms; "
                f"{ {k: round(v, 2) for k, v in list(entry['families'].items())[:8]} }"
            )
            save()
        done = [
            i
            for i in range(len(buckets))
            if "step_ms" in results["buckets"][str(buckets[i])]
        ]
        w = probs[done] / probs[done].sum()
        ent = [results["buckets"][str(buckets[i])] for i in done]
        mean: dict[str, Any] = {
            key: float(np.dot(w, [e[key] for e in ent]))
            for key in ("replay_ms", "optim_ms", "step_ms")
        }
        mean["samples_per_step"] = float(np.dot(w, [e["batch"] for e in ent]))
        mean["steps_per_s"] = 1e3 / mean["step_ms"]
        mean["samples_per_s"] = mean["samples_per_step"] * mean["steps_per_s"]
        for key in ("families",):
            agg: dict[str, float] = defaultdict(float)
            for wi, e in zip(w, ent):
                for k, v in e[key].items():
                    agg[k] += wi * v
            mean[key] = dict(sorted(agg.items(), key=lambda kv: -kv[1]))
        agg = defaultdict(float)
        for wi, e in zip(w, ent):
            for k, v in e["kernels"]["categories_ms_per_step"].items():
                agg[k] += wi * v
        mean["categories"] = dict(sorted(agg.items(), key=lambda kv: -kv[1]))
        mean["kernels_per_step"] = float(
            np.dot(w, [e["kernels"]["kernels_per_step"] for e in ent])
        )
        mean["gpu_busy_ms"] = float(
            np.dot(w, [e["busy"].get("busy_ms", 0) / 3 for e in ent])
        )
        results["weighted_mean"] = mean
        log.info(f"weighted mean: {json.dumps(mean)[:2500]}")
        save()

    if "optim" in args.phases:
        for _ in range(3):
            module.optim_step()
        sync()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                module.optim_step()
            sync()
        acts = lsb.device_activities(prof)
        results["optim"] = {
            "ms": timed(module.optim_step, 20),
            "kernels": lsb.summarize_kernels(acts, 5),
            "busy": lsb.busy_and_gaps(acts),
        }
        del prof
        save()

    if "mixed" in args.phases and args.mixed_steps > 0:
        it = iter(loader)

        def run_step() -> tuple[int, float]:
            nonlocal it
            t = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                loader.reset()
                loader.reshuffle()
                it = iter(loader)
                batch = next(it)
            waited = time.perf_counter() - t
            module.train_batch(batch)
            module.optim_step()
            module.zero_grads()
            return batch.data.batch_size, waited

        for _ in range(args.mixed_warmup):
            run_step()
        sync()
        samples = 0
        wait = 0.0
        start = time.perf_counter()
        for _ in range(args.mixed_steps):
            rows, waited = run_step()
            samples += rows
            wait += waited
        sync()
        elapsed = time.perf_counter() - start
        results["mixed"] = {
            "steps": args.mixed_steps,
            "seconds": elapsed,
            "ms_per_step": elapsed / args.mixed_steps * 1e3,
            "steps_per_s": args.mixed_steps / elapsed,
            "samples_per_s": samples / elapsed,
            "samples_per_step": samples / args.mixed_steps,
            "loader_wait_s": wait,
            "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        log.info(f"mixed: {results['mixed']}")
        save()
        n = args.profile_steps
        if n > 0:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                for _ in range(n):
                    run_step()
                sync()
            acts = lsb.device_activities(prof)
            results["mixed_profile"] = {
                "kernels": lsb.summarize_kernels(acts, n),
                "families": families(acts, n),
                "busy": lsb.busy_and_gaps(acts),
            }
            if args.trace:
                prof.export_chrome_trace(os.path.join(out_dir, "trace_mixed.json"))
            del prof
            save()
    results["total_s"] = time.monotonic() - t_start
    save()
    print(json.dumps(results.get("weighted_mean", {}), indent=1, default=str)[:3000])
    print(json.dumps(results.get("mixed", {}), indent=1, default=str))


if __name__ == "__main__":
    main()
