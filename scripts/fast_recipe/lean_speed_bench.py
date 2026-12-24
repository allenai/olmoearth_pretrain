"""Profile and time the lean 1-GPU step of a fast recipe, per bucket and end to end.

Builds the model and train module exactly as a lean recipe module does (its
``build_model_config`` and ``lean_common.build_train_module_config``, so every ``FR_*``
environment flag applies: ``FR_OPTIM=muon``, ``FR_LEAN_SKIP_UNUSED``, ...), without the
olmo-core Trainer (a stub stands in), on real batches of the lean loader, and measures:

* ``attrib`` (eager, before the graphs are captured): one profiled step per bucket, its
  GPU kernel time split by model component (forward ranges from hooks / wrappers on
  the tokenizer, encoder blocks, encoder glue, pooler read / self-attention, decoder,
  target projection, supervision heads, losses, distillation; backward kernels mapped
  to their forward op through the autograd sequence numbers), plus the optimizer step;
  matmul FLOPs per bucket (``FlopCounterMode``) and the real vs static token counts
  (padding);
* ``replay``: per bucket, ms per step of the captured graph alone, the optimizer step
  alone and both, and the GPU kernel time by category (GEMM, attention forward /
  backward with the SDPA backend, Triton, other eager kernels, memcpy);
* ``mixed``: the real loader drawing buckets, ``--mixed-steps`` steps: steps/s,
  samples/s, loader wait, and a profiled window (GPU busy fraction, host-to-device
  copies, idle gaps).

Usage (repo root)::

    FR_OPTIM=muon FR_LEAN_SKIP_UNUSED=1 FR_LEAN_SUP_DIRECT=1 FR_LEAN_BUCKETS=v13_like_wide \
    python scripts/fast_recipe/lean_speed_bench.py --module scripts/fast_recipe/lean_v13_small.py \
        --batch 256 --lr 3e-4 --out /weka/.../speed.json
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_bench as lb  # noqa: E402
import lean_common as lc  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from upath import UPath  # noqa: E402

import olmoearth_pretrain.train.train_module.latent_mim as latent_mim_tm  # noqa: E402
from olmoearth_pretrain.data.lean_loader import (  # noqa: E402
    CompactSourceConfig,
    LeanDataLoader,
)
from olmoearth_pretrain.train.lean.buckets import BUCKET_PRESETS  # noqa: E402

log = logging.getLogger("lean_speed_bench")
H100_BF16_DENSE = 989e12


# ---------------------------------------------------------------- kernel categories


def kernel_category(name: str) -> str:
    """Coarse category of a CUDA kernel from its name."""
    n = name.lower()
    if "memcpy" in n or "memset" in n:
        return "memcpy/memset"
    if "fmha_cutlassf" in n or "efficient_attention_forward" in n:
        return "attn_fwd_memeff"
    if "fmha_cutlassb" in n or "efficient_attention_backward" in n:
        return "attn_bwd_memeff"
    if "flash" in n and ("bwd" in n or "backward" in n):
        return "attn_bwd_flash"
    if "flash" in n:
        return "attn_fwd_flash"
    if "cudnn" in n and ("sdpa" in n or "attn" in n or "fmha" in n):
        return "attn_cudnn"
    if n.startswith("triton_") or "triton" in n:
        return "triton"
    if (
        "nvjet" in n
        or "gemm" in n
        or "cutlass" in n
        or "xmma" in n
        or "sm90_" in n
        or "sm80_" in n
        or "cublas" in n
    ):
        return "gemm"
    if "multi_tensor_apply" in n or "fused_adam" in n or "foreach" in n:
        return "foreach/optimizer"
    if "upsample" in n or "bicubic" in n:
        return "resize"
    if "sort" in n or "radix" in n:
        return "sort"
    if "gather" in n or "scatter" in n or "index" in n:
        return "gather/scatter/index"
    if "reduce" in n:
        return "reduce"
    return "elementwise/other"


def kernels_of(prof: Any) -> list[tuple[str, float, float]]:
    """(name, start_us, duration_us) of every GPU kernel / memcpy in a profile."""
    out = []
    for evt in prof.events():
        for k in evt.kernels:
            out.append((k.name, 0.0, float(k.duration)))
    return out


def device_activities(prof: Any) -> list[tuple[str, float, float]]:
    """(name, start_us, end_us) of every GPU activity, from the raw kineto events."""
    acts = []
    try:
        for e in prof.profiler.kineto_results.events():
            if (
                e.device_type() == torch.autograd.DeviceType.CUDA
                and not e.is_user_annotation()
                and not e.name().startswith(("Optimizer.", "R::", "ProfilerStep"))
            ):
                start = e.start_ns() / 1e3
                acts.append((e.name(), start, start + e.duration_ns() / 1e3))
    except Exception as exc:  # pragma: no cover - profiler internals
        log.warning(f"kineto events unavailable: {exc!r}")
    return acts


def summarize_kernels(acts: list[tuple[str, float, float]], steps: int) -> dict:
    """Per-category and top-kernel GPU ms per step."""
    cats: dict[str, float] = defaultdict(float)
    names: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for name, start, end in acts:
        dur = (end - start) / 1e3
        cats[kernel_category(name)] += dur
        names[name][0] += dur
        names[name][1] += 1
    total = sum(cats.values())
    top = sorted(names.items(), key=lambda kv: -kv[1][0])[:40]
    return {
        "gpu_ms_per_step": total / steps,
        "kernels_per_step": sum(v[1] for v in names.values()) / steps,
        "categories_ms_per_step": {
            k: v / steps for k, v in sorted(cats.items(), key=lambda kv: -kv[1])
        },
        "top_kernels": [
            {
                "name": n[:160],
                "ms_per_step": v[0] / steps,
                "calls_per_step": v[1] / steps,
                "category": kernel_category(n),
            }
            for n, v in top
        ],
    }


def busy_and_gaps(acts: list[tuple[str, float, float]]) -> dict:
    """GPU busy time (union of activity intervals), wall span and the largest gaps."""
    if not acts:
        return {}
    iv = sorted((s, e) for _, s, e in acts)
    busy = 0.0
    gaps = []
    cur_s, cur_e = iv[0]
    for s, e in iv[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    span = iv[-1][1] - iv[0][0]
    gaps_arr = np.array(gaps) if gaps else np.zeros(1)
    return {
        "span_ms": span / 1e3,
        "busy_ms": busy / 1e3,
        "busy_frac": busy / span if span else 0.0,
        "idle_ms": (span - busy) / 1e3,
        "gaps_over_100us_ms": float(gaps_arr[gaps_arr > 100].sum() / 1e3),
        "gaps_over_1ms_ms": float(gaps_arr[gaps_arr > 1000].sum() / 1e3),
        "largest_gaps_ms": [float(g / 1e3) for g in sorted(gaps, reverse=True)[:10]],
    }


# ---------------------------------------------------------------- component ranges


class RangeAnnotator:
    """Named profiler ranges around the model's components (outside compiled code).

    Compiled modules (in-place ``nn.Module.compile``) get their ``_compiled_call_impl``
    wrapped, so the range sits outside the compiled region; other modules get their
    ``forward`` wrapped (instance attribute).
    """

    def __init__(self) -> None:
        """No ranges yet."""
        self.handles: list[Any] = []
        self.restore: list[tuple[Any, str, Any, bool]] = []

    def module(self, mod: torch.nn.Module | None, name: str) -> None:
        """Annotate every call of ``mod`` as ``name``."""
        if mod is None:
            return
        compiled = getattr(mod, "_compiled_call_impl", None)
        if compiled is not None:

            def wrapped(*args: Any, __c: Any = compiled, **kwargs: Any) -> Any:
                with torch.profiler.record_function(f"R::{name}"):
                    return __c(*args, **kwargs)

            self.restore.append((mod, "_compiled_call_impl", compiled, True))
            mod._compiled_call_impl = wrapped  # type: ignore[assignment]
            return
        # Instance-level forward: also catches direct ``.forward(...)`` calls.
        self.function(mod, "forward", name)

    def function(self, owner: Any, attr: str, name: str) -> None:
        """Annotate calls of ``owner.attr`` (a function or bound method) as ``name``."""
        orig = getattr(owner, attr)
        own = attr in vars(owner)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with torch.profiler.record_function(f"R::{name}"):
                return orig(*args, **kwargs)

        self.restore.append((owner, attr, orig, own))
        setattr(owner, attr, wrapped)

    def remove(self) -> None:
        """Undo every annotation."""
        for h in self.handles:
            h.remove()
        for owner, attr, orig, own in reversed(self.restore):
            if own:
                setattr(owner, attr, orig)
            else:
                delattr(owner, attr)
        self.handles, self.restore = [], []


def annotate_model(module: Any) -> RangeAnnotator:
    """Ranges on the lean module's components."""
    ann = RangeAnnotator()
    model = module.model
    enc = model.encoder
    ann.module(module._assembler, "assembly")
    ann.module(enc, "encoder")
    ann.module(enc.patch_embeddings, "enc.tokenizer")
    ann.module(getattr(enc, "composite_encodings", None), "enc.encodings")
    for blk in enc.blocks:
        ann.module(blk, "enc.block")
    pooler = getattr(enc, "attention_pooler", None)
    if pooler is not None:
        ann.module(pooler, "pooler")
        for blk in pooler.read_blocks:
            ann.module(blk, "pooler.read_block")
        for blk in pooler.self_attn_blocks:
            ann.module(blk, "pooler.self_block")
        ann.module(getattr(pooler, "student", None), "pooler.student")
    ann.module(model.decoder, "decoder")
    for blk in model.decoder.blocks:
        ann.module(blk, "dec.block")
    ann.module(model.target_encoder, "target")
    ann.module(model.supervision_head, "sup.head")
    ann.module(model.location_token_distillation_head, "distill")
    ann.function(module, "loss_fn", "loss.patch_disc")
    ann.function(latent_mim_tm, "compute_supervision_loss", "loss.supervision")
    return ann


def attribute(prof: Any, detail: dict[str, Any] | None = None) -> dict[str, float]:
    """GPU kernel ms per component (forward by range, backward by sequence number).

    A kernel launched inside an ``autograd::engine::evaluate_function`` event is
    backward: it goes to the range of the forward op with that event's sequence
    number. Any other kernel goes to the innermost range around its launch.
    """
    events = list(prof.events())
    ranges = sorted(
        (e for e in events if e.name.startswith("R::")),
        key=lambda e: e.time_range.start,
    )
    if not ranges:
        return {}
    evals: dict[int, list[Any]] = defaultdict(list)
    for e in events:
        if e.name.startswith("autograd::engine::evaluate_function"):
            evals[e.thread].append(e)
    starts: dict[int, list[float]] = {}
    for t, evs in evals.items():
        evs.sort(key=lambda e: e.time_range.start)
        starts[t] = [e.time_range.start for e in evs]

    def enclosing_eval(e: Any) -> Any:
        evs = evals.get(e.thread)
        if not evs:
            return None
        i = int(np.searchsorted(starts[e.thread], e.time_range.start, side="right")) - 1
        while i >= 0:
            ev = evs[i]
            if ev.time_range.end >= e.time_range.start:
                return ev
            if starts[e.thread][i] < e.time_range.start - 1e7:
                break
            i -= 1
        return None

    def innermost(t: float) -> str:
        best = None
        for r in ranges:
            if r.time_range.start > t:
                break
            if r.time_range.end >= t and (
                best is None or r.time_range.start >= best.time_range.start
            ):
                best = r
        return best.name[3:] if best is not None else "step.other"

    seq_to_label: dict[int, str] = {}
    for e in events:
        seq = getattr(e, "sequence_nr", -1)
        if (
            seq >= 0
            and seq not in seq_to_label
            and not e.name.startswith(("autograd::engine", "R::"))
            and enclosing_eval(e) is None
        ):
            seq_to_label[seq] = innermost(e.time_range.start)
    out: dict[str, float] = defaultdict(float)
    ops: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    # CPU smoke tests have no kernels: attribute the ops' own CPU time instead.
    use_cpu = not any(e.kernels for e in events)
    for e in events:
        if use_cpu:
            if e.name.startswith(("R::", "autograd::engine")):
                continue
            ms = e.self_cpu_time_total / 1e3
            cats = [("cpu", ms)]
        elif not e.kernels:
            continue
        else:
            cats = [(kernel_category(k.name), k.duration / 1e3) for k in e.kernels]
            ms = sum(c[1] for c in cats)
        ev = enclosing_eval(e)
        if ev is not None:
            label = seq_to_label.get(ev.sequence_nr, "unmapped") + ".bwd"
            op = ev.name.split(": ")[-1]
        else:
            label = innermost(e.time_range.start) + ".fwd"
            parent = e.cpu_parent.name if e.cpu_parent is not None else ""
            op = f"{parent} > {e.name}" if parent else e.name
        out[label] += ms
        for cat, cms in cats:
            ops[label][f"{op} [{cat}]"] += cms
    if detail is not None:
        for label, d in ops.items():
            detail[label] = dict(sorted(d.items(), key=lambda kv: -kv[1])[:20])
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------- main


def main() -> None:
    """Run the benchmark."""
    p = argparse.ArgumentParser()
    p.add_argument("--module", default="scripts/fast_recipe/lean_v13_small.py")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--preset", default=None, help="default: FR_LEAN_BUCKETS")
    p.add_argument("--phases", default="attrib,replay,mixed")
    p.add_argument("--steps", type=int, default=20, help="timed replays per bucket")
    p.add_argument("--mixed-steps", type=int, default=400)
    p.add_argument("--mixed-profile-steps", type=int, default=40)
    p.add_argument(
        "--num-samples", type=int, default=None, help="rows (default all, as the run)"
    )
    p.add_argument("--in-memory", action="store_true")
    p.add_argument("--compact-dir", default=lb.COMPACT)
    p.add_argument("--wide-dir", default=lb.COMPACT_WIDE)
    p.add_argument("--wide-rows", type=int, default=None)
    p.add_argument("--io-threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trace-bucket", type=int, default=-1)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--cpu", action="store_true", help="smoke test: CPU, eager, fp32, no graphs"
    )
    p.add_argument("--max-buckets", type=int, default=None, help="first n buckets")
    p.add_argument(
        "--only-buckets", default=None, help="comma-separated bucket indices to keep"
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cuda = not args.cpu
    device = torch.device("cuda", 0) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    torch.manual_seed(args.seed)
    preset = args.preset or os.environ.get("FR_LEAN_BUCKETS", "v13_like")
    buckets = list(BUCKET_PRESETS[preset])[: args.max_buckets]
    if args.only_buckets:
        keep = {int(i) for i in args.only_buckets.split(",")}
        buckets = [b for i, b in enumerate(buckets) if i in keep]
    weights = np.array([b.weight for b in buckets], dtype=np.float64)
    weights /= weights.sum()
    results: dict[str, Any] = {
        "args": vars(args),
        "env": {k: v for k, v in os.environ.items() if k.startswith("FR_")},
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if cuda else "cpu",
        "preset": preset,
        "buckets": {
            str(b): {
                "index": i,
                "weight": float(w),
                "batch": b.resolved_batch_size(args.batch),
            }
            for i, (b, w) in enumerate(zip(buckets, weights))
        },
    }
    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)

    def save() -> None:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, default=str)

    common = lb.common_components("lean_speed_bench")
    source = CompactSourceConfig(
        compact_dir=args.compact_dir,
        training_modalities=common.training_modalities,
        num_samples=args.num_samples,
        in_memory=args.in_memory,
    ).build()
    source.prepare()
    from v1_3 import base as v13  # noqa: PLC0415

    dl_config = v13.build_dataloader_config(common)
    loader = LeanDataLoader(
        source=source,
        extra_sources=lb.wide_sources(args, common, buckets),
        work_dir=UPath(os.path.join(tempfile.gettempdir(), "lean_speed_bench")),
        global_batch_size=args.batch,
        buckets=buckets,
        seed=1234,
        masking_strategy=dl_config.masking_config.build(),
        min_patch_size=dl_config.min_patch_size,
        max_patch_size=dl_config.max_patch_size,
        token_budget=dl_config.token_budget,
        num_io_threads=args.io_threads,
    )
    loader.reshuffle(1)

    recipe = lb.load_recipe(args.module)
    torch.manual_seed(args.seed)
    model = recipe.build_model_config(common).build().to(device)
    config = lc.build_train_module_config(common, args.batch, args.lr, 2000)
    config.scheduler = None
    config.dp_config = None
    if not cuda:
        config.compile_model = False
        config.autocast_precision = None
        config.cuda_graphs = False
    module = config.build(model, device=device)
    module._trainer = lb.StubTrainer(loader)  # type: ignore[assignment]
    module.attach_lean_loader(loader)
    results["model_params"] = sum(p.numel() for p in model.parameters())
    results["optimizer"] = type(module.optimizer).__name__
    log.info(f"optimizer {results['optimizer']}, {results['model_params']:,} params")

    # One real batch per bucket (the same rows each run).
    assembled: dict[int, Any] = {}
    rng = np.random.default_rng(args.seed)
    for i, bucket in enumerate(buckets):
        n = bucket.resolved_batch_size(args.batch)
        src = loader.source_of(bucket)
        rows = rng.choice(len(src), size=n, replace=False)
        plan = loader.plan(bucket, rows, rng)
        raw = loader._alloc_raw(bucket, n)
        stored = src.sample_indices[rows]
        arrays = {k: v.numpy() for k, v in raw.items()}
        for j in range(n):
            for name in src.training_modalities:
                src.read_lines(
                    name, int(stored[j]), int(plan["start_h"][j]), arrays[name][j]
                )
        assembled[i] = loader._to_batch(i, raw, plan, stored)
    log.info("assembled one real batch per bucket")

    # Warm up (compile) every bucket eagerly, as prepare_all_buckets does.
    t0 = time.monotonic()
    loader.prefetch_mock_batches(list(range(len(buckets))))
    for i in range(len(buckets)):
        module._states[i] = module._warm_up(i)
    results["warmup_s"] = time.monotonic() - t0
    save()

    def load_inputs(i: int) -> Any:
        state = module._states[i]
        for key, tensor in assembled[i].data.tensors().items():
            state.inputs[key].copy_(tensor)
        return state

    from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

    if "attrib" in args.phases:
        ann = annotate_model(module)
        try:
            for i, bucket in enumerate(buckets):
                entry = results["buckets"][str(bucket)]
                try:
                    state = load_inputs(i)
                    with torch.no_grad():
                        sample = module._assembler(
                            {
                                k[4:]: v
                                for k, v in state.inputs.items()
                                if k.startswith("raw/")
                            },
                            state.inputs["col0"],
                            state.inputs["slots"],
                            state.inputs["valid_mt"],
                            state.inputs["present"],
                            state.inputs["timestamps"],
                            patch_size=bucket.patch_size,
                            grid=bucket.grid,
                        )
                    entry["tokens_real"] = lb.token_stats(sample, bucket.patch_size)
                    del sample
                    b = state.bounds
                    entry["bounds"] = {
                        "encoder": b.encoder,
                        "decoder": b.decoder,
                        "decoded_per_modality": b.decoded_per_modality,
                        "encoded_per_bandset": getattr(b, "encoded_per_bandset", None),
                    }
                    entry["queries"] = bucket.num_location_queries
                    module._step(state)
                    sync()
                    with profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                    ) as prof:
                        module._step(state)
                        sync()
                    detail: dict[str, Any] = {}
                    entry["attrib_ms"] = attribute(prof, detail)
                    entry["attrib_ops"] = detail
                    if i == args.trace_bucket:
                        prof.export_chrome_trace(
                            os.path.join(out_dir, f"trace_eager_{bucket}.json")
                        )
                    entry["attrib_total_ms"] = sum(entry["attrib_ms"].values())
                    acts = device_activities(prof)
                    entry["eager_kernels"] = summarize_kernels(acts, 1)
                    del prof
                    with profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                    ) as prof:
                        module.optim_step()
                        sync()
                    entry["optim_kernels"] = summarize_kernels(
                        device_activities(prof), 1
                    )
                    del prof
                    entry["flops"] = lb.count_flops(
                        lambda state=state: module._step(state)
                    )
                    if i == 0:
                        from torch.utils.flop_counter import (
                            FlopCounterMode,  # noqa: PLC0415
                        )

                        counter = FlopCounterMode(display=False)
                        with counter:
                            module.optim_step()
                        results["optim_flops"] = float(counter.get_total_flops())
                except Exception as exc:  # keep going
                    import traceback  # noqa: PLC0415

                    entry["attrib_error"] = traceback.format_exc()[-2000:]
                    log.error(f"attrib {bucket}: {exc!r}")
                log.info(
                    f"attrib {bucket}: total {entry.get('attrib_total_ms', 0):.1f} ms "
                    f"{dict(list(entry.get('attrib_ms', {}).items())[:8])}"
                )
                save()
        finally:
            ann.remove()
        sync()

    # Capture every graph.
    if cuda:
        torch.cuda.empty_cache()
    t0 = time.monotonic()
    for state in module._states.values():
        if cuda and state.graph is None:
            module._capture(state)
    results["capture_s"] = time.monotonic() - t0
    if cuda:
        results["peak_mem_gib_after_capture"] = (
            torch.cuda.max_memory_allocated() / 2**30
        )
    save()

    def timed(fn: Any, n: int) -> float:
        sync()
        start = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        return (time.perf_counter() - start) / n * 1e3

    if "replay" in args.phases:
        for i, bucket in enumerate(buckets):
            entry = results["buckets"][str(bucket)]
            state = load_inputs(i)
            graph = state.graph
            if graph is None:
                continue
            for _ in range(3):
                graph.replay()
                module.optim_step()
            entry["replay_ms"] = timed(graph.replay, args.steps)
            entry["optim_ms"] = timed(module.optim_step, args.steps)

            def full(i: int = i) -> None:
                module.run_lean_step(assembled[i])
                module.optim_step()

            entry["step_ms"] = timed(full, args.steps)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    full()
                sync()
            entry["graph_kernels"] = summarize_kernels(device_activities(prof), 3)
            if i == args.trace_bucket:
                prof.export_chrome_trace(os.path.join(out_dir, f"trace_{bucket}.json"))
            del prof
            if "flops" in entry:
                entry["tflops_per_s"] = (
                    entry["flops"] / (entry["replay_ms"] / 1e3) / 1e12
                )
                entry["mfu_replay"] = (
                    entry["flops"] / (entry["replay_ms"] / 1e3) / H100_BF16_DENSE
                )
            log.info(
                f"replay {bucket}: graph {entry['replay_ms']:.2f} optim "
                f"{entry['optim_ms']:.2f} step {entry['step_ms']:.2f} ms; "
                f"{entry['graph_kernels']['categories_ms_per_step']}"
            )
            save()
        # Bucket-weighted means (each bucket timed alone).
        batches = np.array([b.resolved_batch_size(args.batch) for b in buckets])
        mean = {}
        for key in ("replay_ms", "optim_ms", "step_ms"):
            vals = [results["buckets"][str(b)].get(key) for b in buckets]
            if all(v is not None for v in vals):
                mean[key] = float(np.dot(weights, vals))
        mean["samples_per_step"] = float(np.dot(weights, batches))
        if "step_ms" in mean:
            mean["samples_per_s"] = mean["samples_per_step"] / mean["step_ms"] * 1e3
            mean["steps_per_s"] = 1e3 / mean["step_ms"]
        flops = [results["buckets"][str(b)].get("flops") for b in buckets]
        if all(f is not None for f in flops) and "step_ms" in mean:
            mean["flops_per_step"] = float(np.dot(weights, flops)) + results.get(
                "optim_flops", 0.0
            )
            mean["tflops_per_s"] = (
                mean["flops_per_step"] / (mean["step_ms"] / 1e3) / 1e12
            )
            mean["mfu"] = (
                mean["flops_per_step"] / (mean["step_ms"] / 1e3) / H100_BF16_DENSE
            )
        cats: dict[str, float] = defaultdict(float)
        for b, w in zip(buckets, weights):
            gk = results["buckets"][str(b)].get("graph_kernels")
            if gk:
                for k, v in gk["categories_ms_per_step"].items():
                    cats[k] += w * v
        mean["categories_ms_per_step"] = dict(
            sorted(cats.items(), key=lambda kv: -kv[1])
        )
        attr: dict[str, float] = defaultdict(float)
        have_attr = all("attrib_ms" in results["buckets"][str(b)] for b in buckets)
        if have_attr:
            for b, w in zip(buckets, weights):
                for k, v in results["buckets"][str(b)]["attrib_ms"].items():
                    attr[k] += w * v
            mean["attrib_ms_per_step_eager"] = dict(
                sorted(attr.items(), key=lambda kv: -kv[1])
            )
        pad = {}
        if all("tokens_real" in results["buckets"][str(b)] for b in buckets):
            enc_real = sum(
                w * n * results["buckets"][str(b)]["tokens_real"]["enc"]
                for b, w, n in zip(buckets, weights, batches)
            )
            enc_bound = sum(
                w * n * results["buckets"][str(b)]["bounds"]["encoder"]
                for b, w, n in zip(buckets, weights, batches)
            )
            dec_real = sum(
                w * n * results["buckets"][str(b)]["tokens_real"]["dec"]
                for b, w, n in zip(buckets, weights, batches)
            )
            dec_bound = sum(
                w * n * results["buckets"][str(b)]["bounds"]["decoder"]
                for b, w, n in zip(buckets, weights, batches)
            )
            pad = {
                "encoder_real_over_bound": enc_real / enc_bound,
                "decoder_real_over_bound": dec_real / dec_bound,
            }
        mean["padding"] = pad
        results["weighted_mean"] = mean
        log.info(f"weighted mean: {json.dumps(mean, default=str)[:3000]}")
        save()

    if "mixed" in args.phases and args.mixed_steps > 0:
        it = iter(loader)

        def next_batch() -> Any:
            nonlocal it
            try:
                return next(it)
            except StopIteration:
                loader.reset()
                loader.reshuffle()
                it = iter(loader)
                return next(it)

        for _ in range(20):
            b = next_batch()
            module.run_lean_step(b)
            module.optim_step()
        sync()
        wait = 0.0
        samples = 0
        start = time.perf_counter()
        for _ in range(args.mixed_steps):
            t = time.perf_counter()
            b = next_batch()
            wait += time.perf_counter() - t
            samples += b.data.batch_size
            module.run_lean_step(b)
            module.optim_step()
        sync()
        elapsed = time.perf_counter() - start
        results["mixed"] = {
            "steps": args.mixed_steps,
            "seconds": elapsed,
            "ms_per_step": elapsed / args.mixed_steps * 1e3,
            "steps_per_s": args.mixed_steps / elapsed,
            "samples_per_s": samples / elapsed,
            "loader_wait_s": wait,
            "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else 0,
        }
        log.info(f"mixed: {results['mixed']}")
        save()
        n = args.mixed_profile_steps
        if n > 0:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                for _ in range(n):
                    b = next_batch()
                    module.run_lean_step(b)
                    module.optim_step()
                sync()
            acts = device_activities(prof)
            results["mixed_profile"] = {
                "kernels": summarize_kernels(acts, n),
                "busy": busy_and_gaps(acts),
                "h2d_ms_per_step": sum(
                    (e - s) / 1e3
                    for name, s, e in acts
                    if "HtoD" in name or "Memcpy HtoD" in name
                )
                / n,
            }
            prof.export_chrome_trace(os.path.join(out_dir, "trace_mixed.json"))
            log.info(f"mixed profile: {json.dumps(results['mixed_profile']['busy'])}")
            save()
    print(json.dumps(results.get("weighted_mean", {}), indent=1, default=str))
    print(json.dumps(results.get("mixed", {}), indent=1, default=str))


if __name__ == "__main__":
    main()
