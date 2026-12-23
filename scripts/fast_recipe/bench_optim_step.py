"""Time the optimizer step options on the v1.3 models (GPU): AdamW vs Muon, and the EMA.

    python scripts/fast_recipe/bench_optim_step.py [--sizes base small] [--out OUT.json]

For each model size, random gradients on every trainable parameter, ``found_inf`` set as
the fused training step sets it, then per optimizer step: GPU time (CUDA events), host
time to enqueue it (launch overhead; the lean step overlaps it with the GPU), and the
extra memory the optimizer state takes. Variants: fused AdamW (today), Muon (batched
Newton-Schulz) + fused AdamW, Muon one matrix at a time + fused AdamW, and the weight
EMA's ``_foreach_lerp_`` over the trainable parameters.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402
from olmo_core.optim import AdamWConfig  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.train.muon import MuonAdamWConfig  # noqa: E402

SIZES = {
    "base": lambda common: v13.build_model_config(common),
    "small": lambda common: rc.build_v13_sized_model_config(
        common, "small_shallow_decoder", 384
    ),
}


def time_steps(fn: Any, warmup: int, iters: int) -> dict[str, float]:
    """GPU ms and host ms per call of ``fn``."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    host = (time.perf_counter() - t0) * 1000 / iters
    end.record()
    torch.cuda.synchronize()
    return {"gpu_ms": start.elapsed_time(end) / iters, "host_ms": host}


def bench_size(size: str, warmup: int, iters: int) -> dict[str, Any]:
    """All variants on one model size."""
    common = lean_bench.common_components(f"optim_bench_{size}")
    torch.manual_seed(0)
    model = SIZES[size](common).build().cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.grad = torch.randn_like(p) * 1e-3
    adamw = AdamWConfig(lr=1e-4, weight_decay=0.02, fused=True)
    variants = {
        "adamw_fused": adamw,
        "muon_batched+adamw_fused": MuonAdamWConfig.from_adamw(adamw),
        "muon_per_matrix+adamw_fused": MuonAdamWConfig.from_adamw(
            adamw, muon_batched=False
        ),
    }
    out: dict[str, Any] = {
        "trainable_values": sum(p.numel() for p in params),
    }
    for name, config in variants.items():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        mem0 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        optim = config.build(model)
        optim.found_inf = torch.zeros((), device="cuda")  # as the fused train step
        result = time_steps(optim.step, warmup, iters)
        result["state_gib"] = (torch.cuda.memory_allocated() - mem0) / 2**30
        result["peak_extra_gib"] = (torch.cuda.max_memory_allocated() - mem0) / 2**30
        if len(optim.param_groups) > 1:
            muon = optim.param_groups[1]["params"]
            result["muon_matrices"] = len(muon)
            result["muon_values"] = sum(p.numel() for p in muon)
        out[name] = result
        print(size, name, json.dumps(result), flush=True)
        del optim
    ema = [p.detach().clone() for p in params]
    out["ema_lerp"] = time_steps(
        lambda: torch._foreach_lerp_(ema, params, 0.001), warmup, iters
    )
    print(size, "ema_lerp", json.dumps(out["ema_lerp"]), flush=True)
    return out


def main() -> None:
    """Run the benchmark."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", default=["base", "small"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        **{size: bench_size(size, args.warmup, args.iters) for size in args.sizes},
    }
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
