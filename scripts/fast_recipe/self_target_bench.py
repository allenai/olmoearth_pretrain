"""Time the lean step with and without the self-snapshot target, per bucket (one GPU).

Builds a lean recipe's model and train module as ``lean_speed_bench.py`` does (every
``FR_*`` flag applies; ``FR_SELF_TARGET_AT`` must be set, so the model has the aux target
head and the module a snapshot), reads one real batch per bucket, prepares every bucket
(base and self-target steps, as ``prepare_all_buckets`` does before step 1), and times a
full step (the CUDA-graph replay with its input copy, plus the optimizer step) per
bucket: first the base steps, then, after the switch, the self-target step of each
``--variants`` entry ``depth:fraction`` (snapshot blocks kept and
``self_target_batch_frac``; the snapshot is rebuilt and the self steps recaptured per
variant). Reports per-bucket ms, the bucket-weight mean (the steps' expected mean at the
preset's fixed draw probabilities) and each variant's ratio to the base.

Usage (repo root)::

    FR_SELF_TARGET_AT=0.5 FR_OPTIM=muon FR_LEAN_SKIP_UNUSED=1 ... (env flags)
    python scripts/fast_recipe/self_target_bench.py --module <recipe>
        --variants 12:1,12:0.5,8:1 --out <json>
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_bench as lb  # noqa: E402
import lean_common as lc  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from upath import UPath  # noqa: E402

from olmoearth_pretrain.data.lean_loader import (  # noqa: E402
    CompactSourceConfig,
    LeanDataLoader,
)
from olmoearth_pretrain.train.lean.buckets import BUCKET_PRESETS  # noqa: E402
from olmoearth_pretrain.train.lean.self_target import (  # noqa: E402
    build_snapshot_encoder,
    snapshot_copy_pairs,
)

log = logging.getLogger("self_target_bench")


def main() -> None:
    """Run the benchmark."""
    p = argparse.ArgumentParser()
    p.add_argument("--module", default="scripts/fast_recipe/lean_v13_small.py")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=30, help="timed steps per bucket")
    p.add_argument("--variants", default="12:1,12:0.5,8:1,8:0.5")
    p.add_argument("--compact-dir", default=lb.COMPACT)
    p.add_argument("--wide-dir", default=lb.COMPACT_WIDE)
    p.add_argument("--wide-rows", type=int, default=None)
    p.add_argument("--io-threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if not os.environ.get("FR_SELF_TARGET_AT"):
        raise SystemExit("set FR_SELF_TARGET_AT (the model needs the aux target head)")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    preset = os.environ.get("FR_LEAN_BUCKETS", "v13_like")
    buckets = list(BUCKET_PRESETS[preset])
    weights = np.array([b.weight for b in buckets], dtype=np.float64)
    weights /= weights.sum()
    results: dict[str, Any] = {
        "args": vars(args),
        "env": {k: v for k, v in os.environ.items() if k.startswith("FR_")},
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "preset": preset,
        "buckets": {
            str(b): {"weight": float(w), "batch": b.resolved_batch_size(args.batch)}
            for b, w in zip(buckets, weights)
        },
        "variants": {},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def save() -> None:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1, default=str)

    common = lb.common_components("self_target_bench")
    source = CompactSourceConfig(
        compact_dir=args.compact_dir, training_modalities=common.training_modalities
    ).build()
    source.prepare()
    from v1_3 import base as v13  # noqa: PLC0415

    dl_config = v13.build_dataloader_config(common)
    loader = LeanDataLoader(
        source=source,
        extra_sources=lb.wide_sources(args, common, buckets),
        work_dir=UPath(os.path.join(tempfile.gettempdir(), "self_target_bench")),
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
    model = recipe.build_model_config(common).build().to(device)
    config = lc.build_train_module_config(common, args.batch, args.lr, 2000)
    config.scheduler = None
    config.dp_config = None
    config.self_target_capture = "startup"
    module = config.build(model, device=device)
    module._trainer = lb.StubTrainer(loader)  # type: ignore[assignment]
    module.attach_lean_loader(loader)
    full_snapshot = module.snapshot_encoder
    assert full_snapshot is not None

    # One real batch per bucket (the same rows each run), as lean_speed_bench.
    batches: dict[int, Any] = {}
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
        batches[i] = loader._to_batch(i, raw, plan, stored)
    log.info("read one real batch per bucket")

    t0 = time.monotonic()
    module.prepare_all_buckets()
    results["prepare_s"] = time.monotonic() - t0
    results["self_warmup_s"] = sum(s.warmup_s for s in module._self_states.values())
    results["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save()

    def timed_steps(name: str) -> dict[str, float]:
        """Per bucket: ms of a full step (replay + optimizer); and the weighted mean."""
        per: dict[str, float] = {}
        losses: dict[str, float] = {}
        for i, bucket in enumerate(buckets):

            def step(i: int = i) -> torch.Tensor:
                out = module.run_lean_step(batches[i])
                module.optim_step()
                return out

            for _ in range(3):
                out = step()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args.steps):
                out = step()
            torch.cuda.synchronize()
            per[str(bucket)] = (time.perf_counter() - start) / args.steps * 1e3
            state = module._state(i)
            values = dict(zip(state.metric_names, out.tolist()))
            losses[str(bucket)] = values.get("self_target/loss", float("nan"))
        mean = float(sum(per[str(b)] * w for b, w in zip(buckets, weights)))
        log.info(f"{name}: weighted mean {mean:.1f} ms/step")
        return {"mean_ms": mean, "per_bucket_ms": per, "self_target_loss": losses}

    results["base"] = timed_steps("base")
    save()
    module.start_self_target()
    for spec in args.variants.split(","):
        depth_s, frac_s = spec.split(":")
        depth, frac = int(depth_s), float(frac_s)
        # Free the previous variant's graphs, then rebuild the snapshot and recapture.
        module._self_states.clear()
        torch.cuda.empty_cache()
        snapshot = build_snapshot_encoder(
            full_snapshot, depth, 1, compile_blocks=bool(config.compile_model)
        )
        snapshot.padded_varlen_attn = model.encoder.padded_varlen_attn
        module.snapshot_encoder = snapshot
        module._snapshot_pairs = snapshot_copy_pairs(snapshot, model.encoder)
        module.self_target_batch_frac = frac
        t0 = time.monotonic()
        for i in range(len(buckets)):
            module._self_state(i)
        prep = time.monotonic() - t0
        entry = timed_steps(f"self depth {depth} fraction {frac}")
        entry["prepare_s"] = prep
        entry["ratio"] = entry["mean_ms"] / results["base"]["mean_ms"]
        entry["peak_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
        results["variants"][spec] = entry
        log.info(f"variant {spec}: ratio {entry['ratio']:.3f}")
        save()
    log.info(
        "summary: base %.1f ms; %s",
        results["base"]["mean_ms"],
        ", ".join(f"{k} x{v['ratio']:.3f}" for k, v in results["variants"].items()),
    )


if __name__ == "__main__":
    main()
