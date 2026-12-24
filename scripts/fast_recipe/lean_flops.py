"""Count the training FLOPs of one lean step per bucket, by model component (CPU).

Builds each model (the v1.3 ViT-B, or any recipe module's ``build_model_config``) on the
lean train module, eager and in fp32 on the CPU, and counts the matmul/attention FLOPs of
one full step (assembly, masking, forward, every loss, backward) on each bucket's
synthetic batch with :class:`~torch.utils.flop_counter.FlopCounterMode`. Lean shapes are
static (padded to the bucket's token bounds), so the count does not depend on the data.
Prints per-sample GFLOPs per bucket, split by top-level submodule, and the
bucket-weighted mean.

Usage (from the repo root)::

    python scripts/fast_recipe/lean_flops.py --module scripts/fast_recipe/lean_fact_base.py \
        --out /weka/.../flops.json
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_bench  # noqa: E402
import numpy as np  # noqa: E402
import recipe_common as rc  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
from upath import UPath  # noqa: E402

from olmoearth_pretrain.data.lean_loader import (  # noqa: E402
    CompactSourceConfig,
    LeanDataLoader,
)
from olmoearth_pretrain.train.lean.buckets import (  # noqa: E402
    BUCKET_PRESETS,
    cap_location_queries,
)
from olmoearth_pretrain.train.train_module.lean_latent_mim import (  # noqa: E402
    LeanLatentMIMTrainModuleConfig,
)

COMPONENTS = {
    "encoder.patch_embeddings": "tokenizer",
    "encoder.composite_encodings": "tokenizer",
    "encoder.cell_down": "cell stage",
    "encoder.cell_blocks": "cell stage",
    "encoder.cell_norm": "cell stage",
    "encoder.cell_mean_proj": "cell read",
    "encoder.cell_read": "cell read",
    "encoder.blocks": "encoder blocks",
    "encoder.attention_pooler": "pooler",
    "decoder": "decoder",
    "target_encoder": "target",
    "supervision_head": "heads",
    "location_token_distillation_head": "heads",
}


def component(module_name: str) -> str | None:
    """The component of a FlopCounterMode module path (``LatentMIM.encoder.blocks.0``)."""
    rest = module_name.split(".", 1)[1] if "." in module_name else ""
    for key, comp in COMPONENTS.items():
        if rest == key or rest.startswith(key + "."):
            return comp
    return None


def count(module: Any, state: Any) -> dict[str, float]:
    """FLOPs of one training step (``total``) and of its forward by component.

    The step (forward, losses, backward) is counted whole: FlopCounterMode's module
    attribution of backward ops is unreliable, so the split (``fwd/<component>``) is
    taken from a second, forward-only pass on the same batch. FlopCounterMode reports
    every module with its submodules included, so each component sums only its
    outermost matching modules.
    """
    counter = FlopCounterMode(display=False)
    with counter:
        module._step(state)
    out: dict[str, float] = {
        "total": float(sum(counter.get_flop_counts()["Global"].values()))
    }
    inputs = state.inputs
    raw = {k[4:]: v for k, v in inputs.items() if k.startswith("raw/")}
    bucket = state.bucket
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        sample = module._assembler(
            raw,
            inputs["col0"],
            inputs["slots"],
            inputs["valid_mt"],
            inputs["present"],
            inputs["timestamps"],
            patch_size=bucket.patch_size,
            grid=bucket.grid,
        )
        module._active_bounds = state.bounds
        try:
            module.model_forward(
                sample,
                bucket.patch_size,
                module.token_exit_cfg,
                location_query_patch_size=bucket.query_patch_size,
                max_length_of_unmasked_tokens=state.bounds.encoder,
                max_length_of_decoded_tokens=state.bounds.decoder,
            )
        finally:
            module._active_bounds = None
    per_module = counter.get_flop_counts()
    forward = float(sum(per_module["Global"].values()))
    matched = {
        name: (comp, float(sum(ops.values())))
        for name, ops in per_module.items()
        if name != "Global" and (comp := component(name)) is not None
    }
    split: dict[str, float] = {}
    for name, (comp, flops) in matched.items():
        parts = name.split(".")
        if any(".".join(parts[:i]) in matched for i in range(1, len(parts))):
            continue
        split[comp] = split.get(comp, 0.0) + flops
    split["other"] = forward - sum(split.values())
    out["forward"] = forward
    out.update({f"fwd/{k}": v for k, v in split.items()})
    return out


def main() -> None:
    """Count and print."""
    p = argparse.ArgumentParser()
    p.add_argument("--module", action="append", default=[], help="recipe module path")
    p.add_argument("--v13", action="store_true", help="also the v1.3 ViT-B model")
    p.add_argument("--preset", default="v13_like")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--compact-dir", default=lean_bench.COMPACT)
    p.add_argument("--wide-dir", default=lean_bench.COMPACT_WIDE)
    p.add_argument("--wide-rows", type=int, default=None)
    p.add_argument("--skip-unused", action="store_true", help="skip_unused_tokens")
    p.add_argument("--sup-direct", action="store_true", help="supervision_direct")
    p.add_argument("--max-queries", type=int, default=None, help="query cap")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    torch.set_float32_matmul_precision("highest")
    common = lean_bench.common_components("lean_flops")
    buckets = cap_location_queries(list(BUCKET_PRESETS[args.preset]), args.max_queries)
    weights = np.array([b.weight for b in buckets])
    weights = weights / weights.sum()
    source = CompactSourceConfig(
        compact_dir=args.compact_dir,
        training_modalities=common.training_modalities,
        num_samples=max(64, args.batch),
        in_memory=False,
    ).build()
    source.prepare()
    dl = rc.v13.build_dataloader_config(common)
    loader = LeanDataLoader(
        source=source,
        extra_sources=lean_bench.wide_sources(args, common, buckets),
        work_dir=UPath(os.path.join(tempfile.gettempdir(), "lean_flops")),
        global_batch_size=args.batch,
        buckets=buckets,
        seed=1,
        masking_strategy=dl.masking_config.build(),
        min_patch_size=dl.min_patch_size,
        max_patch_size=dl.max_patch_size,
    )
    models: dict[str, Any] = {}
    if args.v13:
        models["v13_base"] = lambda: rc.build_v13_sized_model_config(
            common, "base_shallow_decoder", 768
        ).build()
    for path in args.module:
        recipe = lean_bench.load_recipe(path)
        models[Path(path).stem] = lambda recipe=recipe: recipe.build_model_config(
            common
        ).build()
    results: dict[str, Any] = {"batch": args.batch, "preset": args.preset}
    for name, build in models.items():
        torch.manual_seed(0)
        model = build()
        fields = lean_bench.train_module_fields(common, args.batch)
        fields.update(
            cast_linear_weights_once=False, compile_model=False, autocast_precision=None
        )
        module = LeanLatentMIMTrainModuleConfig(
            **fields,
            cuda_graphs=False,
            skip_unused_tokens=args.skip_unused,
            supervision_direct=args.sup_direct,
        ).build(model, device=torch.device("cpu"))
        module._trainer = lean_bench.StubTrainer(loader)
        module.attach_lean_loader(loader)
        per_bucket = {}
        for i, bucket in enumerate(buckets):
            state = module._warm_up(i)
            flops = count(module, state)
            bucket_batch = bucket.resolved_batch_size(args.batch)
            per_bucket[str(bucket)] = {k: v / bucket_batch for k, v in flops.items()}
            print(
                f"{name:16s} {str(bucket):16s} "
                + " ".join(
                    f"{k} {v / bucket_batch / 1e9:.1f}" for k, v in flops.items()
                ),
                flush=True,
            )
        keys = sorted({k for v in per_bucket.values() for k in v})
        mix = {
            k: float(
                sum(
                    w * per_bucket[str(b)].get(k, 0.0) for b, w in zip(buckets, weights)
                )
            )
            for k in keys
        }
        results[name] = {"per_bucket": per_bucket, "mix": mix}
        print(
            f"{name} mix GFLOPs/sample: "
            + json.dumps({k: round(v / 1e9, 2) for k, v in mix.items()})
        )
        del module, model
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
