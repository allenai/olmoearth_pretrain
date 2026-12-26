"""Golden steps of the fast-recipe configurations in use, built from their environment.

Each configuration is a set of ``FR_*`` environment variables (the run's ``env.txt``,
minus the launch-only ones), turned into the model, the lean train module and the lean
loader by the recipe builders themselves (``recipe_common`` / ``lean_common`` /
``lean_v13_small``), on the real compact sets and statistics on Weka (skipped without
them). One step per chosen bucket (and, with extra rows, per drawn source) on the CPU:
eager (no per-block or glue compile, no CUDA graphs: the GPU-only flags fall back to
their CPU paths), fp32 without autocast, full fp32 matmuls, :data:`DIGEST_THREADS`
intra-op threads. The digest covers the metric names and values and every named gradient, so a
refactor that keeps these digests keeps the configurations' training numerics.

``python -m tests.unit.train.test_lean_config_goldens [--json DIR]`` prints the digests
(and with ``--json``, writes every metric and per-parameter gradient checksum per case,
to diff two commits).

Metrics a later commit adds on purpose (logging only) are listed in
:data:`ADDED_METRICS` and left out of the digest, so the digests stay those of the
code before them.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
FR = Path("/weka/dfive-default/josiah/fast_recipe")
DATASETS = FR / "datasets"
STATS = DATASETS / "fr_c32" / "stats"

# C0: runs/fr_ls100_wtpix_drop/env.txt (the numerics-relevant settings; launch,
# logging, cache and I/O-thread settings left out, as is FR_LEAN_LOCAL_CACHE, whose
# batches are bitwise the same).
C0 = {
    "FR_OPTIM": "muon",
    "FR_PATCH_WHITEN": "target",
    "FR_PATCH_WHITEN_MODE": "pixel",
    "FR_PATCH_WHITEN_EPS": "0.001",
    "FR_PATCH_WHITEN_STATS": str(STATS / "patch_whiten_nodrop.npz"),
    "FR_LEAN_COMPILE_GLUE": "1",
    "FR_LEAN_GLUE": "1",
    "FR_LEAN_FAST_MOCK": "1",
    "FR_LEAN_SUP_DIRECT": "1",
    "FR_LEAN_FLASH_VARLEN": "1",
    "FR_LEAN_ASYNC_H2D": "1",
    "FR_LEAN_RAM_ROWS": "0",
    "FR_LEAN_SKIP_UNUSED": "1",
    "FR_LEAN_DROP_CLOUDY_TARGETS": "1",
    "FR_LEAN_GRAPH_GRADS": "1",
    "FR_LEAN_BUCKETS": "v13_like_wide2",
}
C0H12 = {
    **C0,
    "FR_PHENO_TARGET": "1",
    "FR_PHENO_W": "0.3",
    "FR_SUP_CLASS_BALANCE": "0.5",
}
CONFIGS: dict[str, dict[str, str]] = {
    "C0": C0,
    "C0h12": C0H12,
    "C0h12_heads": {
        **C0H12,
        "FR_OSM_LANDUSE": "1",
        "FR_OSM_LANDUSE_W": "0.1",
        "FR_ENVCTX": "1",
        "FR_LEAN_EXTRA_ROWS": "eucrop:0.15",
        "FR_EUCROP": "1",
    },
    "C0_decunused": {
        **C0,
        "FR_LEAN_DECODE_UNUSED": "1",
        "FR_LEAN_DECODE_UNUSED_KIND": "both",
    },
    "C0_all3l": {**C0, "FR_LEAN_BUCKETS": "v13_like_wide2_all3l"},
}

# Bucket names (str(LeanBucket)) per configuration; ``+extra``: the first step of that
# bucket that draws the extra rows, ``+main``: the first that does not.
MAIN, WIDE, MID = "ps1_g4_t12_q1", "ps4_g16_t2_q4_f0.25@wide", "ps3_g8_t6_q3"
CASES: dict[str, list[str]] = {
    "C0": [MAIN, WIDE, MID],
    "C0h12": [MAIN, WIDE, MID],
    "C0h12_heads": [f"{MAIN}+main", f"{MAIN}+extra", f"{WIDE}+main", f"{WIDE}+extra"],
    "C0_decunused": [MAIN, WIDE, MID],
    "C0_all3l": [MAIN, "ps1_g4_t12_q1_f0.6_all", "ps4_g4_t12_q4_f0.6_all"],
}

# The recipe module the configurations run (its model size and builders).
MODULE = "lean_v13_small"
# Samples per step on the CPU (the runs: 256).
BATCH = 16

# Metric names added after the goldens (logging only), left out of the digests.
ADDED_METRICS: tuple[str, ...] = (
    # Code review B5: labelled-step flags and the sums of the heads' ratio metrics.
    "osmlu/labelled",
    "osmlu/skill_num",
    "osmlu/skill_den",
    "envctx/labelled",
    "envctx/sse",
    "envctx/sst",
    "envctx/koppen_correct",
    "envctx/koppen_count",
    "eucrop/labelled",
    "eucrop/nll_fine",
    "eucrop/nll_coarse",
    "eucrop/hit_fine",
    "eucrop/hit_coarse",
    "eucrop/px_fine",
    "eucrop/px_coarse",
)

# Intra-op threads of the digests: CPU reductions split by the thread count, so the bits
# depend on it (not on the machine's cores); pinned, so the goldens hold under any
# OMP_NUM_THREADS cap.
DIGEST_THREADS = 4

# Digests from the code before the cleanup (josiah/fast-recipe at 3bf12be30), with
# DIGEST_THREADS intra-op threads (``python -m`` this file on the old commit).
GOLDEN: dict[str, str] = {
    "C0/ps1_g4_t12_q1": "c6f9d059db29bbc4",
    "C0/ps4_g16_t2_q4_f0.25@wide": "b2b555ed0e291bc9",
    "C0/ps3_g8_t6_q3": "d731a4220ed5378c",
    "C0h12/ps1_g4_t12_q1": "8de268804c7ebefd",
    "C0h12/ps4_g16_t2_q4_f0.25@wide": "f84a58880a45e744",
    "C0h12/ps3_g8_t6_q3": "c440f927ea10ad99",
    "C0h12_heads/ps1_g4_t12_q1+main": "af25d4e2c5ac57f4",
    "C0h12_heads/ps1_g4_t12_q1+extra": "75b05a809e24b341",
    "C0h12_heads/ps4_g16_t2_q4_f0.25@wide+main": "d8882d8c5b93d35d",
    "C0h12_heads/ps4_g16_t2_q4_f0.25@wide+extra": "4396ab835d5a429a",
    "C0_decunused/ps1_g4_t12_q1": "3706b1a73231b934",
    "C0_decunused/ps4_g16_t2_q4_f0.25@wide": "8289b8bfbc8dfcd3",
    "C0_decunused/ps3_g8_t6_q3": "0e662d3d09b867c2",
    "C0_all3l/ps1_g4_t12_q1": "c6f9d059db29bbc4",
    "C0_all3l/ps1_g4_t12_q1_f0.6_all": "76f2a3681e2d12b5",
    "C0_all3l/ps4_g4_t12_q4_f0.6_all": "1b6d019996ab3304",
}
# The same with the configurations' compiled glue (Inductor on the CPU; one case per
# configuration, ~1-2.5 min each with a cold cache): a refactor that changes the traced
# graphs shows here even where the eager steps agree.
GOLDEN_COMPILED: dict[str, str] = {
    "C0/ps1_g4_t12_q1": "33813b6a0cd8de5e",
    "C0h12/ps1_g4_t12_q1": "e34267cf8772a6af",
    "C0h12_heads/ps1_g4_t12_q1+main": "394296bfaa427ced",
    "C0h12_heads/ps1_g4_t12_q1+extra": "d9e399ca2bfbc312",
    "C0_decunused/ps1_g4_t12_q1": "2c34c38f9ce2548a",
    "C0_all3l/ps1_g4_t12_q1_f0.6_all": "c455006e980c2764",
}


def _needed_paths() -> list[Path]:
    return [
        DATASETS / name
        for name in (
            "fr_c32",
            "fr_c64",
            "fr_c32_osmlu",
            "fr_c64_osmlu",
            "fr_c32_envctx",
            "fr_c64_envctx",
            "fr_ec32_eucrop",
            "fr_ec64_eucrop",
        )
    ] + [STATS / "patch_whiten_nodrop.npz", STATS / "pheno_stats.npz"]


@contextlib.contextmanager
def recipe_env(env: dict[str, str]) -> Iterator[None]:
    """Only ``env``'s FR_* variables set (every other FR_* cleared), then restored."""
    saved = {k: v for k, v in os.environ.items() if k.startswith("FR_")}
    for k in saved:
        del os.environ[k]
    os.environ.update(env)
    try:
        yield
    finally:
        for k in [k for k in os.environ if k.startswith("FR_")]:
            del os.environ[k]
        os.environ.update(saved)


def _recipe_modules() -> tuple[Any, Any, Any, Any]:
    if str(FAST_RECIPE) not in sys.path:
        sys.path.insert(0, str(FAST_RECIPE))
    import importlib

    import lean_bench
    import lean_common as lc
    import recipe_common as rc

    module = importlib.import_module(MODULE)
    return lean_bench, lc, rc, module


# The zero-initialized training-only heads, moved off zero so that their terms reach
# the encoder's gradients.
AUX_HEADS = ("pheno_head", "landuse_head", "envctx_head", "eucrop_head")


def perturb_heads(model: Any) -> None:
    """Move each present aux head off zero (its own generator: no global draw)."""
    with torch.no_grad():
        for k, name in enumerate(AUX_HEADS):
            head = getattr(model, name, None)
            if head is None:
                continue
            gen = torch.Generator().manual_seed(5 + k)
            for p in head.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=gen))


def build(config: str, compile_glue: bool = False) -> tuple[Any, Any]:
    """The configuration's lean train module (CPU, eager, fp32) and loader.

    ``compile_glue``: with the configuration's compiled glue (Inductor on the CPU)
    instead of eager.
    """
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    lean_bench, lc, rc, recipe = _recipe_modules()
    common = lean_bench.common_components(f"goldens_{config}")
    model_config = recipe.build_model_config(common)
    torch.manual_seed(0)
    model = model_config.build()
    perturb_heads(model)
    module_config = lc.build_train_module_config(
        common, BATCH, recipe.LR, recipe.WARMUP
    )
    assert isinstance(module_config, LeanLatentMIMTrainModuleConfig)
    module_config = dataclasses.replace(
        module_config,
        compile_model=False,
        compile_glue=compile_glue and module_config.compile_glue,
        autocast_precision=None,
        cuda_graphs=False,
        dp_config=None,
        scheduler=None,
    )
    loader_config = lc.build_dataloader_config(common, BATCH)
    loader_config.num_io_threads = 16
    loader = loader_config.build(lc.build_dataset_config(common).build())
    loader.reshuffle(1)
    module = module_config.build(model, device=torch.device("cpu"))
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    return module, loader


def find_step(loader: Any, case: str) -> tuple[int, int]:
    """``(bucket index, epoch step)`` of a case (``name[+main|+extra]``)."""
    name, _, source = case.partition("+")
    names = [str(b) for b in loader.buckets]
    index = names.index(name)
    bucket = loader.buckets[index]
    for step in range(loader.total_batches):
        drawn, _ = loader.draw_bucket(step, loader.step_rng(step))
        if drawn != index:
            continue
        extra = loader.step_source(bucket, step) != bucket.source
        if not source or extra == (source == "extra"):
            return index, step
    raise AssertionError(f"no step of {case}")


def step_record(module: Any, batch: Any, index: int) -> dict[str, Any]:
    """One step from a fixed seed: metrics by name, gradients by parameter name."""
    torch.manual_seed(1234)
    values = module.run_lean_step(batch)
    names = {id(p): n for n, p in module.model.named_parameters()}
    metrics = dict(zip(module._states[index].metric_names, values))
    assert module._grad_params is not None
    grads = {names[id(p)]: p.grad.detach().clone() for p in module._grad_params}
    return {"metrics": metrics, "grads": grads}


def digest(record: dict[str, Any]) -> str:
    """Digest of the metric names and values (but :data:`ADDED_METRICS`), named grads."""
    h = hashlib.sha256()
    kept = {k: v for k, v in record["metrics"].items() if k not in ADDED_METRICS}
    h.update(json.dumps(list(kept)).encode())
    for value in kept.values():
        h.update(value.numpy().tobytes())
    for name, grad in record["grads"].items():
        h.update(name.encode())
        h.update(grad.numpy().tobytes())
    return h.hexdigest()[:16]


def config_records(
    config: str, compile_glue: bool = False, cases: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """The cases of a configuration (default: all): ``{case: record}``."""
    precision = torch.get_float32_matmul_precision()
    threads = torch.get_num_threads()
    torch.set_num_threads(DIGEST_THREADS)
    out = {}
    try:
        with recipe_env(CONFIGS[config]):
            module, loader = build(config, compile_glue)
            try:
                # After the build: the recipe imports set "medium" (bf16 CPU GEMMs).
                torch.set_float32_matmul_precision("highest")
                for case in cases or CASES[config]:
                    index, step = find_step(loader, case)
                    module._state(index)
                    batch = loader._make_batch(step)
                    out[case] = step_record(module, batch, index)
            finally:
                torch.set_float32_matmul_precision(precision)
                for source in loader.sources():
                    source.close()
    finally:
        torch.set_num_threads(threads)
    return out


def _skip_without_data() -> None:
    missing = [str(p) for p in _needed_paths() if not p.exists()]
    if missing:
        pytest.skip(f"needs the fast-recipe sets and statistics: {missing}")


@pytest.mark.parametrize("config", list(CONFIGS))
def test_config_steps_are_the_goldens(config: str) -> None:
    """Each configuration's steps (metrics, gradients) are bitwise the goldens."""
    _skip_without_data()
    records = config_records(config)
    got = {f"{config}/{case}": digest(r) for case, r in records.items()}
    want = {k: v for k, v in GOLDEN.items() if k.startswith(f"{config}/")}
    assert got == want


@pytest.mark.parametrize("key", list(GOLDEN_COMPILED))
def test_compiled_config_steps_are_the_goldens(key: str) -> None:
    """With the compiled glue: each configuration's case is bitwise the golden."""
    _skip_without_data()
    config, case = key.split("/", 1)
    records = config_records(config, compile_glue=True, cases=[case])
    assert digest(records[case]) == GOLDEN_COMPILED[key]


def _checksums(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "metrics": {k: float(v) for k, v in record["metrics"].items()},
        "grads": {
            k: hashlib.sha256(g.numpy().tobytes()).hexdigest()[:16]
            for k, g in record["grads"].items()
        },
    }


def main() -> None:
    """Print every case's digest (``--json DIR``: and its metrics and grad checksums)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=None, help="write per-case details here")
    parser.add_argument("--config", action="append", default=None)
    parser.add_argument("--case", action="append", default=None)
    parser.add_argument(
        "--compile-glue", action="store_true", help="the compiled glue (Inductor, CPU)"
    )
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    out = {}
    for config in args.config or list(CONFIGS):
        start = time.monotonic()
        records = config_records(config, args.compile_glue, args.case)
        for case, record in records.items():
            key = f"{config}/{case}" + ("+compiled" if args.compile_glue else "")
            out[key] = digest(record)
            print(f'    "{key}": "{out[key]}",', flush=True)
            if args.json:
                path = Path(args.json) / f"{key.replace('/', '__')}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(_checksums(record), indent=1))
        print(f"# {config}: {time.monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
