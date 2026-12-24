"""Benchmark the lean 1-GPU training step against today's LatentMIM step.

Builds the v1.3 model (AttentionPooler, supervision heads, [128, 64] student) at a given
size and times training steps without the olmo-core Trainer (a stub stands in for it),
so the numbers are the model step alone. Per bucket:

* ``lean``: :class:`LeanLatentMIMTrainModule` (GPU assembly + masking, static bounds,
  one CUDA graph per bucket, eager fused AdamW);
* ``base``: today's :class:`LatentMIMTrainModule` (cast-once, per-block compile, optionally
  whole-forward compile) on the same batches, assembled on the GPU by the lean assembler
  and handed over on the CPU as the v1.3 loader hands them over.

Then a mixed run of the lean loader (real data, buckets drawn per step) measures the
end-to-end samples/s including data loading. Writes one JSON with every number.
``--views 2 [--contrast instance|dense|none]`` times the lean path's two-view step
(samples/s still count samples, each run as two masked views). ``--module <recipe.py>``
builds the model with that recipe module's ``build_model_config`` instead of the v1.3
model at ``--size`` (e.g. ``scripts/fast_recipe/lean_fact_base.py``).

Usage (from the repo root)::

    python scripts/fast_recipe/lean_bench.py --size base --batch 64 --preset v13_like \
        --out /weka/.../bench.json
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "official"))

import numpy as np  # noqa: E402
import recipe_common as rc  # noqa: E402
import torch  # noqa: E402
from upath import UPath  # noqa: E402
from v1_2.base import _tokenization_config  # noqa: E402
from v1_3 import base as v13  # noqa: E402

from olmoearth_pretrain.data.lean_loader import (  # noqa: E402
    CompactSource,
    CompactSourceConfig,
    LeanDataLoader,
)
from olmoearth_pretrain.datatypes import MaskValue  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.train.lean.buckets import (  # noqa: E402
    BUCKET_PRESETS,
    WIDE_SOURCE,
    LeanBucket,
    cap_location_queries,
)
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)
from olmoearth_pretrain.train.train_module.lean_latent_mim import (  # noqa: E402
    LeanLatentMIMTrainModuleConfig,
)

log = logging.getLogger("lean_bench")

SIZES = {
    "base": ("base_shallow_decoder", 768),
    "small": ("small_shallow_decoder", 384),
    "tiny": ("tiny_shallow_decoder", 192),
}
H100_BF16_DENSE = 989e12
COMPACT = "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32"
# The 64 px set that buckets with source "wide" read (e.g. preset v13_like_wide).
COMPACT_WIDE = "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c64"


class StubTrainer:
    """The few Trainer attributes the train modules touch outside the Trainer."""

    def __init__(self, data_loader: Any) -> None:
        """Wrap a data loader."""
        self.data_loader = data_loader
        self.global_step = 0
        self.max_steps = 10**9
        self.training_complete = False
        self.global_batch_size = data_loader.global_batch_size
        self.dp_process_group = None
        self.load_path = None

    def record_metric(self, *args: Any, **kwargs: Any) -> None:
        """Drop metrics."""


def load_recipe(path: str) -> Any:
    """Import a recipe module from its path (as the train / eval jobs do)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def common_components(run_name: str) -> CommonComponents:
    """The v1.3 training modalities and tokenization, without a launch config."""
    return CommonComponents(
        run_name=run_name,
        save_folder=os.path.join(tempfile.gettempdir(), run_name),
        training_modalities=[
            "sentinel2_l2a",
            "sentinel1",
            "landsat",
            "worldcover",
            "srtm",
            "openstreetmap_raster",
            "wri_canopy_height_map",
            "cdl",
            "worldcereal",
        ],
        tokenization_config=_tokenization_config(),
    )


def train_module_fields(
    common: CommonComponents, batch_size: int | None = None
) -> dict[str, Any]:
    """v1.3 train-module settings, single process (no DP group), fixed LR.

    ``batch_size`` sets the microbatch to the whole batch (the fast recipes' setting).
    """
    base = v13.build_train_module_config(common)
    fields = {
        f: getattr(base, f)
        for f in LatentMIMTrainModuleConfig.__dataclass_fields__
        if not f.startswith("_")
    }
    fields["dp_config"] = None
    fields["scheduler"] = None
    if batch_size is not None:
        fields["rank_microbatch_size"] = batch_size
    return fields


def parse_buckets(args: argparse.Namespace) -> list[LeanBucket]:
    """Buckets from --preset or --bucket ps,grid,t,q entries."""
    if args.bucket:
        out = []
        for spec in args.bucket:
            ps, g, t, q = (int(x) for x in spec.split(","))
            out.append(
                LeanBucket(
                    patch_size=ps, grid=g, timesteps=t, location_query_patch_size=q
                )
            )
        return out
    return list(BUCKET_PRESETS[args.preset])


def wide_sources(
    args: argparse.Namespace, common: Any, buckets: list[LeanBucket]
) -> dict[str, CompactSource]:
    """The wide set (``args.wide_dir``, pread) if any bucket reads it."""
    if not any(b.source == WIDE_SOURCE for b in buckets):
        return {}
    wide = CompactSourceConfig(
        compact_dir=args.wide_dir,
        training_modalities=common.training_modalities,
        num_samples=args.wide_rows,
    ).build()
    wide.prepare()
    return {WIDE_SOURCE: wide}


def sync(device: torch.device) -> None:
    """Synchronize if CUDA."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_steps(fn: Any, steps: int, device: torch.device) -> float:
    """Mean seconds per call of ``fn`` over ``steps`` calls (synchronized)."""
    sync(device)
    start = time.perf_counter()
    for _ in range(steps):
        fn()
    sync(device)
    return (time.perf_counter() - start) / steps


def token_stats(sample: Any, patch_size: int) -> dict[str, float]:
    """Mean encoder / decoder tokens per sample, counted on the token grid."""
    enc = dec = 0.0
    b = sample.timestamps.shape[0]
    for name in sample.modalities:
        mask = getattr(sample, sample.get_masked_modality_name(name))[
            :, ::patch_size, ::patch_size
        ]
        enc += (mask == MaskValue.ONLINE_ENCODER.value).sum().item()
        dec += (mask == MaskValue.DECODER.value).sum().item()
    return {"enc": enc / b, "dec": dec / b}


def count_flops(fn: Any) -> float:
    """FLOPs (matmul/attention ops) of ``fn``, run with compiled code forced eager."""
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with torch.compiler.set_stance("force_eager"), counter:
        fn()
    return float(counter.get_total_flops())


class CaptureProbe:
    """Record ops in an eager step that a CUDA graph cannot capture.

    Host-to-device copies (a CPU tensor input to an op with a CUDA output), host
    syncs (``item``, ``nonzero``, boolean-mask indexing). Each hit keeps its Python
    stack.
    """

    SYNC_OPS = {
        "aten._local_scalar_dense",
        "aten.nonzero",
        "aten.masked_select",
        "aten._unique2",
        "aten.unique_consecutive",
        "aten.unique_dim",
    }

    def __init__(self) -> None:
        """Start with no hits."""
        self.hits: dict[str, dict[str, Any]] = {}

    def run(self, fn: Any) -> None:
        """Run ``fn`` eagerly under the probe."""
        import traceback

        from torch.utils import _pytree as pytree
        from torch.utils._python_dispatch import TorchDispatchMode

        probe = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                kwargs = kwargs or {}
                name = str(func.overloadpacket)
                leaves = pytree.tree_leaves((args, kwargs))
                cpu_in = [
                    t
                    for t in leaves
                    if isinstance(t, torch.Tensor)
                    and t.device.type == "cpu"
                    and t.dim() > 0
                ]
                bool_index = name in (
                    "aten.index",
                    "aten.index_put",
                    "aten.index_put_",
                ) and any(
                    isinstance(t, torch.Tensor) and t.dtype == torch.bool
                    for t in leaves[1:]
                )
                out = func(*args, **kwargs)
                out_cuda = any(
                    isinstance(t, torch.Tensor) and t.is_cuda
                    for t in pytree.tree_leaves(out)
                )
                reason = None
                if cpu_in and out_cuda:
                    reason = "h2d"
                elif name in CaptureProbe.SYNC_OPS:
                    reason = "sync"
                elif bool_index:
                    reason = "bool-index"
                if reason is not None:
                    frames = [
                        f
                        for f in traceback.extract_stack()[:-1]
                        if "/olmoearth_pretrain/" in f.filename
                    ]
                    where = (
                        f"{frames[-1].filename.split('/olmoearth_pretrain/')[-1]}:"
                        f"{frames[-1].lineno}"
                        if frames
                        else "?"
                    )
                    key = f"{reason} {name} @ {where}"
                    stack = "".join(traceback.format_list(frames[-6:]))
                    hit = probe.hits.setdefault(key, {"count": 0, "stack": stack})
                    hit["count"] += 1
                return out

        with torch.compiler.set_stance("force_eager"), Mode():
            fn()


class Phase:
    """Run a benchmark phase; record its error instead of stopping the job."""

    def __init__(self, results: dict[str, Any], name: str) -> None:
        """Name the phase."""
        self.results, self.name = results, name

    def __enter__(self) -> "Phase":
        """Start."""
        self.start = time.monotonic()
        log.info(f"=== phase {self.name}")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        """Record duration and any error."""
        import traceback

        self.results.setdefault("phases", {})[self.name] = {
            "seconds": time.monotonic() - self.start,
            "error": None
            if exc is None
            else "".join(traceback.format_exception(exc_type, exc, tb))[-3000:],
        }
        if exc is not None:
            log.error(f"phase {self.name} failed: {exc!r}")
        return True


def main() -> None:
    """Run the benchmark."""
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="base", choices=sorted(SIZES))
    p.add_argument(
        "--module",
        default=None,
        help="recipe module (path) whose build_model_config builds the model "
        "(instead of --size)",
    )
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--preset", default="v13_like")
    p.add_argument("--bucket", action="append", help="ps,grid,t,q (repeatable)")
    p.add_argument("--paths", default="base,lean,mixed")
    p.add_argument("--steps", type=int, default=30, help="timed steps per bucket")
    p.add_argument("--mixed-steps", type=int, default=300)
    p.add_argument("--num-samples", type=int, default=20000)
    p.add_argument("--in-memory", action="store_true")
    p.add_argument("--compact-dir", default=COMPACT)
    p.add_argument(
        "--wide-dir",
        default=COMPACT_WIDE,
        help="64 px set for buckets with source 'wide' (opened only if one is used)",
    )
    p.add_argument(
        "--wide-rows", type=int, default=None, help="rows of the wide set (pread)"
    )
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--base-forward-compile", action="store_true")
    p.add_argument("--lean-static-compile", action="store_true")
    p.add_argument("--lean-dynamic-compile", action="store_true")
    p.add_argument(
        "--sdpa",
        default="default",
        choices=["cudnn", "default"],
        help="lean SDPA order",
    )
    p.add_argument("--probe", action="store_true", help="probe capture safety first")
    p.add_argument(
        "--profile",
        type=int,
        default=-1,
        help="bucket index to profile (graph replays)",
    )
    p.add_argument("--flops", action="store_true")
    p.add_argument(
        "--views", type=int, default=1, help="lean path: masked views per sample"
    )
    p.add_argument(
        "--contrast",
        default=None,
        choices=["none", "instance", "dense"],
        help="lean path, --views 2: the view contrast (default instance)",
    )
    p.add_argument(
        "--skip-unused", action="store_true", help="lean: skip_unused_tokens (exact)"
    )
    p.add_argument(
        "--sup-direct", action="store_true", help="lean: supervision_direct (exact)"
    )
    p.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="cap location queries per sample (coarser query patch sizes)",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--io-threads", type=int, default=16)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        if device.index is None:
            device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
    torch.manual_seed(0)

    size_name, pooler_dim = SIZES[args.size]
    common = common_components(f"lean_bench_{args.size}")
    buckets = cap_location_queries(parse_buckets(args), args.max_queries)
    weights = np.array([b.weight for b in buckets], dtype=np.float64)
    weights /= weights.sum()
    results: dict[str, Any] = {
        "args": vars(args),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if cuda else "cpu",
        "inductor_cache": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
        "buckets": {
            str(b): {"bucket": b.key, "weight": float(w)}
            for b, w in zip(buckets, weights)
        },
    }

    def save() -> None:
        text = json.dumps(results, indent=1, default=str)
        if args.out:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w") as f:
                f.write(text)

    source = CompactSourceConfig(
        compact_dir=args.compact_dir,
        training_modalities=common.training_modalities,
        num_samples=args.num_samples,
        in_memory=args.in_memory,
    ).build()
    t0 = time.monotonic()
    source.prepare()
    results["source_prepare_s"] = time.monotonic() - t0
    dl_config = v13.build_dataloader_config(common)
    loader = LeanDataLoader(
        source=source,
        extra_sources=wide_sources(args, common, buckets),
        work_dir=UPath(os.path.join(tempfile.gettempdir(), "lean_bench")),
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

    recipe = load_recipe(args.module) if args.module else None

    def build_model() -> Any:
        torch.manual_seed(0)
        if recipe is not None:
            model = recipe.build_model_config(common).build()
        else:
            model = rc.build_v13_sized_model_config(
                common, size_name, pooler_dim
            ).build()
        return model.to(device)

    def lean_module(compile_blocks: bool, graphs: bool) -> Any:
        fields = train_module_fields(common, args.batch)
        fields["cast_linear_weights_once"] = False
        fields["compile_model"] = compile_blocks
        fields["compile_model_forward"] = compile_blocks and args.lean_dynamic_compile
        if not cuda:
            fields["autocast_precision"] = None
        extra = (
            {"sdpa_backends": ["CUDNN_ATTENTION", "EFFICIENT_ATTENTION", "MATH"]}
            if args.sdpa == "cudnn"
            else {}
        )
        if args.views > 1:
            extra["num_views"] = args.views
            extra["view_contrast"] = args.contrast or "instance"
        extra["skip_unused_tokens"] = args.skip_unused
        extra["supervision_direct"] = args.sup_direct
        module = LeanLatentMIMTrainModuleConfig(
            **fields,
            cuda_graphs=graphs,
            compile_static_forward=compile_blocks and args.lean_static_compile,
            **extra,
        ).build(build_model(), device=device)
        module._trainer = StubTrainer(loader)  # type: ignore[assignment]
        module.attach_lean_loader(loader)
        return module

    # Real-data batches, one per bucket, assembled on the GPU (shared by both paths).
    assembled: dict[int, Any] = {}
    with Phase(results, "assemble"):
        helper = lean_module(compile_blocks=False, graphs=False)
        results["encoder_params"] = sum(
            p.numel() for p in helper.model.encoder.parameters()
        )
        results["model_params"] = sum(p.numel() for p in helper.model.parameters())
        assert helper._assembler is not None
        rng = np.random.default_rng(0)
        for i, bucket in enumerate(buckets):
            bucket_batch = bucket.resolved_batch_size(args.batch)
            rows = rng.choice(len(source), size=bucket_batch, replace=False)
            plan = loader.plan(bucket, rows, rng)
            raw = loader._alloc_raw(bucket, bucket_batch)
            stored = source.sample_indices[rows]
            arrays = {k: v.numpy() for k, v in raw.items()}
            for j in range(bucket_batch):
                for name in source.training_modalities:
                    source.read_lines(
                        name, int(stored[j]), int(plan["start_h"][j]), arrays[name][j]
                    )
            batch = loader._to_batch(i, raw, plan, stored)
            data = batch.data
            with torch.no_grad():
                sample = helper._assembler(
                    {k: v.to(device) for k, v in data.raw.items()},
                    data.col0.to(device),
                    data.slots.to(device),
                    data.valid_mt.to(device),
                    data.present.to(device),
                    data.timestamps.to(device),
                    patch_size=bucket.patch_size,
                    grid=bucket.grid,
                )
            assembled[i] = (batch, sample)
            entry = results["buckets"][str(bucket)]
            entry["tokens_real"] = token_stats(sample, bucket.patch_size)
            entry["tokens_real"]["st_tokens"] = 3 * bucket.grid**2 * bucket.timesteps
            b = helper.bounds_for(bucket)
            entry["bounds"] = {
                "encoder": b.encoder,
                "decoder": b.decoder,
                "decoded_per_modality": b.decoded_per_modality,
            }
        del helper
    save()

    if "base" in args.paths:
        with Phase(results, "base"):
            fields = train_module_fields(common, args.batch)
            fields["compile_model"] = not args.no_compile
            fields["compile_model_forward"] = args.base_forward_compile
            if not cuda:
                fields["autocast_precision"] = None
                fields["cast_linear_weights_once"] = False
            base = LatentMIMTrainModuleConfig(**fields).build(
                build_model(), device=device
            )
            base._trainer = StubTrainer(loader)  # type: ignore[assignment]
            for i, bucket in enumerate(buckets):
                entry = results["buckets"][str(bucket)]
                _, sample = assembled[i]
                cpu = sample.to_device(torch.device("cpu"))
                if cuda:
                    cpu = type(cpu)(
                        **{
                            k: (v.pin_memory() if isinstance(v, torch.Tensor) else v)
                            for k, v in cpu.as_dict().items()
                        }
                    )
                batch = (bucket.patch_size, cpu, bucket.query_patch_size)

                def base_step(batch: Any = batch) -> None:
                    base.train_batch(batch)
                    base.optim_step()
                    base.zero_grads()

                t0 = time.monotonic()
                base_step()
                sync(device)
                entry["base_first_step_s"] = time.monotonic() - t0
                for _ in range(2):
                    base_step()
                if cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                sec = time_steps(base_step, args.steps, device)
                entry["base_ms"] = sec * 1e3
                entry["base_samples_per_s"] = (
                    bucket.resolved_batch_size(args.batch) / sec
                )
                if cuda:
                    entry["base_peak_mem_gib"] = (
                        torch.cuda.max_memory_allocated(device) / 2**30
                    )
                log.info(f"base {bucket}: {entry['base_ms']:.1f} ms/step")
                save()
            del base
            if cuda:
                torch.cuda.empty_cache()

    if args.probe and cuda:
        with Phase(results, "probe"):
            probe_module = lean_module(compile_blocks=False, graphs=False)
            probe = CaptureProbe()
            for i, bucket in enumerate(buckets[:3]):
                state = probe_module._state(i)
                batch, _ = assembled[i]
                for key, tensor in batch.data.tensors().items():
                    state.inputs[key].copy_(tensor)
                probe.run(lambda state=state: probe_module._step(state))
            results["probe_hits"] = probe.hits
            for key, hit in probe.hits.items():
                log.warning(f"probe: {key} x{hit['count']}\n{hit['stack']}")
            del probe_module
        save()

    lean = None
    if "lean" in args.paths:
        with Phase(results, "lean_prepare"):
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            lean = lean_module(
                compile_blocks=not args.no_compile, graphs=not args.no_graphs
            )
            t0 = time.monotonic()
            report = lean.prepare_all_buckets()
            results["lean_prepare_all_s"] = time.monotonic() - t0
            for bucket in buckets:
                entry = results["buckets"][str(bucket)]
                entry["lean_warmup_s"] = report[str(bucket)]["warmup_s"]
                entry["lean_capture_s"] = report[str(bucket)]["capture_s"]
            if cuda:
                results["lean_peak_mem_after_capture_gib"] = (
                    torch.cuda.max_memory_allocated(device) / 2**30
                )
        save()
        with Phase(results, "lean_steps"):
            assert lean is not None
            for i, bucket in enumerate(buckets):
                entry = results["buckets"][str(bucket)]
                batch, _ = assembled[i]

                def lean_step(batch: Any = batch) -> None:
                    lean.run_lean_step(batch)
                    lean.optim_step()

                for _ in range(3):
                    lean_step()
                sec = time_steps(lean_step, args.steps, device)
                entry["lean_ms"] = sec * 1e3
                bucket_batch = bucket.resolved_batch_size(args.batch)
                entry["lean_samples_per_s"] = bucket_batch / sec
                entry["lean_enc_tokens_per_s"] = (
                    entry["tokens_real"]["enc"] * bucket_batch / sec
                )
                if "base_ms" in entry:
                    entry["speedup"] = entry["base_ms"] / entry["lean_ms"]
                log.info(f"lean {bucket}: {entry['lean_ms']:.1f} ms/step")
                save()
        if args.flops:
            with Phase(results, "flops"):
                assert lean is not None
                for i, bucket in enumerate(buckets):
                    entry = results["buckets"][str(bucket)]
                    state = lean._states[i]
                    batch, _ = assembled[i]
                    for key, tensor in batch.data.tensors().items():
                        state.inputs[key].copy_(tensor)
                    flops = count_flops(lambda state=state: lean._step(state))
                    entry["step_flops"] = flops
                    if "lean_ms" in entry:
                        entry["lean_mfu"] = (
                            flops / (entry["lean_ms"] / 1e3) / H100_BF16_DENSE
                        )
                    if "base_ms" in entry:
                        entry["base_mfu"] = (
                            flops / (entry["base_ms"] / 1e3) / H100_BF16_DENSE
                        )
                save()

    if args.profile >= 0 and lean is not None and cuda:
        with Phase(results, "profile"):
            from torch.profiler import ProfilerActivity, profile

            i = args.profile
            batch, _ = assembled[i]

            def prof_step() -> None:
                lean.run_lean_step(batch)
                lean.optim_step()

            for _ in range(3):
                prof_step()
            sync(device)
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                for _ in range(5):
                    prof_step()
                sync(device)
            table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=60)
            results["profile_bucket"] = str(buckets[i])
            results["profile_table"] = table
            out_dir = os.path.dirname(args.out) if args.out else tempfile.gettempdir()
            prof.export_chrome_trace(os.path.join(out_dir, f"trace_{buckets[i]}.json"))
            log.info(table)
        save()

    # Weighted means over the bucket mix (each bucket timed on its own).
    batches = np.array([b.resolved_batch_size(args.batch) for b in buckets])
    mean_batch = float(np.dot(weights, batches))
    for path in ("lean", "base"):
        ms = [results["buckets"][str(b)].get(f"{path}_ms") for b in buckets]
        if all(m is not None for m in ms):
            mean_ms = float(np.dot(weights, ms))
            enc = [results["buckets"][str(b)]["tokens_real"]["enc"] for b in buckets]
            results[f"{path}_mix"] = {
                "ms_per_step": mean_ms,
                "samples_per_s": mean_batch / mean_ms * 1e3,
                "enc_tokens_per_sample": float(np.dot(weights * batches, enc))
                / mean_batch,
                "enc_tokens_per_s": float(np.dot(weights * batches, enc))
                / mean_ms
                * 1e3,
            }
            flops = [results["buckets"][str(b)].get("step_flops") for b in buckets]
            if all(f is not None for f in flops):
                results[f"{path}_mix"]["mfu"] = (
                    float(np.dot(weights, flops)) / (mean_ms / 1e3) / H100_BF16_DENSE
                )
    if "lean_mix" in results and "base_mix" in results:
        results["mix_speedup"] = (
            results["base_mix"]["ms_per_step"] / results["lean_mix"]["ms_per_step"]
        )
    save()

    if "mixed" in args.paths and lean is not None and args.mixed_steps > 0:
        with Phase(results, "mixed"):
            it = iter(loader)
            wait = 0.0
            samples = 0
            losses = []
            for _ in range(5):  # let the loader fill its queue
                pass
            sync(device)
            start = time.perf_counter()
            for step in range(args.mixed_steps):
                t_wait = time.perf_counter()
                try:
                    batch = next(it)
                except StopIteration:
                    loader.reset()
                    loader.reshuffle()
                    it = iter(loader)
                    batch = next(it)
                wait += time.perf_counter() - t_wait
                samples += batch.data.batch_size
                out = lean.run_lean_step(batch)
                lean.optim_step()
                if step % 50 == 0:
                    losses.append(float(out[0]))
            sync(device)
            elapsed = time.perf_counter() - start
            results["mixed"] = {
                "steps": args.mixed_steps,
                "seconds": elapsed,
                "ms_per_step": elapsed / args.mixed_steps * 1e3,
                "samples_per_s": samples / elapsed,
                "loader_wait_s": wait,
                "loss_every_50": losses,
            }
            if cuda:
                results["mixed"]["peak_mem_gib"] = (
                    torch.cuda.max_memory_allocated(device) / 2**30
                )
            log.info(f"mixed: {results['mixed']}")
    save()
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
