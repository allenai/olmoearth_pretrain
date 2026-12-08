"""Whole-forward compile vs per-block compile: same-run, same-batch replays.

Today the RC recipe compiles each transformer ``Block`` (and the supervision head) on
its own (``compile_model``) and runs the rest of ``LatentMIMTrainModule.model_forward``
eagerly. ``compile_model_forward`` compiles ``model_forward`` as one function with
dynamic shapes instead (Dynamo inlines the per-block compiled blocks into its graphs).
This run (compiled RC recipe, one node) measures one against the other on the same
node, batch and RNG state, and trains with the whole-forward compile so that its
recompiles over thousands of sampler draws (patch sizes, grids, timesteps, location
query patch sizes) are seen.

**Replays.** From ``WHOLE_WARMUP`` on, every ``WHOLE_EVERY`` steps, before the real
step, the current batch is run through three variants, each as a forward + backward
(``train_batch(dry_run=True)``) from the same saved RNG state (torch CPU and CUDA,
``random``, numpy), updating nothing:

    PERBLOCK   per-block compile, eager model_forward (today's training step)
    PERBLOCK2  the same again: the noise floor
    WHOLE      compiled model_forward (what the real steps run)

Each variant is timed from a device sync before to a device sync after (``wall_s``)
and up to the return of ``train_batch`` (``dispatch_s``; it includes the
per-microbatch NaN check's host sync). The variant order is shuffled per replay by an
RNG seeded with ``WHOLE_SEED`` and the replay index, so it is the same on every rank.
The first ``WHOLE_DISCARD`` replays are dropped from the summary (the per-block
compile of the PERBLOCK variants happens in the first replay).

**Switching.** The train module is built with ``compile_model=True`` and
``compile_model_forward=True``: the blocks are compiled in place
(``nn.Module.compile``) and ``module.model_forward`` is an instance attribute holding
the compiled function. PERBLOCK removes that attribute for the variant, so
``train_batch`` calls the class's eager ``model_forward`` (which calls the compiled
blocks), and puts the same compiled function back after it; its Dynamo cache is kept.

**Compile counters.** Run with ``TORCH_LOGS=recompiles`` (set on the Beaker job).
Every recompile Dynamo logs (``torch._dynamo.guards.__recompiles``) and every
"hit config.recompile_limit" warning (a frame that falls back to eager from then on)
is counted, and appended with the step and the first lines of the message to
``<save_folder>/whole_compile/rank{R}_events.csv``. Each real step records
``whole/unique_graphs``, ``whole/recompiles`` and ``whole/limit_hits`` (max over
ranks) to W&B. From real step ``WHOLE_MAX_RECOMPILE_STEP`` on, every step (with its
replays) that still recompiles logs a "WHOLE_RECOMPILE_AFTER_PLATEAU" warning; the
run goes on.

**Training is untouched.** Replays run before the real step, after the trainer's
``zero_grads``. After each variant every gradient is set to None (the trainer's
``zero_grad(set_to_none=True)`` state). Cast-once (``train/cast_once.py``) needs nothing
more: ``begin_step`` re-copies the bf16 weights from the unchanged fp32 masters and resets
``_grad32_in_use``, ``collect_grads`` clears the bf16 copies' gradients, and the real step
overwrites ``_grad32`` before using it. ``dry_run`` skips the target-encoder update and
the metric recording. The RNG state is restored before the real step, and the compiled
``model_forward`` is put back after each variant.

**Output.** Every rank appends one row per variant to
``<save_folder>/whole_compile/rank{R}.csv``:

    step, replay, pos, variant, wall_s, dispatch_s, unique_graphs, recompiles, limit_hits

Each replay also records ``whole/WHOLE_minus_PERBLOCK_ms`` and
``whole/PERBLOCK2_minus_PERBLOCK_ms`` (wall, mean over ranks) and
``whole/PERBLOCK_ms`` to W&B. Three steps before the end, rank 0 logs
"WHOLE_SUMMARY": the median and mean of each paired difference (variant minus
PERBLOCK in the same replay, all ranks) with bootstrap 95% CIs over replays, and the
compile counters (unique graphs, recompiles, limit hits) per rank, with the steps of
the last recompile and of any limit hit.

Unlike ``profile_stepfix_replay.py`` this does not import ``profile_step`` (its
``record_function`` wrappers and synced all-reduce timing): the real steps are the
plain RC step with the whole-forward compile.
"""

import contextlib
import functools
import logging
import os
import random
import sys
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from olmo_core.launch.beaker import BeakerEnvVar
from olmo_core.train.callbacks import Callback
from olmo_core.train.common import Duration, LoadStrategy, ReduceType

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components as _rc_build_common_components,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_train_module_config as _rc_build_train_module_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_trainer_config as _rc_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)
from olmoearth_pretrain.train.train_module.train_module import (  # noqa: E402
    OlmoEarthTrainModule,
)

logger = logging.getLogger(__name__)

#: Settings, read from the environment (forwarded to the Beaker job when set at launch).
ENV_DEFAULTS = {
    "WHOLE_STEPS": "3001",
    "WHOLE_WARMUP": "300",
    "WHOLE_EVERY": "3",
    "WHOLE_DISCARD": "5",
    "WHOLE_SEED": "0",
    "WHOLE_MAX_RECOMPILE_STEP": "150",
    "CUDA_LAUNCH_BLOCKING": "0",
}
STEPS = int(os.environ.get("WHOLE_STEPS", ENV_DEFAULTS["WHOLE_STEPS"]))
WARMUP = int(os.environ.get("WHOLE_WARMUP", ENV_DEFAULTS["WHOLE_WARMUP"]))
EVERY = int(os.environ.get("WHOLE_EVERY", ENV_DEFAULTS["WHOLE_EVERY"]))
DISCARD = int(os.environ.get("WHOLE_DISCARD", ENV_DEFAULTS["WHOLE_DISCARD"]))
SEED = int(os.environ.get("WHOLE_SEED", ENV_DEFAULTS["WHOLE_SEED"]))
#: Real step after which a recompile is logged as a warning (the variants should have
#: plateaued by then).
MAX_RECOMPILE_STEP = int(
    os.environ.get("WHOLE_MAX_RECOMPILE_STEP", ENV_DEFAULTS["WHOLE_MAX_RECOMPILE_STEP"])
)
WANDB_PROJECT = "josiahs_v1_3_profile"

VARIANTS = ("PERBLOCK", "PERBLOCK2", "WHOLE")
REFERENCE = "PERBLOCK"
CSV_COLUMNS = (
    "step",
    "replay",
    "pos",
    "variant",
    "wall_s",
    "dispatch_s",
    "unique_graphs",
    "recompiles",
    "limit_hits",
)

_orig_train_batch = LatentMIMTrainModule.train_batch


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _barrier(module: OlmoEarthTrainModule) -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier(group=module.dp_process_group)
    _sync()


def _unique_graphs() -> int:
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


class _CompileEvents(logging.Handler):
    """Counts Dynamo's recompile messages and recompile-limit warnings."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.step = -1
        self.recompiles = 0
        self.limit_hits = 0
        self.rows: list[tuple[int, str, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if record.name.endswith("__recompiles"):
            self.recompiles += 1
            kind = "recompile"
        elif "hit config." in msg:
            self.limit_hits += 1
            kind = "limit_hit"
        else:
            return
        text = " / ".join(line.strip() for line in msg.splitlines()[:3])
        self.rows.append((self.step, kind, text.replace(",", ";")))


_events = _CompileEvents()
# Recompile messages need TORCH_LOGS=recompiles; the limit warning is logged anyway.
logging.getLogger("torch._dynamo.guards.__recompiles").addHandler(_events)
logging.getLogger("torch._dynamo.convert_frame").addHandler(_events)


class _RngState:
    """Torch CPU and current-device CUDA generators, ``random`` and numpy."""

    def __init__(self) -> None:
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        self.py = random.getstate()
        self.np = np.random.get_state()

    def restore(self) -> None:
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda)
        random.setstate(self.py)
        np.random.set_state(self.np)


@contextlib.contextmanager
def _variant(module: LatentMIMTrainModule, name: str) -> Generator[None, None, None]:
    """Run the body with the eager ``model_forward`` unless ``name`` is WHOLE."""
    compiled = module.__dict__["model_forward"]
    try:
        if name != "WHOLE":
            del module.model_forward
        yield
    finally:
        module.model_forward = compiled  # type: ignore[method-assign]


def _drop_grads(module: OlmoEarthTrainModule) -> None:
    """The trainer's post-step state: every gradient None."""
    module.zero_grads()
    for p in module.model.parameters():
        p.grad = None


class _ReplayState:
    """Per-process replay bookkeeping, created on the first replay."""

    def __init__(self, module: LatentMIMTrainModule) -> None:
        if "model_forward" not in module.__dict__:
            raise RuntimeError(
                "profile_whole_compile needs train_module.compile_model_forward=true"
            )
        blocks = [m for m in module.model.modules() if type(m).__name__ == "Block"]
        compiled = sum(b._compiled_call_impl is not None for b in blocks)
        logger.info(
            "WHOLE_SWITCH blocks=%d (compiled: %d) recompile_limit=%d",
            len(blocks),
            compiled,
            torch._dynamo.config.recompile_limit,
        )
        if not compiled:
            logger.warning("WHOLE_SWITCH blocks not compiled: PERBLOCK is all eager")
        self.count = 0
        rank = dist.get_rank() if dist.is_initialized() else 0
        out_dir = _out_dir(module)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.csv = out_dir / f"rank{rank}.csv"
        if not self.csv.exists():
            self.csv.write_text(",".join(CSV_COLUMNS) + "\n")


def _out_dir(module: OlmoEarthTrainModule) -> Path:
    return Path(str(module.trainer.work_dir)) / "whole_compile"


def _write_events(module: OlmoEarthTrainModule) -> None:
    """Append the compile events seen since the last call to this rank's events CSV."""
    if not _events.rows:
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    out_dir = _out_dir(module)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"rank{rank}_events.csv"
    new = not path.exists()
    with open(path, "a") as f:
        if new:
            f.write("step,kind,message\n")
        for step, kind, text in _events.rows:
            f.write(f"{step},{kind},{text}\n")
    _events.rows.clear()


def replay(module: LatentMIMTrainModule, batch: Any, step: int) -> list[tuple]:
    """Run every variant on ``batch`` from the current RNG state; change nothing."""
    state: _ReplayState | None = getattr(module, "_whole_state", None)
    if state is None:
        state = _ReplayState(module)
        module._whole_state = state  # type: ignore[attr-defined]
    index = state.count
    state.count += 1
    order = list(VARIANTS)
    random.Random(SEED * 1_000_003 + index).shuffle(order)  # same on every rank

    rng = _RngState()
    _drop_grads(module)
    _barrier(module)
    rows: list[tuple] = []
    wall: dict[str, float] = {}
    try:
        for pos, name in enumerate(order):
            rng.restore()
            with _variant(module, name):
                _sync()
                start = time.perf_counter()
                _orig_train_batch(module, batch, dry_run=True)
                dispatched = time.perf_counter()
                _sync()
                wall[name] = time.perf_counter() - start
            rows.append(
                (
                    step,
                    index,
                    pos,
                    name,
                    wall[name],
                    dispatched - start,
                    _unique_graphs(),
                    _events.recompiles,
                    _events.limit_hits,
                )
            )
            _drop_grads(module)
    finally:
        _drop_grads(module)
        rng.restore()

    with open(state.csv, "a") as f:
        for row in rows:
            f.write(
                ",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row)
            )
            f.write("\n")
    for name in VARIANTS:
        if name != REFERENCE:
            module.trainer.record_metric(
                f"whole/{name}_minus_{REFERENCE}_ms",
                1e3 * (wall[name] - wall[REFERENCE]),
                ReduceType.mean,
            )
    module.trainer.record_metric(
        f"whole/{REFERENCE}_ms", 1e3 * wall[REFERENCE], ReduceType.mean
    )
    return rows


@functools.wraps(_orig_train_batch)
def _replaying_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    step = self.trainer.global_step
    recompiles_before = _events.recompiles
    if not dry_run and step >= WARMUP and (step - WARMUP) % EVERY == 0:
        _events.step = step
        replay(self, batch, step)
    _events.step = step
    out = _orig_train_batch(self, batch, dry_run)
    if not dry_run and step >= MAX_RECOMPILE_STEP:
        if _events.recompiles > recompiles_before:
            logger.warning(
                "WHOLE_RECOMPILE_AFTER_PLATEAU step %d: %d recompile(s) in this step "
                "(%d in total), after WHOLE_MAX_RECOMPILE_STEP=%d; see the events CSV",
                step,
                _events.recompiles - recompiles_before,
                _events.recompiles,
                MAX_RECOMPILE_STEP,
            )
    if not dry_run:
        for name, value in (
            ("unique_graphs", _unique_graphs()),
            ("recompiles", _events.recompiles),
            ("limit_hits", _events.limit_hits),
        ):
            self.trainer.record_metric(f"whole/{name}", float(value), ReduceType.max)
        _write_events(self)
    return out


LatentMIMTrainModule.train_batch = _replaying_train_batch


def _bootstrap_ci(
    diffs: np.ndarray, stat: Callable[..., np.ndarray], n: int = 2000
) -> tuple[float, float]:
    """95% CI of ``stat`` over all values, resampling replays (rows of ``diffs``)."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, diffs.shape[0], size=(n, diffs.shape[0]))
    values = stat(diffs[idx].reshape(n, -1), axis=1)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def summarize(out_dir: Path, discard: int = DISCARD) -> str:
    """The WHOLE_SUMMARY table from every rank's CSVs."""
    import pandas as pd

    frames = []
    for path in sorted(out_dir.glob("rank[0-9]*.csv")):
        if path.stem.endswith("_events"):
            continue
        df = pd.read_csv(path)
        df["rank"] = int(path.stem[4:])
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    used = df[df["replay"] >= discard]
    wall = used.pivot_table(
        index=["replay", "rank"], columns="variant", values="wall_s"
    )
    disp = used.pivot_table(
        index=["replay", "rank"], columns="variant", values="dispatch_s"
    )
    lines = [
        f"replays used: {used['replay'].nunique()} (replay >= {discard}), ranks: "
        f"{used['rank'].nunique()}, wall medians (ms): "
        + ", ".join(f"{v} {1e3 * wall[v].median():.1f}" for v in VARIANTS),
        f"ms, diff = variant - {REFERENCE} in the same replay and rank, CIs "
        "bootstrap over replays",
        f"{'':10s} {'median':>8s} {'95% CI':>17s} {'mean':>8s} {'95% CI':>17s} "
        f"{'dispatch median':>16s}",
    ]
    for name in VARIANTS:
        if name == REFERENCE or name not in wall:
            continue
        # [replay, rank] matrices for the replay-level bootstrap.
        matrix = (
            (1e3 * (wall[name] - wall[REFERENCE])).unstack("rank").dropna().to_numpy()
        )
        disp_diff = 1e3 * (disp[name] - disp[REFERENCE])
        med_lo, med_hi = _bootstrap_ci(matrix, np.median)
        mean_lo, mean_hi = _bootstrap_ci(matrix, np.mean)
        lines.append(
            f"{name:10s} {np.median(matrix):8.2f} [{med_lo:7.2f},{med_hi:7.2f}] "
            f"{matrix.mean():8.2f} [{mean_lo:7.2f},{mean_hi:7.2f}] "
            f"{disp_diff.median():16.2f}"
        )
    lines.append(
        "compile counters at the last replay, per rank (unique graphs / recompiles "
        "/ limit hits):"
    )
    last = df.sort_values("step").groupby("rank").tail(1)
    lines.append(
        "  "
        + ", ".join(
            f"r{int(r.rank)} {int(r.unique_graphs)}/{int(r.recompiles)}/"
            f"{int(r.limit_hits)}"
            for r in last.itertuples()
        )
    )
    events = []
    for path in sorted(out_dir.glob("rank*_events.csv")):
        ev = pd.read_csv(path, on_bad_lines="skip")
        ev["rank"] = int(path.stem[4:].split("_")[0])
        events.append(ev)
    if events:
        ev = pd.concat(events, ignore_index=True)
        rec = ev[ev["kind"] == "recompile"]
        hits = ev[ev["kind"] == "limit_hit"]
        lines.append(
            f"recompile events (all ranks): {len(rec)}, last at step "
            f"{int(rec['step'].max()) if len(rec) else -1}; after step {WARMUP}: "
            f"{int((rec['step'] >= WARMUP).sum())}; limit hits: {len(hits)}"
        )
        for row in hits.head(5).itertuples():
            lines.append(f"  limit hit r{row.rank} step {row.step}: {row.message}")
    return "\n".join(lines)


class WholeCompileSummaryCallback(Callback):
    """Rank 0: summarize every rank's CSV a few steps before the end."""

    def post_step(self) -> None:
        """Log the summary once, 3 steps before max_steps."""
        if self.step != self.trainer.max_steps - 3:
            return
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        out_dir = Path(str(self.trainer.work_dir)) / "whole_compile"
        logger.info("WHOLE_SUMMARY\n" + summarize(out_dir))


def build_common_components(*args, **kwargs) -> CommonComponents:  # noqa: ANN002, ANN003
    """The RC components; forward the WHOLE_* settings and log recompiles."""
    common = _rc_build_common_components(*args, **kwargs)
    if common.launch is not None:
        common.launch.env_vars.append(
            BeakerEnvVar(name="TORCH_LOGS", value="recompiles")
        )
        for name in ENV_DEFAULTS:
            if name in os.environ:
                common.launch.env_vars.append(
                    BeakerEnvVar(name=name, value=os.environ[name])
                )
    return common


def build_train_module_config(common: CommonComponents):  # noqa: ANN201
    """The RC train module with per-block and whole-forward compile on."""
    config = _rc_build_train_module_config(common)
    config.compile_model = True
    config.compile_model_forward = True
    return config


def build_trainer_config(common: CommonComponents):  # noqa: ANN201
    """The RC trainer minus evals/checkpointing: WHOLE_STEPS steps, the summary on."""
    trainer_config = _rc_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(STEPS)
    trainer_config.load_strategy = LoadStrategy.never
    # Disabled rather than removed, as in profile_step.py: olmo-core re-adds a default
    # checkpointer when none is configured.
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.add_callback("whole_summary", WholeCompileSummaryCallback())
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
