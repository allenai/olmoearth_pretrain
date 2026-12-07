"""How many ms does each step-side speedup fix save? Same-run, same-batch replays.

Six fixes on ``josiah/v1_3-speedups`` (dab469e..e46f017) together cut the median GPU
``train_batch`` time from 166.9 to 142.6 ms, measured as two separate runs. Separate runs
carry a few ms of node noise, too much to split that total by fix. This run (compiled RC
recipe, one node) measures each fix, and F15 (3e3d967), against the code it replaced on
the same node, batch and RNG state:

* F7: ``CompositeEncodings`` adds padded encodings by broadcasting.
* F9: the online encoder does not embed the decode-only modalities.
* F10: the predictor skips its input norm/projection when it reads location tokens.
* F11: the attention pooler's blocks are compiled.
* F12: supervision losses as masked means (no host syncs).
* F13: the predictor's output norm/projection runs once on the combined tokens.
* F15: masks are uint8 instead of int64 (smaller batches to copy), see below.
* F8 (all-reduce without copy-back, cached parameter list) is in the optimizer step and
  is timed separately, see below.

**Replays.** From ``STEPFIX_WARMUP`` on, every ``STEPFIX_EVERY`` steps, before the real
step, the current batch is run through these variants, each as a forward + backward
(``train_batch(dry_run=True)``) from the same saved RNG state (torch CPU and CUDA,
``random``, numpy), updating nothing:

    ALL, ALL2 (all fixes on, twice: the noise floor), no_F7, no_F9, no_F10, no_F11,
    no_F12, no_F13, no_F15 (leave one out), NONE (all seven off: the dab469e model code
    on int64 masks)

Each variant is timed from a device sync before to a device sync after (``wall_s``; the
step is bound by CPU launches, so wall time is what matters) and up to the return of
``train_batch`` (``dispatch_s``; it includes the per-microbatch NaN check's host sync).
The variant order is shuffled per replay by an RNG seeded with ``STEPFIX_SEED`` and the
replay index, so it is the same on every rank (the only collectives in a replay, the F8
all-reduces and barriers, run in the same order everywhere; forward and backward have
none). The first ``STEPFIX_DISCARD`` replays are dropped from the summary (compile
warm-up, recompiles for the new variants).

**Switching fixes off.** "Off" swaps in the dab469e code from ``stepfix_old.py``
(verbatim copies) for the duration of one variant and restores the current code after
it: F7 ``CompositeEncodings._apply_encodings_per_modality``; F10/F13 ``Predictor.forward``
and (F13) ``Predictor.apply_attn``; F12 ``supervision_head._compute_per_modality_losses``
(which calls the old losses). F9 off hands ``model_forward`` a stand-in masking strategy
whose ``only_decode_modalities`` is empty. None of these run inside compiled code (only
``Block`` modules and the supervision head's forward are compiled), so swapping them does
not recompile. F11 off clears the pooler blocks' ``_compiled_call_impl`` (set by
``Block.apply_compile`` via ``nn.Module.compile``), so they run their eager
``_call_impl``; putting the same compiled callable back reuses its Dynamo cache. The CSV's
``unique_graphs`` column (Dynamo's graph count) shows whether any variant keeps compiling.
F15 off replays a copy of the batch whose ``*_mask`` tensors are int64 (pinned, like the
dataloader's), which catches any change in the model's own mask handling and the larger
host-to-device copy inside ``train_batch``.

**F15's copy.** Most of F15's saving is outside forward/backward (masking and collation
in the workers, shared and pinned memory), and the workers' share is not measured here.
Each replay also times the host-to-device copy of the batch as the dataloader delivered
it (pinned, ``MaskedOlmoEarthSample.to_device`` as in ``train_batch``) with uint8 masks
and with int64 masks, in a shuffled order, each between device syncs, and records both
batches' bytes.

**F8.** After the ALL variant of each replay its gradients are the same set (same
parameters, dtypes, cast-once views) as the real step's. Each path then runs, in a
shuffled order, on fresh clones of them: the current ``_all_reduce_grads`` +
``_clip_grad_norm`` and the dab469e ones, each timed after a device sync and a barrier.
Both are real NCCL all-reduces over the node. The clones are then dropped.

**Training is untouched.** Replays run before the real step, after the trainer's
``zero_grads``. After each variant every gradient is set to None (the trainer's
``zero_grad(set_to_none=True)`` state). Cast-once (``train/cast_once.py``) needs nothing
more: ``begin_step`` re-copies the bf16 weights from the unchanged fp32 masters and resets
``_grad32_in_use``, ``collect_grads`` clears the bf16 copies' gradients, and the real step
overwrites ``_grad32`` before using it. ``dry_run`` skips the target-encoder update and
the metric recording. The RNG state is restored before the real step, and every patched
method, module attribute and compiled callable is restored after each variant.

**Output.** Every rank appends one row per variant to
``<save_folder>/stepfix_replay/rank{R}.csv``:

    step, replay, pos, variant, wall_s, dispatch_s, unique_graphs, bytes

(F8 rows have variant ``F8_new`` / ``F8_old``, the all-reduce + clip time; F15 copy rows
``H2D_uint8`` / ``H2D_int64`` with the batch's bytes, 0 elsewhere.) Each replay also
records ``stepfix/<variant>_minus_ALL_ms`` (wall, mean over ranks),
``stepfix/F8_old_minus_new_ms`` and ``stepfix/H2D_int64_minus_uint8_ms`` to W&B. Three
steps before the end, rank 0 logs "STEPFIX_SUMMARY": per fix, the median and mean of the
paired difference (variant minus ALL in the same replay, all ranks) with bootstrap 95%
CIs over replays, the ALL2 noise floor, NONE minus ALL (all seven together), F8 and the
F15 copy.

Built on ``profile_step_rc.py`` (record_function ranges, timed all-reduce) with the torch
profiler off; ``TORCH_LOGS=recompiles`` as in ``profile_interleave_compile.py``.
"""

import contextlib
import functools
import logging
import os
import random
import sys
import time
import types
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from olmo_core.launch.beaker import BeakerEnvVar
from olmo_core.train.callbacks import Callback
from olmo_core.train.common import Duration, ReduceType

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_step  # noqa: E402  (record_function wrappers; the unwrapped all-reduce)
import profile_step_rc  # noqa: E402
import stepfix_old  # noqa: E402
from profile_step_rc import (  # noqa: E402
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_visualize_config,
)

import olmoearth_pretrain.nn.supervision_head as supervision_head_mod  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.flexi_vit import CompositeEncodings, Predictor  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)
from olmoearth_pretrain.train.train_module.train_module import (  # noqa: E402
    OlmoEarthTrainModule,
)

logger = logging.getLogger(__name__)

#: Settings, read from the environment (forwarded to the Beaker job when set at launch).
ENV_DEFAULTS = {
    "STEPFIX_STEPS": "3001",
    "STEPFIX_WARMUP": "300",
    "STEPFIX_EVERY": "4",
    "STEPFIX_DISCARD": "5",
    "STEPFIX_SEED": "0",
}
STEPS = int(os.environ.get("STEPFIX_STEPS", ENV_DEFAULTS["STEPFIX_STEPS"]))
WARMUP = int(os.environ.get("STEPFIX_WARMUP", ENV_DEFAULTS["STEPFIX_WARMUP"]))
EVERY = int(os.environ.get("STEPFIX_EVERY", ENV_DEFAULTS["STEPFIX_EVERY"]))
DISCARD = int(os.environ.get("STEPFIX_DISCARD", ENV_DEFAULTS["STEPFIX_DISCARD"]))
SEED = int(os.environ.get("STEPFIX_SEED", ENV_DEFAULTS["STEPFIX_SEED"]))
#: Dynamo graphs kept per code object. Block._call_impl is one code object for every
#: compiled block; the variants may add a few entries, which must not push the real
#: step's blocks over the default limit (8) into eager fallback.
DYNAMO_CACHE_SIZE_LIMIT = 32

FIXES = ("F7", "F9", "F10", "F11", "F12", "F13", "F15")
#: Variant name -> the fixes it switches off.
VARIANTS: dict[str, frozenset[str]] = {
    "ALL": frozenset(),
    "ALL2": frozenset(),
    **{f"no_{fix}": frozenset({fix}) for fix in FIXES},
    "NONE": frozenset(FIXES),
}
CSV_COLUMNS = (
    "step",
    "replay",
    "pos",
    "variant",
    "wall_s",
    "dispatch_s",
    "unique_graphs",
    "bytes",
)

#: Timed pairs outside the variants: (slow, fast, W&B metric name).
PAIRED_EXTRAS = (
    ("F8_old", "F8_new", "F8_old_minus_new"),
    ("H2D_int64", "H2D_uint8", "H2D_int64_minus_uint8"),
)

_orig_train_batch = LatentMIMTrainModule.train_batch
#: The current all-reduce without profile_step's timing wrapper.
_new_all_reduce_grads = profile_step._orig_all_reduce_grads
_new_clip_grad_norm = OlmoEarthTrainModule._clip_grad_norm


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


class StepFixSwitch:
    """Switch F7 and F9-F13 off (old code) and back on (current code); F15 is the batch."""

    def __init__(self, module: LatentMIMTrainModule) -> None:
        """Record the current (all-fixes-on) implementations of ``module``'s model."""
        model = module.model
        self.encodings = CompositeEncodings._apply_encodings_per_modality
        self.apply_attn = Predictor.apply_attn
        self.sup_losses = supervision_head_mod._compute_per_modality_losses
        # profile_step wraps Predictor.forward in a record_function range; wrap the old
        # forwards the same way so the variants differ only in the fix.
        self.forwards: dict[tuple[bool, bool], Callable[..., Any]] = {
            (True, True): Predictor.forward,
            (False, True): profile_step._annotate(
                stepfix_old.predictor_forward_e9df210, "prof/decoder"
            ),
            (True, False): profile_step._annotate(
                stepfix_old.predictor_forward_f10_dab469e, "prof/decoder"
            ),
            (False, False): profile_step._annotate(
                stepfix_old.predictor_forward_dab469e, "prof/decoder"
            ),
        }
        pooler = model.encoder.attention_pooler
        blocks = (
            [*pooler.read_blocks, *pooler.self_attn_blocks]
            if pooler is not None
            else []
        )
        self.pooler_impls = [(b, b._compiled_call_impl) for b in blocks]
        self.only_decode = list(
            getattr(module.masking_strategy, "only_decode_modalities", [])
        )
        self.no_decode_only = types.SimpleNamespace(only_decode_modalities=[])
        logger.info(
            "STEPFIX_SWITCH decoder=%s pooler blocks=%d (compiled: %d) "
            "only_decode_modalities=%s supervision_head=%s",
            type(model.decoder).__name__,
            len(blocks),
            sum(impl is not None for _, impl in self.pooler_impls),
            self.only_decode,
            model.supervision_head is not None,
        )
        if not self.only_decode:
            logger.warning("STEPFIX_SWITCH no only_decode_modalities: no_F9 == ALL")
        if not any(impl is not None for _, impl in self.pooler_impls):
            logger.warning("STEPFIX_SWITCH pooler blocks not compiled: no_F11 == ALL")

    @contextlib.contextmanager
    def off(
        self, module: LatentMIMTrainModule, fixes: frozenset[str]
    ) -> Generator[None, None, None]:
        """Run the body with ``fixes`` switched off; restore the current code after."""
        masking_strategy = module.masking_strategy
        try:
            if "F7" in fixes:
                CompositeEncodings._apply_encodings_per_modality = (  # type: ignore[method-assign]
                    stepfix_old.apply_encodings_per_modality_dab469e
                )
            if "F9" in fixes:
                module.masking_strategy = self.no_decode_only  # type: ignore[assignment]
            Predictor.forward = self.forwards[("F10" not in fixes, "F13" not in fixes)]  # type: ignore[method-assign]
            if "F13" in fixes:
                Predictor.apply_attn = stepfix_old.predictor_apply_attn_dab469e  # type: ignore[method-assign]
            if "F11" in fixes:
                for block, _ in self.pooler_impls:
                    block._compiled_call_impl = None
            if "F12" in fixes:
                supervision_head_mod._compute_per_modality_losses = (
                    stepfix_old._compute_per_modality_losses
                )
            yield
        finally:
            CompositeEncodings._apply_encodings_per_modality = self.encodings  # type: ignore[method-assign]
            module.masking_strategy = masking_strategy
            Predictor.forward = self.forwards[(True, True)]  # type: ignore[method-assign]
            Predictor.apply_attn = self.apply_attn  # type: ignore[method-assign]
            for block, impl in self.pooler_impls:
                block._compiled_call_impl = impl
            supervision_head_mod._compute_per_modality_losses = self.sup_losses


def _drop_grads(module: OlmoEarthTrainModule) -> None:
    """The trainer's post-step state: every gradient None."""
    module.zero_grads()
    for p in module.model.parameters():
        p.grad = None


def _time_grad_sync(
    module: OlmoEarthTrainModule, rng: random.Random
) -> dict[str, tuple[float, float]]:
    """F8: (wall, dispatch) seconds of the new and old all-reduce + clip on clones."""
    if not getattr(module, "_replicate_grad_sync", False):
        return {}
    grads = [(p, p.grad) for p in module._params if p.grad is not None]
    paths: list[tuple[str, Callable[..., Any], Callable[..., Any]]] = [
        ("F8_new", _new_all_reduce_grads, _new_clip_grad_norm),
        (
            "F8_old",
            stepfix_old.all_reduce_grads_dab469e,
            stepfix_old.clip_grad_norm_dab469e,
        ),
    ]
    rng.shuffle(paths)
    out: dict[str, tuple[float, float]] = {}
    norms: dict[str, torch.Tensor] = {}
    try:
        for name, all_reduce, clip in paths:
            for p, g in grads:
                p.grad = g.clone()
            _barrier(module)
            start = time.perf_counter()
            all_reduce(module)
            if module.max_grad_norm is not None:
                norms[name] = clip(module, module.max_grad_norm)
            dispatched = time.perf_counter()
            _sync()
            out[name] = (time.perf_counter() - start, dispatched - start)
    finally:
        for p, g in grads:
            p.grad = g
    if len(norms) == 2 and not torch.equal(norms["F8_new"], norms["F8_old"]):
        logger.warning("STEPFIX F8 paths disagree: %s", norms)
    return out


class _ReplayState:
    """Per-process replay bookkeeping, created on the first replay."""

    def __init__(self, module: LatentMIMTrainModule) -> None:
        self.switch = StepFixSwitch(module)
        self.count = 0
        rank = dist.get_rank() if dist.is_initialized() else 0
        out_dir = Path(str(module.trainer.work_dir)) / "stepfix_replay"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.csv = out_dir / f"rank{rank}.csv"
        if not self.csv.exists():
            self.csv.write_text(",".join(CSV_COLUMNS) + "\n")
        import torch._dynamo.config as dynamo_config

        if dynamo_config.cache_size_limit < DYNAMO_CACHE_SIZE_LIMIT:
            dynamo_config.cache_size_limit = DYNAMO_CACHE_SIZE_LIMIT


def _int64_masks(batch: tuple) -> tuple:
    """``batch`` with its ``*_mask`` tensors as int64 (pre-F15), pinned if they were."""
    sample = batch[1]
    updates = {}
    for name in sample._fields:
        value = getattr(sample, name)
        if name.endswith("_mask") and torch.is_tensor(value):
            wide = value.to(torch.int64)
            updates[name] = wide.pin_memory() if value.is_pinned() else wide
    return (batch[0], sample._replace(**updates), *batch[2:])


def _nbytes(sample: Any) -> int:
    return sum(
        v.nbytes
        for v in sample.as_dict(include_nones=False).values()
        if torch.is_tensor(v)
    )


def _time_h2d(
    module: LatentMIMTrainModule, batches: dict[str, tuple], rng: random.Random
) -> list[tuple[str, float, float, int]]:
    """F15: (name, wall, dispatch, bytes) of copying each batch's sample to the device."""
    names = list(batches)
    rng.shuffle(names)
    out = []
    for name in names:
        sample = batches[name][1]
        _sync()
        start = time.perf_counter()
        on_device = sample.to_device(module.device)
        dispatched = time.perf_counter()
        _sync()
        out.append(
            (name, time.perf_counter() - start, dispatched - start, _nbytes(sample))
        )
        del on_device
    return out


def replay(module: LatentMIMTrainModule, batch: Any, step: int) -> list[tuple]:
    """Run every variant on ``batch`` from the current RNG state; change nothing."""
    state: _ReplayState | None = getattr(module, "_stepfix_state", None)
    if state is None:
        state = _ReplayState(module)
        module._stepfix_state = state  # type: ignore[attr-defined]
    index = state.count
    state.count += 1
    order_rng = random.Random(SEED * 1_000_003 + index)  # same on every rank
    order = list(VARIANTS)
    order_rng.shuffle(order)
    batch_int64 = _int64_masks(batch)

    rng = _RngState()
    _drop_grads(module)
    _barrier(module)
    rows: list[tuple] = []
    wall: dict[str, float] = {}
    try:
        h2d = _time_h2d(
            module, {"H2D_uint8": batch, "H2D_int64": batch_int64}, order_rng
        )
        for pos, (name, h2d_wall, h2d_disp, nbytes) in enumerate(h2d):
            wall[name] = h2d_wall
            rows.append(
                (step, index, pos, name, h2d_wall, h2d_disp, _unique_graphs(), nbytes)
            )
        for pos, name in enumerate(order):
            rng.restore()
            fixes = VARIANTS[name]
            with state.switch.off(module, fixes):
                _sync()
                start = time.perf_counter()
                _orig_train_batch(
                    module, batch_int64 if "F15" in fixes else batch, dry_run=True
                )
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
                    0,
                )
            )
            if name == "ALL":
                for f8_pos, (f8_name, (f8_wall, f8_disp)) in enumerate(
                    _time_grad_sync(module, order_rng).items()
                ):
                    wall[f8_name] = f8_wall
                    rows.append(
                        (
                            step,
                            index,
                            f8_pos,
                            f8_name,
                            f8_wall,
                            f8_disp,
                            _unique_graphs(),
                            0,
                        )
                    )
            _drop_grads(module)
    finally:
        _drop_grads(module)
        rng.restore()
        del batch_int64

    with open(state.csv, "a") as f:
        for row in rows:
            f.write(
                ",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row)
            )
            f.write("\n")
    for name in VARIANTS:
        if name != "ALL":
            module.trainer.record_metric(
                f"stepfix/{name}_minus_ALL_ms",
                1e3 * (wall[name] - wall["ALL"]),
                ReduceType.mean,
            )
    module.trainer.record_metric("stepfix/ALL_ms", 1e3 * wall["ALL"], ReduceType.mean)
    for slow, fast, metric in PAIRED_EXTRAS:
        if slow in wall:
            module.trainer.record_metric(
                f"stepfix/{metric}_ms", 1e3 * (wall[slow] - wall[fast]), ReduceType.mean
            )
    return rows


@functools.wraps(_orig_train_batch)
def _replaying_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    step = self.trainer.global_step
    if not dry_run and step >= WARMUP and (step - WARMUP) % EVERY == 0:
        replay(self, batch, step)
    return _orig_train_batch(self, batch, dry_run)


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
    """The STEPFIX_SUMMARY table from every rank's CSV."""
    import pandas as pd

    frames = []
    for path in sorted(out_dir.glob("rank*.csv")):
        df = pd.read_csv(path)
        df["rank"] = int(path.stem[4:])
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["replay"] >= discard]
    wall = df.pivot_table(index=["replay", "rank"], columns="variant", values="wall_s")
    disp = df.pivot_table(
        index=["replay", "rank"], columns="variant", values="dispatch_s"
    )
    lines = [
        f"replays used: {df['replay'].nunique()} (replay >= {discard}), ranks: "
        f"{df['rank'].nunique()}, unique_graphs min/max: "
        f"{int(df['unique_graphs'].min())}/{int(df['unique_graphs'].max())}, "
        f"ALL wall median {1e3 * wall['ALL'].median():.1f} ms",
        "ms, diff = variant - ALL in the same replay and rank (F8: old - new; "
        "H2D: int64 - uint8 masks), CIs bootstrap over replays",
        f"{'':10s} {'median':>8s} {'95% CI':>17s} {'mean':>8s} {'95% CI':>17s} "
        f"{'dispatch median':>16s}",
    ]
    means: dict[str, float] = {}
    refs = {name: "ALL" for name in VARIANTS if name != "ALL"}
    refs.update({slow: fast for slow, fast, _ in PAIRED_EXTRAS})
    for name, ref in refs.items():
        if name not in wall:
            continue
        # [replay, rank] matrices for the replay-level bootstrap.
        matrix = (1e3 * (wall[name] - wall[ref])).unstack("rank").dropna().to_numpy()
        disp_diff = 1e3 * (disp[name] - disp[ref])
        med_lo, med_hi = _bootstrap_ci(matrix, np.median)
        mean_lo, mean_hi = _bootstrap_ci(matrix, np.mean)
        means[name] = float(matrix.mean())
        lines.append(
            f"{name:10s} {np.median(matrix):8.2f} [{med_lo:7.2f},{med_hi:7.2f}] "
            f"{matrix.mean():8.2f} [{mean_lo:7.2f},{mean_hi:7.2f}] "
            f"{disp_diff.median():16.2f}"
        )
    h2d_bytes = df[df["variant"].str.startswith("H2D_")].groupby("variant")["bytes"]
    for name, nbytes in h2d_bytes.mean().items():
        lines.append(f"{name} batch: mean {nbytes / 2**20:.1f} MiB per rank")
    leave_one_out = sum(means.get(f"no_{fix}", 0.0) for fix in FIXES)
    lines.append(
        f"sum of leave-one-out means {leave_one_out:.2f} vs NONE mean "
        f"{means.get('NONE', float('nan')):.2f} (difference = interactions)"
    )
    return "\n".join(lines)


class StepFixSummaryCallback(Callback):
    """Rank 0: summarize every rank's CSV a few steps before the end."""

    def post_step(self) -> None:
        """Log the summary once, 3 steps before max_steps."""
        if self.step != self.trainer.max_steps - 3:
            return
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        out_dir = Path(str(self.trainer.work_dir)) / "stepfix_replay"
        logger.info("STEPFIX_SUMMARY\n" + summarize(out_dir))


def build_common_components(*args, **kwargs) -> CommonComponents:  # noqa: ANN002, ANN003
    """profile_step_rc's components; forward the STEPFIX_* settings and log recompiles."""
    common = profile_step_rc.build_common_components(*args, **kwargs)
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
    """The RC train module with torch.compile on."""
    config = profile_step_rc.build_train_module_config(common)
    config.compile_model = True
    return config


def build_trainer_config(common: CommonComponents):  # noqa: ANN201
    """profile_step_rc's trainer: STEPFIX_STEPS steps, no profiler, the summary on."""
    trainer_config = profile_step_rc.build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(STEPS)
    trainer_config.callbacks["profiler"].enabled = False
    trainer_config.add_callback("stepfix_summary", StepFixSummaryCallback())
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
