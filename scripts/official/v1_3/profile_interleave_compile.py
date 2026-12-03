"""Same-run check of ``compile_model=True`` on the RC recipe: correctness, recompiles, speed.

Context: torch.compile was turned off after the July 2026 A/B
(``2026_07_09_compile_fused_ab``), where every compiled arm trained ~7% worse. Those
runs predate the fix in PR #600 (Jul 23): under Dynamo, ``Attention.forward``'s
``str in {StrEnum members}`` check evaluated False, so compiled blocks silently
skipped RoPE. On current code a CPU check gives compiled == eager to 5e-6 in fp32.

This run (one node) answers, on the real model:

1. **Correct?** Every ``CHECK_EVERY`` steps the current batch runs three times from
   the same RNG state as local forward+backward passes that update nothing: eager,
   eager again (GPU noise floor), compiled. Compiled vs eager should differ at bf16
   rounding level (relative L2 ~1e-2), not O(1) as with a skipped op. Logged as
   ``COMPILE_CHECK`` lines and ``compilecheck/*`` metrics.
2. **Recompiles?** ``TORCH_LOGS=recompiles`` is set; count the recompile lines in
   rank 0's log (variable shapes may specialize the ``dynamic=False`` patch embeds).
3. **Faster?** After ``WARMUP`` steps, compiled and eager alternate every ``BLOCK``
   steps (even blocks compiled). Compare per-step wall time from the W&B history by
   ``(step // BLOCK) % 2``, dropping check steps and steps before ``WARMUP``.

Built on ``profile_step_rc.py`` (RC recipe, timed all-reduce) with the torch
profiler off; cast-once stays on as in the recipe.
"""

import functools
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from olmo_core.launch.beaker import BeakerEnvVar
from olmo_core.train.common import ReduceType

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_step_rc  # noqa: E402  (applies profile_step's instrumentation)
from profile_step_rc import (  # noqa: E402
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_visualize_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)

logger = logging.getLogger(__name__)

BLOCK = 50
#: False: compiled for every step (the checks still compare against eager).
ALTERNATE = True
#: False: skip the gradient checks (they add compiled variants, see profile_compile_all).
CHECKS = True
#: Step at which to run one eval-mode forward+backward (as an in-loop eval would
#: switch the blocks to eval mode), or None.
EVAL_PROBE_STEP: int | None = None
WARMUP = 300
CHECK_EVERY = 250
CHECK_START = 250

_orig_train_batch = LatentMIMTrainModule.train_batch


def _grads(module: LatentMIMTrainModule) -> dict[str, torch.Tensor]:
    # Strip torch.compile's wrapper prefix: the supervision head is swapped between
    # its compiled wrapper and the plain module, which renames its parameters.
    return {
        n.replace("_orig_mod.", ""): p.grad.detach().clone()
        for n, p in module.model.named_parameters()
        if p.grad is not None
    }


def _compare(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]
) -> dict[str, float]:
    assert a.keys() == b.keys(), sorted(set(a) ^ set(b))
    unequal = 0
    max_abs = 0.0
    diff_sq = 0.0
    ref_sq = 0.0
    for name, ga in a.items():
        gb = b[name]
        if not torch.equal(ga, gb):
            unequal += 1
        d = (ga - gb).float()
        max_abs = max(max_abs, d.abs().max().item())
        diff_sq += d.square().sum().item()
        ref_sq += ga.float().square().sum().item()
    return {
        "unequal_tensors": float(unequal),
        "max_abs_diff": max_abs,
        "rel_l2_diff": (diff_sq / max(ref_sq, 1e-30)) ** 0.5,
    }


class _CompileToggle:
    """Switch every compiled module of ``model`` between compiled and eager."""

    def __init__(self, module: LatentMIMTrainModule) -> None:
        model = module.model
        self.module_impls = [
            (m, m._compiled_call_impl)
            for m in model.modules()
            if getattr(m, "_compiled_call_impl", None) is not None
        ]
        head = getattr(model, "supervision_head", None)
        self.head = head if hasattr(head, "_orig_mod") else None
        logger.info(
            "COMPILE_TOGGLE %d compiled modules, supervision head compiled: %s",
            len(self.module_impls),
            self.head is not None,
        )

    def set(self, model: torch.nn.Module, compiled: bool) -> None:
        for m, impl in self.module_impls:
            m._compiled_call_impl = impl if compiled else None
        if self.head is not None:
            model.supervision_head = self.head if compiled else self.head._orig_mod


def _check(
    self: LatentMIMTrainModule, toggle: _CompileToggle, batch, step: int
) -> None:  # noqa: ANN001
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    py_state = random.getstate()
    np_state = np.random.get_state()

    def restore() -> None:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
        random.setstate(py_state)
        np.random.set_state(np_state)

    # Drop-path draws its masks differently in compiled code (Inductor RNG), which
    # would swamp rounding differences; switch it off for the three check passes.
    drop_paths = [
        (m, m.drop_prob) for m in self.model.modules() if type(m).__name__ == "DropPath"
    ]
    for m, _ in drop_paths:
        m.drop_prob = 0.0
    grads = []
    for compiled in (False, False, True):
        restore()
        self.zero_grads()
        toggle.set(self.model, compiled)
        _orig_train_batch(self, batch, dry_run=True)
        grads.append(_grads(self))
    for m, prob in drop_paths:
        m.drop_prob = prob
    self.zero_grads()
    restore()
    floor = _compare(grads[0], grads[1])
    test = _compare(grads[0], grads[2])
    logger.info(
        "COMPILE_CHECK drop_paths_off=%d step=%d n_tensors=%d floor=%s compiled=%s",
        len(drop_paths),
        step,
        len(grads[0]),
        floor,
        test,
    )
    for key, value in floor.items():
        self.trainer.record_metric(
            f"compilecheck/floor_{key}", value, reduce_type=ReduceType.max
        )
    for key, value in test.items():
        self.trainer.record_metric(
            f"compilecheck/test_{key}", value, reduce_type=ReduceType.max
        )
    del grads


def _eval_probe(self: LatentMIMTrainModule, batch, step: int) -> None:  # noqa: ANN001
    """One forward+backward with the model in eval mode, updating nothing."""
    model = self.model
    model.eval()
    model.train = (
        lambda mode=True: model
    )  # keep train_batch from re-enabling train mode
    try:
        _orig_train_batch(self, batch, dry_run=True)
    finally:
        del model.train
        self.zero_grads()
        model.train()
    logger.info("EVAL_PROBE step=%d done", step)


@functools.wraps(_orig_train_batch)
def _interleaved_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    if not hasattr(self, "_compile_toggle"):
        self._compile_toggle = _CompileToggle(self)
    toggle = self._compile_toggle
    step = self.trainer.global_step
    if not dry_run and step == EVAL_PROBE_STEP:
        _eval_probe(self, batch, step)
    if CHECKS and not dry_run and step >= CHECK_START and step % CHECK_EVERY == 0:
        _check(self, toggle, batch, step)
    compiled = not ALTERNATE or step < WARMUP or (step // BLOCK) % 2 == 0
    toggle.set(self.model, compiled)
    return _orig_train_batch(self, batch, dry_run)


LatentMIMTrainModule.train_batch = _interleaved_train_batch


def build_common_components(*args, **kwargs) -> CommonComponents:
    """profile_step_rc's components with recompile logging on the Beaker job."""
    common = profile_step_rc.build_common_components(*args, **kwargs)
    if common.launch is not None:
        common.launch.env_vars.append(
            BeakerEnvVar(name="TORCH_LOGS", value="recompiles")
        )
    return common


def build_train_module_config(common: CommonComponents):
    """The RC train module with torch.compile on."""
    config = profile_step_rc.build_train_module_config(common)
    config.compile_model = True
    return config


def build_trainer_config(common: CommonComponents):
    """profile_step_rc's trainer with the torch profiler off."""
    trainer_config = profile_step_rc.build_trainer_config(common)
    trainer_config.callbacks["profiler"].enabled = False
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
