"""Same-run A/B: SDPA with the cuDNN backend preferred vs today's SDPA dispatch.

Our attention masks are key-padding masks, so SDPA falls back to its
memory-efficient kernel. A micro-benchmark (bench_flex_attn.py) found SDPA's cuDNN
backend handles the same mask ~2x faster at our shapes, matching within bf16
rounding. This puts every ``Attention.sdpa`` call inside
``sdpa_kernel([CUDNN, FLASH, EFFICIENT, MATH], set_priority=True)`` on even blocks of
``BLOCK`` steps, so PyTorch tries cuDNN first and falls back to today's kernels for
any call cuDNN can't run. One run, one node:

1. **Same results?** Every ``CHECK_EVERY`` steps the current batch runs three times
   from the same RNG state, as local forward+backward passes that update nothing:
   default, default again, cuDNN-first. The first pair is the noise floor. Logged as
   ``CUDNN_CHECK`` lines and ``cudnn/*`` metrics.
2. **Faster?** Even blocks cuDNN-first, odd blocks default; compare per-step model
   time from the W&B history grouped by ``(step // BLOCK) % 2``, dropping check steps.

Works eager or compiled (``--train_module.compile_model=true``): the context manager
is read inside ``Attention.sdpa``, and the flag change is a Dynamo guard, so each arm
gets its own compiled graph. Built on ``profile_step_rc.py`` with the profiler off.
"""

import functools
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from olmo_core.train.common import ReduceType
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_step_rc  # noqa: E402  (applies profile_step's instrumentation)
from profile_step_rc import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_visualize_config,
)

import olmoearth_pretrain.nn.attention as attention_mod  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)

logger = logging.getLogger(__name__)

BLOCK = 50
CHECK_EVERY = 250
CHECK_START = 250
CUDNN_FIRST = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

_STATE = {"cudnn": False}
_orig_sdpa = attention_mod.Attention.sdpa


@functools.wraps(_orig_sdpa)
def _sdpa(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
    if _STATE["cudnn"]:
        with sdpa_kernel(CUDNN_FIRST, set_priority=True):
            return _orig_sdpa(self, *args, **kwargs)
    return _orig_sdpa(self, *args, **kwargs)


attention_mod.Attention.sdpa = _sdpa

_orig_train_batch = LatentMIMTrainModule.train_batch


def _grads(module: LatentMIMTrainModule) -> dict[str, torch.Tensor]:
    return {
        n: p.grad.detach().clone()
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


def _check(self: LatentMIMTrainModule, batch, step: int) -> None:  # noqa: ANN001
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    py_state = random.getstate()
    np_state = np.random.get_state()

    def restore() -> None:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_state)
        random.setstate(py_state)
        np.random.set_state(np_state)

    grads = []
    for cudnn in (False, False, True):
        restore()
        self.zero_grads()
        _STATE["cudnn"] = cudnn
        _orig_train_batch(self, batch, dry_run=True)
        grads.append(_grads(self))
    self.zero_grads()
    restore()
    floor = _compare(grads[0], grads[1])
    test = _compare(grads[0], grads[2])
    logger.info(
        "CUDNN_CHECK step=%d n_tensors=%d floor=%s cudnn=%s",
        step,
        len(grads[0]),
        floor,
        test,
    )
    for key, value in floor.items():
        self.trainer.record_metric(
            f"cudnn/floor_{key}", value, reduce_type=ReduceType.max
        )
    for key, value in test.items():
        self.trainer.record_metric(
            f"cudnn/test_{key}", value, reduce_type=ReduceType.max
        )
    del grads


@functools.wraps(_orig_train_batch)
def _interleaved_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    step = self.trainer.global_step
    if not dry_run and step >= CHECK_START and step % CHECK_EVERY == 0:
        _check(self, batch, step)
    _STATE["cudnn"] = (step // BLOCK) % 2 == 0
    return _orig_train_batch(self, batch, dry_run)


LatentMIMTrainModule.train_batch = _interleaved_train_batch


def build_train_module_config(common: CommonComponents):
    """The RC train module (compile set from the command line)."""
    return profile_step_rc.build_train_module_config(common)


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
