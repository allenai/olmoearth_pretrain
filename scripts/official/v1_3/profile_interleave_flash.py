"""Same-run A/B: packed flash attention (varlen) vs masked SDPA, eager.

The model is built with ``use_flash_attn=True`` on the encoder and decoder (the
attention pooler always uses SDPA). Every module whose ``use_flash_attn`` was set at
construction is toggled per block, so one run on one node gives both arms:

1. **Same results?** Every ``CHECK_EVERY`` steps the current batch is run three
   times from the same RNG state, as local forward+backward passes that update
   nothing: SDPA, SDPA again, and flash. The first pair is the GPU's own run-to-run
   noise floor; flash should be about as close to the first. Logged as
   ``FLASH_CHECK`` lines and ``flash/*`` metrics.
2. **Faster?** Steps alternate every ``BLOCK`` steps (even blocks: flash, odd
   blocks: SDPA). Compare per-step wall time from the W&B history, grouping steps by
   ``(step // BLOCK) % 2`` and dropping the check steps.

The flash path packs the kept tokens (no padding) through every encoder/decoder
block, so it also skips padded tokens in the MLPs and projections, not just in
attention. Built on ``profile_step_rc.py`` with the torch profiler off.
"""

import functools
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from olmo_core.train.common import ReduceType

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_step_rc  # noqa: E402  (applies profile_step's instrumentation)
from profile_step_rc import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_visualize_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)

logger = logging.getLogger(__name__)

BLOCK = 50
CHECK_EVERY = 250
CHECK_START = 250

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


def _flash_modules(self: LatentMIMTrainModule) -> list[torch.nn.Module]:
    """Modules built with use_flash_attn=True (cached on first call)."""
    if not hasattr(self, "_flash_mods"):
        self._flash_mods = [
            m
            for m in self.model.modules()
            if getattr(m, "use_flash_attn", False) is True
        ]
        logger.info("FLASH_TOGGLE modules=%d", len(self._flash_mods))
    return self._flash_mods


def _set_flash(self: LatentMIMTrainModule, on: bool) -> None:
    for m in _flash_modules(self):
        m.use_flash_attn = on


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
    for flash in (False, False, True):
        restore()
        self.zero_grads()
        _set_flash(self, flash)
        _orig_train_batch(self, batch, dry_run=True)
        grads.append(_grads(self))
    self.zero_grads()
    restore()
    floor = _compare(grads[0], grads[1])
    test = _compare(grads[0], grads[2])
    logger.info(
        "FLASH_CHECK step=%d n_tensors=%d floor=%s flash=%s",
        step,
        len(grads[0]),
        floor,
        test,
    )
    for key, value in floor.items():
        self.trainer.record_metric(
            f"flash/floor_{key}", value, reduce_type=ReduceType.max
        )
    for key, value in test.items():
        self.trainer.record_metric(
            f"flash/test_{key}", value, reduce_type=ReduceType.max
        )
    del grads


@functools.wraps(_orig_train_batch)
def _interleaved_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    step = self.trainer.global_step
    if not dry_run and step >= CHECK_START and step % CHECK_EVERY == 0:
        _check(self, batch, step)
    _set_flash(self, (step // BLOCK) % 2 == 0)
    return _orig_train_batch(self, batch, dry_run)


LatentMIMTrainModule.train_batch = _interleaved_train_batch


def build_model_config(common: CommonComponents):
    """The RC model with flash attention on the encoder and decoder."""
    config = profile_step_rc.build_model_config(common)
    config.encoder_config.use_flash_attn = True
    config.decoder_config.use_flash_attn = True
    return config


def build_train_module_config(common: CommonComponents):
    """The RC train module (eager)."""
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
