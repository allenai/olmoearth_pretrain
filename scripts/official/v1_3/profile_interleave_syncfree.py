"""Same-run A/B: the non-finite step check with and without host syncs.

``_backward`` used to read ``isfinite(loss)`` on the host before every backward, and
``optim_step`` read ``isfinite(grad_norm)`` right after the gradient all-reduce, so
the CPU waited for the GPU twice per step. Both decisions now stay on the device
(a multiply by 1 or NaN, and fused AdamW's ``found_inf``). This run times the two
on one node: steps alternate every ``BLOCK`` steps (even blocks: no host syncs, odd
blocks: the old checks, copied below), so both arms share the node, data and shape
mix. Each step records ``syncfree/on``; compare ``1 / throughput/device/BPS`` per
arm from the W&B history, dropping the first few steps of every block (work queued
by a sync-free step drains into the next one).

The plain RC recipe, not ``profile_step_rc.py``: that script synchronizes around the
all-reduce to time it, which would hide the difference.
"""

import functools
import logging
import sys
from pathlib import Path

import torch
from olmo_core.distributed.utils import get_local_rank
from olmo_core.optim import SkipStepOptimizer
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rc_ld1_pixtgt_offset_pix512 as rc  # noqa: E402

from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)
from olmoearth_pretrain.train.train_module.train_module import (  # noqa: E402
    OlmoEarthTrainModule,
)

logger = logging.getLogger(__name__)

BLOCK = 50

_sync_free_backward = OlmoEarthTrainModule._backward
_sync_free_optim_step = OlmoEarthTrainModule.optim_step
_orig_train_batch = LatentMIMTrainModule.train_batch


def _backward_with_sync(
    self: OlmoEarthTrainModule, loss: torch.Tensor, microbatch_idx: int
) -> None:
    """``_backward`` before the change: reads ``isfinite(loss)`` on the host."""
    if not torch.isfinite(loss).all():
        logger.warning(
            f"Non-finite loss at microbatch {microbatch_idx} on rank "
            f"{get_local_rank()}, this step will be skipped."
        )
        loss = loss * float("nan")
    loss.backward()


def _optim_step_with_sync(self: OlmoEarthTrainModule) -> None:
    """``optim_step`` before the change: reads ``isfinite(grad_norm)`` on the host."""
    self.optimizer.__dict__.pop("found_inf", None)  # left by a sync-free step
    if self._replicate_grad_sync:
        self._all_reduce_grads()
    grad_norm = self._total_grad_norm()
    skip_step = not torch.isfinite(grad_norm)
    self.trainer.record_metric(
        "non-finite step skipped",
        float(skip_step),
        reduce_type=None,
        namespace="optim",
    )
    if skip_step:
        logger.warning("Non-finite gradient norm, skipping the optimizer step.")
        return
    if self.max_grad_norm is not None:
        nn.utils.clip_grads_with_norm_(self._params, self.max_grad_norm, grad_norm)
        self.trainer.record_metric(
            "total grad norm", grad_norm, reduce_type=None, namespace="optim"
        )
        if isinstance(self.optimizer, SkipStepOptimizer):
            self.optimizer.latest_grad_norm = grad_norm
    if self.scheduler is not None:
        for group_idx, group in enumerate(self.optimizer.param_groups):
            new_lr = self.scheduler.set_lr(group, self.trainer)
            self.trainer.record_metric(
                f"LR (group {group_idx})", new_lr, namespace="optim"
            )
    self.optimizer.step()
    if isinstance(self.optimizer, SkipStepOptimizer):
        self.trainer.record_metric(
            "step skipped", self.optimizer.step_skipped, namespace="optim"
        )


def _backward(
    self: OlmoEarthTrainModule, loss: torch.Tensor, microbatch_idx: int
) -> None:
    impl = _sync_free_backward if self._sync_free else _backward_with_sync
    impl(self, loss, microbatch_idx)


def _optim_step(self: OlmoEarthTrainModule) -> None:
    impl = _sync_free_optim_step if self._sync_free else _optim_step_with_sync
    impl(self)


@functools.wraps(_orig_train_batch)
def _interleaved_train_batch(self, batch, dry_run: bool = False):  # noqa: ANN001, ANN202
    self._sync_free = dry_run or (self.trainer.global_step // BLOCK) % 2 == 0
    if not dry_run:
        self.trainer.record_metric("syncfree/on", float(self._sync_free))
    return _orig_train_batch(self, batch, dry_run)


OlmoEarthTrainModule._backward = _backward
OlmoEarthTrainModule.optim_step = _optim_step
LatentMIMTrainModule.train_batch = _interleaved_train_batch


if __name__ == "__main__":
    rc.run()
