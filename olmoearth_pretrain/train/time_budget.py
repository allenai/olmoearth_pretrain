"""Wall-clock training budgets: stop at a deadline and schedule the LR on elapsed time.

A run given a fixed wall-clock budget (for example "4 h on one GPU, compile included")
cannot know its step count in advance, so a step-based cosine schedule would either stop
before it anneals or run past the budget. Here:

* :class:`TimeBudgetCallback` fixes a deadline, ``job_start + budget_s - reserve_s``
  (``job_start`` comes from the environment variable named by ``job_start_env``, so the
  budget can include the time spent before Python starts; it falls back to the
  callback's ``pre_train`` time), publishes the training progress
  ``(now - t0) / (deadline - t0)`` (``t0`` = the end of the first optimizer step, i.e.
  after the first compile), and ends training at the deadline by setting the
  trainer's ``hard_stop`` to the current step. The checkpointer's ``post_train`` then saves the
  final checkpoint, which ``reserve_s`` leaves time for.
* :class:`TimeBudgetCosWithWarmup` is ``CosWithWarmup`` with the cosine driven by that
  progress instead of ``step / t_max``: linear warmup over ``warmup`` steps, then a
  cosine from the initial LR to ``alpha_f * lr`` over the remaining time.

The progress lives in a module-level dict: both objects run in the same process (one
trainer per rank), and every rank computes its own value from its own clock.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass

import torch
from olmo_core.optim.scheduler import Scheduler
from olmo_core.train.callbacks import Callback
from olmo_core.train.common import Duration

log = logging.getLogger(__name__)

# progress in [0, 1+] since the first step; warmup_end_progress set when warmup ends.
_STATE: dict[str, float | None] = {"progress": 0.0, "warmup_end_progress": None}


def time_budget_progress() -> float:
    """Training progress in [0, 1+] as published by :class:`TimeBudgetCallback`."""
    return float(_STATE["progress"] or 0.0)


def _reset_state() -> None:
    _STATE["progress"] = 0.0
    _STATE["warmup_end_progress"] = None


@Scheduler.register("time_budget_cos_with_warmup")
@dataclass
class TimeBudgetCosWithWarmup(Scheduler):
    """Linear warmup over ``warmup`` steps, then a cosine over the remaining wall time."""

    warmup: int = 1000
    alpha_f: float = 0.1
    warmup_min_lr: float = 0.0

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        """LR at ``current`` steps; ``t_max`` is ignored (time drives the cosine)."""
        del t_max
        if current < self.warmup:
            return self.warmup_min_lr + (initial_lr - self.warmup_min_lr) * (
                current / max(1, self.warmup)
            )
        progress = time_budget_progress()
        if _STATE["warmup_end_progress"] is None:
            _STATE["warmup_end_progress"] = progress
        p0 = float(_STATE["warmup_end_progress"] or 0.0)
        frac = 0.0 if p0 >= 1.0 else (progress - p0) / (1.0 - p0)
        frac = min(max(frac, 0.0), 1.0)
        eta_min = initial_lr * self.alpha_f
        return eta_min + (initial_lr - eta_min) * 0.5 * (1.0 + math.cos(math.pi * frac))


@dataclass
class TimeBudgetCallback(Callback):
    """End training at ``job_start + budget_s - reserve_s`` and publish the progress."""

    budget_s: float = 4 * 3600.0
    reserve_s: float = 300.0
    job_start_env: str = "FR_JOB_START"

    def pre_train(self) -> None:
        """Fix the deadline."""
        _reset_state()
        env = os.environ.get(self.job_start_env)
        self._job_start = float(env) if env else time.time()
        self._deadline = self._job_start + self.budget_s - self.reserve_s
        self._t0: float | None = None
        self._stopped = False
        log.info(
            "time budget: %.0f s from job start (%.0f s already used), deadline in %.0f s",
            self.budget_s,
            time.time() - self._job_start,
            self._deadline - time.time(),
        )

    def post_step(self) -> None:
        """Update the progress; stop at the deadline."""
        now = time.time()
        if self._t0 is None:
            self._t0 = now
            log.info(
                "time budget: first step done %.0f s after job start",
                now - self._job_start,
            )
        span = max(self._deadline - self._t0, 1e-6)
        progress = (now - self._t0) / span
        _STATE["progress"] = progress
        self.trainer.record_metric("time_budget/progress", progress)
        self.trainer.record_metric(
            "time_budget/elapsed_h", (now - self._job_start) / 3600.0
        )
        if now >= self._deadline and not self._stopped:
            self._stopped = True
            step = self.trainer.global_step
            log.info(
                "time budget: deadline reached at step %d (%.2f h after job start)",
                step,
                (now - self._job_start) / 3600.0,
            )
            self.trainer.hard_stop = Duration.steps(step)
