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
* :class:`TimeBudgetWSD` is warmup-stable-decay on the same progress: linear warmup over
  ``warmup`` steps, the initial LR until the last ``decay_fraction`` of the budget, then
  a ``1-sqrt`` or linear decay to ``alpha_f * lr`` at the deadline.

**Student tail** (opt-in, ``TimeBudgetCallback.student_tail_s``): the last
``student_tail_s`` seconds before the deadline train only the detached student. The
published progress then reaches 1 at the tail's start (the main schedule ends there),
and from the first step after it the train module trains only its optimizer's
``student`` param groups, at their constant peak LR
(:meth:`~olmoearth_pretrain.train.train_module.train_module.OlmoEarthTrainModule.start_student_tail`;
the optimizer must be a ``MuonAdamWConfig`` with ``student_lr_mult``). Every step logs
``time_budget/student_tail`` (1 for the steps that trained only the student).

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


def seconds_since_job_start(job_start_env: str = "FR_JOB_START") -> float | None:
    """Seconds since the job start in ``job_start_env`` (epoch seconds); None if unset."""
    value = os.environ.get(job_start_env)
    if not value:
        return None
    try:
        return time.time() - float(value)
    except ValueError:
        return None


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


WSD_DECAY_SHAPES = ("1-sqrt", "linear")


@Scheduler.register("time_budget_wsd")
@dataclass
class TimeBudgetWSD(Scheduler):
    """Warmup-stable-decay over the wall-clock budget.

    Linear warmup over ``warmup`` steps; then the initial LR until the time progress
    reaches ``1 - decay_fraction``; then a decay to ``alpha_f * lr`` at progress 1,
    shaped ``1 - sqrt(f)`` (``"1-sqrt"``, Hagele et al. 2024: better than linear for a
    cooldown) or ``1 - f`` (``"linear"``), where ``f`` is the fraction of the decay
    window elapsed. The decay is placed by time, not steps, so it ends at the deadline
    whatever the step rate. ``decay_fraction=0`` keeps the LR constant after warmup.
    If the decay window starts before warmup ends (tiny budgets), warmup ramps toward
    the decayed value, so the LR still reaches ``alpha_f * lr`` at the deadline.
    """

    warmup: int = 1000
    decay_fraction: float = 0.2
    decay_shape: str = "1-sqrt"
    alpha_f: float = 0.0
    warmup_min_lr: float = 0.0

    def __post_init__(self, *args: object) -> None:
        """Validate the decay settings."""
        del args  # Registrable's InitVar, as olmo-core's schedulers take it
        if not 0.0 <= self.decay_fraction <= 1.0:
            raise ValueError(
                f"decay_fraction must be in [0, 1], got {self.decay_fraction}"
            )
        if self.decay_shape not in WSD_DECAY_SHAPES:
            raise ValueError(
                f"decay_shape must be one of {WSD_DECAY_SHAPES}, got {self.decay_shape!r}"
            )

    def lr_at_progress(
        self, initial_lr: float | torch.Tensor, progress: float
    ) -> float | torch.Tensor:
        """The post-warmup LR at time progress ``progress``."""
        if self.decay_fraction <= 0.0:
            return initial_lr
        # Fraction of the decay window still ahead (1 at its start, 0 at the deadline),
        # computed from the deadline so the LR is exactly alpha_f * lr at progress 1.
        ahead = min(max((1.0 - progress) / self.decay_fraction, 0.0), 1.0)
        if ahead >= 1.0:
            return initial_lr
        if self.decay_shape == "1-sqrt":
            remaining = 1.0 - math.sqrt(1.0 - ahead)
        else:
            remaining = ahead
        eta_min = initial_lr * self.alpha_f
        return eta_min + (initial_lr - eta_min) * remaining

    def get_lr(
        self, initial_lr: float | torch.Tensor, current: int, t_max: int
    ) -> float | torch.Tensor:
        """LR at ``current`` steps; ``t_max`` is ignored (time places the decay)."""
        del t_max
        target = self.lr_at_progress(initial_lr, time_budget_progress())
        if current < self.warmup:
            return self.warmup_min_lr + (target - self.warmup_min_lr) * (
                current / max(1, self.warmup)
            )
        return target


@dataclass
class TimeBudgetCallback(Callback):
    """End training at ``job_start + budget_s - reserve_s`` and publish the progress.

    ``student_tail_s > 0``: the last ``student_tail_s`` seconds before the deadline train
    only the student (see the module docstring); the progress reaches 1 at their start.
    """

    budget_s: float = 4 * 3600.0
    reserve_s: float = 300.0
    job_start_env: str = "FR_JOB_START"
    student_tail_s: float = 0.0

    def pre_train(self) -> None:
        """Fix the deadline (and the student tail's start)."""
        _reset_state()
        env = os.environ.get(self.job_start_env)
        self._job_start = float(env) if env else time.time()
        self._deadline = self._job_start + self.budget_s - self.reserve_s
        # The main schedule's end: the deadline, or the start of the student tail.
        self._main_end = self._deadline - max(self.student_tail_s, 0.0)
        self._t0: float | None = None
        self._stopped = False
        log.info(
            "time budget: %.0f s from job start (%.0f s already used), deadline in %.0f s",
            self.budget_s,
            time.time() - self._job_start,
            self._deadline - time.time(),
        )
        if self.student_tail_s > 0:
            # Fail now, not hours in, if the train module cannot train the student alone.
            self.trainer.train_module.student_tail_params()
            log.info(
                "time budget: student tail over the last %.0f s (starts in %.0f s)",
                self.student_tail_s,
                self._main_end - time.time(),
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
        span = max(self._main_end - self._t0, 1e-6)
        progress = (now - self._t0) / span
        _STATE["progress"] = progress
        self.trainer.record_metric("time_budget/progress", progress)
        self.trainer.record_metric(
            "time_budget/elapsed_h", (now - self._job_start) / 3600.0
        )
        if self.student_tail_s > 0:
            train_module = self.trainer.train_module
            # Whether this step trained only the student; then start the tail.
            self.trainer.record_metric(
                "time_budget/student_tail", float(train_module.student_tail)
            )
            if now >= self._main_end and not train_module.student_tail:
                log.info(
                    "time budget: student tail from step %d (%.0f s before the deadline)",
                    self.trainer.global_step + 1,
                    self._deadline - now,
                )
                train_module.start_student_tail()
        if now >= self._deadline and not self._stopped:
            self._stopped = True
            step = self.trainer.global_step
            log.info(
                "time budget: deadline reached at step %d (%.2f h after job start)",
                step,
                (now - self._job_start) / 3600.0,
            )
            self.trainer.hard_stop = Duration.steps(step)
