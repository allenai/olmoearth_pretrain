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

**Watchdog** (opt-in, ``TimeBudgetCallback.watchdog_grace_s``): the deadline is checked
after each step, so a step (or a batch read) that hangs across it would run the job past
its budget. A daemon thread (:class:`BudgetWatchdog`) wakes ``watchdog_grace_s`` after
the deadline if the training loop has not stopped by then, waits up to
``watchdog_lock_timeout_s`` for a step boundary (the callback holds a lock from each
step's ``pre_step`` to its ``post_step``), saves the checkpoint of the last finished step
there (the checkpointer callback's synchronous save) and ends the process with exit code
0, so a job script goes on to its evals. If no step boundary comes (stuck inside a step)
it exits with :data:`WATCHDOG_EXIT_IN_STEP` without a checkpoint; a save that fails or
takes over ``watchdog_save_timeout_s`` exits with :data:`WATCHDOG_EXIT_SAVE`. A normal
stop (or an error) disarms it. It never acts before the deadline, so it changes no step.

**Progress watchdog** (opt-in, ``TimeBudgetCallback.stall_exit_s`` /
``min_steps_per_s``; :class:`ProgressWatchdog`): a bad node can hang inside a step for
hours, which the budget watchdog only ends at the deadline, or crawl at a fraction of
the normal step rate for the whole budget. A second daemon thread, armed at the end of
the first step (so never during the start-up compile and warm-ups), ends the process
without a checkpoint, so the job can be rerun elsewhere: with
:data:`WATCHDOG_EXIT_STALL` when no step starts or ends for ``stall_exit_s`` (the ERROR
log names the last finished step and whether it hangs inside a step or between steps),
and with :data:`WATCHDOG_EXIT_SLOW` when, once ``min_steps_per_s_after_s`` have passed
since the first step, the steps per second over the last ``min_steps_per_s_window_s``
(checked once a minute) are below ``min_steps_per_s``; with
``min_steps_per_s_until_s`` set, this slow-node check stops that long after the first
step, so a late slow window does not throw away a nearly finished run. The rate window
never reaches back past the first step or a checkpoint save (``post_checkpoint_saved``).
It does not
act once the loop has stopped or stops at that step (the deadline, ``hard_stop``,
``max_duration``, a cancel), so never during the end-of-training save and evals.
Mid-run in-loop evals, and mid-run saves longer than ``stall_exit_s`` (neither happens
in the fast recipes), are not left out: with them, set thresholds that allow for them.

**Hard exit** (opt-in, ``TimeBudgetCallback.stall_hard_exit_s``;
:class:`HardExitBackstop`): both watchdogs above are Python threads that log before
they exit, so they cannot end a process in which no Python thread runs any more: a
thread blocked in a C call that holds the GIL (on a wedged GPU driver: Triton's
launcher calls ``cuPointerGetAttribute`` before it releases the GIL, and a CUDA tensor
freed from Python enters the caching allocator holding it), or one blocked while it
holds the logging lock. Such a run hangs until the job's timeout. The backstop is
:func:`faulthandler.dump_traceback_later`, whose timer is a C thread that needs neither:
``stall_hard_exit_s`` after the last step boundary it writes every thread's Python stack
to stderr (``Timeout (h:mm:ss)!``, then the stacks) and ends the process with
``_exit(1)``. It is armed at the end of the first step, as the progress watchdog is, and
stays armed when the loop stops (at the deadline, or for the budget watchdog's save):
the stop re-arms it once, so the final save gets ``stall_hard_exit_s`` as well. It is
cancelled in ``post_train`` (the checkpointer's final save, which runs first, is done)
and on an error. Set it above ``stall_exit_s`` (the progress watchdog's exit
:data:`WATCHDOG_EXIT_STALL` then goes first whenever it can run) and above the longest
save.

**Job start**: ``job_start_env`` holds epoch seconds, or ``container`` for the start of
the container's PID 1 (:func:`container_start_time`, as ``ps -o lstart= -p 1``), so the
budget counts the container's setup before the job script.

**Student tail** (opt-in, ``TimeBudgetCallback.student_tail_s``): the last
``student_tail_s`` seconds before the deadline train only the detached student. The
published progress then reaches 1 at the tail's start (the main schedule ends there),
and from the first step after it the train module trains only its optimizer's
``student`` param groups, at their constant peak LR
(:meth:`~olmoearth_pretrain.train.train_module.train_module.OlmoEarthTrainModule.start_student_tail`;
the optimizer must be a ``MuonAdamWConfig`` with ``student_lr_mult``). Every step logs
``time_budget/student_tail`` (1 for the steps that trained only the student).

**Chained segments** (opt-in, ``TimeBudgetCallback.chain_total_s``): one long run split
into consecutive jobs ("segments", e.g. to stay under a cluster's preemption-free job
length), each resuming the previous one's checkpoint. ``chain_total_s`` is the whole
run's training time, summed over its segments, where a segment's training time runs
from the end of its first step (after its start-up and compile) to its stop;
``chain_segment_s`` (None: no limit) is this segment's share of it, and ``budget_s``
stays the job's wall-clock budget from job start, as for a single run. The training
time done, the segment count and the warmup's end are the callback's state
(:meth:`TimeBudgetCallback.state_dict`), so they travel in every checkpoint with the
model, the optimizer, the step and the data loader's position. A segment:

* resumes the schedule at ``done / (chain_total_s - student_tail_s)`` (the progress
  above, over the whole run instead of one job): the LR schedule (and the student tail,
  the last ``student_tail_s`` of the total) spans the whole run, so a chain follows the
  curve of one job that trains ``chain_total_s`` at matching training seconds;
* stops at the earliest of its deadline (``job_start + budget_s - reserve_s``), the end
  of its share (``chain_segment_s`` of training) and the run's end (``chain_total_s``
  done); a run end at most ``chain_finish_tolerance_s`` past the segment's stop is
  trained to, so no segment is left with seconds of training;
* saves a full checkpoint there (the checkpointer's ``post_train``, as a single run
  does). After each save of a chained run the callback writes
  ``<save_folder>/chain.json`` (that checkpoint's chain state: ``done_s``, ``total_s``,
  ``finished``, ``segment``, each segment's steps and start-up) and appends it to
  ``chain_log.jsonl``; the save whose state is ``finished`` (the run's end) also writes
  ``<save_folder>/chain_finished``, the marker a job script checks before its evals;
* with ``chain_save_every_s``, also saves a safety checkpoint every that many seconds of
  its training (ephemeral: the segment's previous safety checkpoint is removed), but
  none within ``chain_finish_tolerance_s`` of its stop, where the final save follows (so
  only the run's last save is ``finished``). A rerun of a segment that died resumes
  from the latest one: the training seconds after it were not saved, so they are
  trained (and counted) again.

``chain_resume`` makes a segment refuse to start without a chain checkpoint (the trainer
loads the save folder's latest checkpoint before ``pre_train``). Each step of a chained
run logs ``time_budget/chain_train_s`` (the run's training seconds so far) and
``time_budget/chain_segment``. With ``chain_total_s`` None (the default) none of this
runs and the callback saves no state.

The progress lives in a module-level dict: both objects run in the same process (one
trainer per rank), and every rank computes its own value from its own clock.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import faulthandler
import json
import logging
import math
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from olmo_core.distributed.utils import get_rank
from olmo_core.io import is_url
from olmo_core.optim.scheduler import Scheduler
from olmo_core.train.callbacks import Callback
from olmo_core.train.common import Duration

log = logging.getLogger(__name__)

# progress in [0, 1+] since the first step; warmup_end_progress set when warmup ends.
_STATE: dict[str, float | None] = {"progress": 0.0, "warmup_end_progress": None}


def time_budget_progress() -> float:
    """Training progress in [0, 1+] as published by :class:`TimeBudgetCallback`."""
    return float(_STATE["progress"] or 0.0)


# The job start variable's value for the container's start (container_start_time).
JOB_START_CONTAINER = "container"


def container_start_time() -> float | None:
    """Epoch seconds at which this container's PID 1 started (None if unknown).

    The boot time (``/proc/stat`` ``btime``) plus PID 1's start in clock ticks after
    boot (``/proc/1/stat`` field 22), as ``ps -o lstart= -p 1``: in a container, PID 1
    is its first process.
    """
    try:
        with open("/proc/stat") as f:
            btime = next(
                float(line.split()[1]) for line in f if line.startswith("btime ")
            )
        with open("/proc/1/stat") as f:
            stat = f.read()
        # Field 2 (comm) may hold spaces: the fields after it follow the last ")".
        fields = stat[stat.rindex(")") + 2 :].split()
        ticks = float(fields[19])  # field 22: starttime
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def job_start_time(job_start_env: str = "FR_JOB_START") -> float | None:
    """The job start from ``job_start_env``: epoch seconds, or ``container``; else None.

    ``container``: :func:`container_start_time` (None where it is unknown).
    """
    value = os.environ.get(job_start_env, "").strip()
    if not value:
        return None
    if value.lower() == JOB_START_CONTAINER:
        return container_start_time()
    try:
        return float(value)
    except ValueError:
        return None


def seconds_since_job_start(job_start_env: str = "FR_JOB_START") -> float | None:
    """Seconds since the job start in ``job_start_env`` (:func:`job_start_time`)."""
    start = job_start_time(job_start_env)
    return None if start is None else time.time() - start


def _reset_state() -> None:
    _STATE["progress"] = 0.0
    _STATE["warmup_end_progress"] = None


# The files a chained run writes into its save folder (see the module docstring).
CHAIN_STATE_FILE = "chain.json"
CHAIN_LOG_FILE = "chain_log.jsonl"
CHAIN_FINISHED_FILE = "chain_finished"


def read_chain_state(save_folder: str) -> dict[str, Any] | None:
    """A chained run's ``chain.json`` (its latest checkpoint's chain state), or None."""
    path = os.path.join(save_folder, CHAIN_STATE_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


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


# BudgetWatchdog exit codes: stuck inside a step (no checkpoint); the save failed or
# took too long.
WATCHDOG_EXIT_IN_STEP = 75
WATCHDOG_EXIT_SAVE = 76
# ProgressWatchdog exit codes (no checkpoint): no step boundary for stall_s (a hung
# node); fewer than min_steps_per_s steps per second over the window (a slow node).
WATCHDOG_EXIT_STALL = 77
WATCHDOG_EXIT_SLOW = 78


def _flush_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        # Best effort before os._exit.
        with contextlib.suppress(Exception):
            stream.flush()


class BudgetWatchdog:
    """Ends a process whose training loop is still running at ``fire_at`` (epoch s).

    A daemon thread sleeps until ``fire_at`` unless :meth:`disarm` is called first.
    Then it waits up to ``lock_timeout_s`` for ``step_lock`` (held by the training loop
    during each step), calls ``save`` holding it (so no step runs meanwhile), and calls
    ``exit_fn(0)``; without the lock ``exit_fn(WATCHDOG_EXIT_IN_STEP)``. A save that
    raises, or is still running ``save_timeout_s`` later (a hung write or GPU), ends
    with ``exit_fn(WATCHDOG_EXIT_SAVE)``. ``exit_fn`` defaults to ``os._exit`` (the
    training thread may be blocked, so a normal exit could wait on it forever).
    """

    def __init__(
        self,
        fire_at: float,
        step_lock: threading.Lock,
        save: Callable[[], object],
        lock_timeout_s: float = 30.0,
        save_timeout_s: float = 300.0,
        exit_fn: Callable[[int], object] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Arm (call :meth:`start` to run the thread)."""
        self.fire_at = fire_at
        self.step_lock = step_lock
        self.save = save
        self.lock_timeout_s = lock_timeout_s
        self.save_timeout_s = save_timeout_s
        self.exit_fn = exit_fn if exit_fn is not None else os._exit
        self.clock = clock
        self._disarmed = threading.Event()
        self.fired = False
        self._thread = threading.Thread(
            target=self._run, name="time-budget-watchdog", daemon=True
        )

    def start(self) -> None:
        """Start the thread."""
        self._thread.start()

    def disarm(self) -> None:
        """Training stopped by itself: never fire."""
        self._disarmed.set()

    @property
    def disarmed(self) -> bool:
        """Whether :meth:`disarm` was called."""
        return self._disarmed.is_set()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the thread (tests)."""
        self._thread.join(timeout)

    def _run(self) -> None:
        while not self._disarmed.is_set():
            remaining = self.fire_at - self.clock()
            if remaining <= 0:
                break
            self._disarmed.wait(min(remaining, 10.0))
        if not self._disarmed.is_set():
            self.fire()

    def _exit(self, code: int) -> None:
        _flush_streams()
        self.exit_fn(code)

    def fire(self) -> None:
        """Save at the next step boundary and end the process (see the class)."""
        self.fired = True
        log.warning(
            "time budget watchdog: training still running %.0f s after its deadline "
            "(a step or batch read hung?); waiting up to %.0f s for a step boundary",
            self.clock() - self.fire_at,
            self.lock_timeout_s,
        )
        if not self.step_lock.acquire(timeout=self.lock_timeout_s):
            if self._disarmed.is_set():
                return
            log.error(
                "time budget watchdog: no step boundary within %.0f s (stuck inside a "
                "step): exiting with code %d, no checkpoint",
                self.lock_timeout_s,
                WATCHDOG_EXIT_IN_STEP,
            )
            self._exit(WATCHDOG_EXIT_IN_STEP)
            return
        if self._disarmed.is_set():
            # The loop stopped by itself meanwhile (it saves its own checkpoint).
            self.step_lock.release()
            return
        timer = threading.Timer(self.save_timeout_s, self._save_timed_out)
        timer.daemon = True
        timer.start()
        try:
            path = self.save()
        except BaseException as exc:  # noqa: BLE001 (any failure ends the process)
            timer.cancel()
            log.error(
                "time budget watchdog: checkpoint save failed (%s: %s): exiting with "
                "code %d",
                type(exc).__name__,
                exc,
                WATCHDOG_EXIT_SAVE,
            )
            self._exit(WATCHDOG_EXIT_SAVE)
            return
        timer.cancel()
        log.warning("time budget watchdog: saved %s; exiting with code 0", path)
        self._exit(0)

    def _save_timed_out(self) -> None:
        log.error(
            "time budget watchdog: checkpoint save still running after %.0f s: exiting "
            "with code %d",
            self.save_timeout_s,
            WATCHDOG_EXIT_SAVE,
        )
        self._exit(WATCHDOG_EXIT_SAVE)


class ProgressWatchdog:
    """Ends a process whose training loop hangs or crawls (a bad node), from step 1 on.

    The training loop reports each step's start and end (:meth:`step_started`,
    :meth:`step_finished`); the first end (after the first step's compile) arms it.
    A daemon thread then wakes every ``poll_s`` and:

    * ``stall_s`` (None: off): with no step start or end for ``stall_s``, logs an
      ERROR naming the last finished step and calls ``exit_fn(WATCHDOG_EXIT_STALL)``;
    * ``min_steps_per_s`` (None: off): every ``rate_every_s``, once ``after_s`` have
      passed since the first step's end, computes the steps finished per second over
      the last ``window_s`` (at least; between its once-a-``rate_every_s`` samples) and
      below ``min_steps_per_s`` logs an ERROR and calls ``exit_fn(WATCHDOG_EXIT_SLOW)``.
      The window lies entirely after the first step's end and after the last
      :meth:`restart` (a checkpoint save, for one), so start-up and such pauses never
      count. ``until_s`` (None: never): the check stops ``until_s`` after the first
      step's end.

    Before acting it asks ``stopping()``: True (the loop has ended or ends at this
    step, so the end-of-training save and evals run) disarms it instead. :meth:`disarm`
    stops it for good. ``exit_fn`` defaults to ``os._exit``; ``clock`` (monotonic
    seconds) times the steps.
    """

    def __init__(
        self,
        stall_s: float | None = None,
        min_steps_per_s: float | None = None,
        after_s: float = 1800.0,
        window_s: float = 600.0,
        until_s: float | None = None,
        rate_every_s: float = 60.0,
        poll_s: float = 10.0,
        stopping: Callable[[], bool] | None = None,
        exit_fn: Callable[[int], object] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Set up (disarmed until the first step ends; call :meth:`start` for the thread)."""
        self.stall_s = stall_s
        self.min_steps_per_s = min_steps_per_s
        self.after_s = after_s
        self.window_s = window_s
        self.until_s = until_s
        self.rate_every_s = rate_every_s
        self.poll_s = poll_s
        self.stopping = stopping
        self.exit_fn = exit_fn if exit_fn is not None else os._exit
        self.clock = clock
        self._disarmed = threading.Event()
        self.fired: int | None = None
        # Written by the training thread, read by the watchdog's (plain attributes).
        self._first: float | None = None  # the first step's end: armed from then
        self._boundary = 0.0  # the last step start or end
        self._finished = 0  # steps finished since arming
        self._last_step = 0  # the trainer's step number of the last finished step
        self._in_step = False
        # The rate samples (time, steps finished), the oldest at or after the window's
        # earliest allowed start; owned by the watchdog's thread (and check()).
        self._samples: list[tuple[float, int]] = []
        self._next_rate_check = 0.0
        self._restarted = False
        self._thread = threading.Thread(
            target=self._run, name="progress-watchdog", daemon=True
        )

    def start(self) -> None:
        """Start the thread."""
        self._thread.start()

    def disarm(self) -> None:
        """Training ended (or is ending): never fire."""
        self._disarmed.set()

    @property
    def disarmed(self) -> bool:
        """Whether :meth:`disarm` was called."""
        return self._disarmed.is_set()

    @property
    def armed(self) -> bool:
        """Whether the first step has ended (and the watchdog is not disarmed)."""
        return self._first is not None and not self._disarmed.is_set()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the thread (tests)."""
        self._thread.join(timeout)

    def step_started(self) -> None:
        """A step starts (its batch is in hand)."""
        self._boundary = self.clock()
        self._in_step = True

    def step_finished(self, step: int) -> None:
        """Step ``step`` (the trainer's number) finished; the first call arms."""
        now = self.clock()
        self._boundary = now
        self._in_step = False
        self._last_step = step
        if self._first is None:
            # The thread reads these once _first is set: set them first.
            self._samples = [(now, 0)]
            self._next_rate_check = now + self.rate_every_s
            self._first = now
        else:
            self._finished += 1

    def restart(self) -> None:
        """A pause outside the steps ended (a checkpoint save): restart both clocks."""
        self._boundary = self.clock()
        self._restarted = True

    def _run(self) -> None:
        """The thread: a check every ``poll_s`` until disarmed or fired."""
        while not self._disarmed.wait(self.poll_s):
            try:
                if self.check() is not None:
                    return
            except Exception:  # a bug here must not pass silently
                log.exception("progress watchdog: check failed; watchdog off")
                return

    def check(self) -> int | None:
        """One check (the thread's): the exit code it ended with, else None."""
        if self._first is None or self._disarmed.is_set():
            return None
        now = self.clock()
        if self.stall_s is not None and now - self._boundary > self.stall_s:
            return self._fire(WATCHDOG_EXIT_STALL, self._stall_message(now))
        if self.min_steps_per_s is None or now < self._next_rate_check:
            return None
        # Late in a run a slow window is not worth losing the run for (no checkpoint yet):
        # the slow-node check stops until_s after the first step (None: never stops).
        if self.until_s is not None and now - self._first > self.until_s:
            return None
        self._next_rate_check = now + self.rate_every_s
        finished = self._finished
        if self._restarted:
            self._restarted = False
            self._samples = [(now, finished)]
            return None
        self._samples.append((now, finished))
        # Keep the newest sample at least window_s old as the window's start.
        while len(self._samples) > 1 and self._samples[1][0] <= now - self.window_s:
            self._samples.pop(0)
        start, start_finished = self._samples[0]
        if now - self._first < self.after_s or now - start < self.window_s:
            return None
        rate = (finished - start_finished) / (now - start)
        if rate >= self.min_steps_per_s:
            return None
        return self._fire(
            WATCHDOG_EXIT_SLOW,
            f"{rate:.2f} steps/s over the last {now - start:.0f} s, below the minimum "
            f"{self.min_steps_per_s:g} (a slow node?); last finished step "
            f"{self._last_step}, {now - self._first:.0f} s after the first step",
        )

    def _stall_message(self, now: float) -> str:
        """The stall's ERROR text: how long, and where the loop is stuck."""
        where = (
            f"inside step {self._last_step + 1}"
            if self._in_step
            else f"between steps (a batch read or callbacks) after step {self._last_step}"
        )
        return (
            f"no step boundary for {now - self._boundary:.0f} s (over {self.stall_s:g} "
            f"s): stuck {where}; last finished step {self._last_step}"
        )

    def _fire(self, code: int, message: str) -> int | None:
        """Log and exit with ``code``, unless the loop is stopping (then disarm)."""
        if self.stopping is not None and self.stopping():
            # The loop ended (the end-of-training save or evals are running).
            self.disarm()
            # Not "progress watchdog: ...": requeue scripts match that as a bad-node exit.
            log.warning(
                "time budget: %s, but the loop is stopping: the progress watchdog stands "
                "down",
                message,
            )
            return None
        self.fired = code
        log.error("progress watchdog: %s: exiting with code %d", message, code)
        _flush_streams()
        self.exit_fn(code)
        return code


class HardExitBackstop:
    """A last-resort exit that needs no GIL: :func:`faulthandler.dump_traceback_later`.

    faulthandler's timer is a C thread: ``timeout_s`` after the last :meth:`kick` it
    writes every thread's Python stack to ``file`` (stderr) and ends the process with
    ``_exit(1)``, even when no Python thread can run (see the module docstring).
    :meth:`kick` re-arms it, at most once every ``rearm_every_s`` unless ``force`` (each
    arm replaces faulthandler's timer thread), so it fires between ``timeout_s -
    rearm_every_s`` and ``timeout_s`` after the last kick. There is one such timer per
    process: arming replaces any other ``dump_traceback_later``. :meth:`cancel` ends it
    for good (a later :meth:`kick`, e.g. from an async save's thread, is ignored), as
    does a failure to arm (logged; e.g. a ``file`` without a file descriptor).
    ``arm_fn`` / ``cancel_fn`` (tests) default to faulthandler's.
    """

    def __init__(
        self,
        timeout_s: float,
        rearm_every_s: float = 10.0,
        file: Any = None,
        clock: Callable[[], float] = time.monotonic,
        arm_fn: Callable[..., object] | None = None,
        cancel_fn: Callable[[], object] | None = None,
    ) -> None:
        """Set up, not armed (the first :meth:`kick` arms)."""
        if not timeout_s > 0 or not 0 <= rearm_every_s < timeout_s:
            raise ValueError(
                f"need timeout_s > 0 and 0 <= rearm_every_s < timeout_s, got {timeout_s} "
                f"and {rearm_every_s}"
            )
        self.timeout_s = timeout_s
        self.rearm_every_s = rearm_every_s
        self.file = file
        self.clock = clock
        self._arm_fn = arm_fn or faulthandler.dump_traceback_later
        self._cancel_fn = cancel_fn or faulthandler.cancel_dump_traceback_later
        self._lock = threading.Lock()  # kicks may come from a save's thread
        self._armed_at: float | None = None
        self._cancelled = False

    @property
    def armed(self) -> bool:
        """Whether the timer runs (kicked, and not cancelled)."""
        return self._armed_at is not None

    def kick(self, force: bool = False) -> None:
        """Arm, or re-arm ``timeout_s`` from now if the last arm is ``rearm_every_s`` old."""
        with self._lock:
            if self._cancelled:
                return
            now = self.clock()
            if (
                not force
                and self._armed_at is not None
                and now - self._armed_at < self.rearm_every_s
            ):
                return
            try:
                self._arm_fn(
                    self.timeout_s,
                    exit=True,
                    file=self.file if self.file is not None else sys.stderr,
                )
            except Exception:  # e.g. a stderr without a file descriptor: run without it
                self._cancelled = True
                log.exception("hard exit: faulthandler's timer cannot be armed; off")
                return
            self._armed_at = now

    def cancel(self) -> None:
        """Stop the timer for good."""
        with self._lock:
            self._cancelled = True
            if self._armed_at is not None:
                self._armed_at = None
                self._cancel_fn()


@dataclass
class TimeBudgetCallback(Callback):
    """End training at ``job_start + budget_s - reserve_s`` and publish the progress.

    ``student_tail_s > 0``: the last ``student_tail_s`` seconds before the deadline train
    only the student (see the module docstring); the progress reaches 1 at their start.
    ``watchdog_grace_s`` (None: off): the watchdog fires this long after the deadline
    if the loop is still running (see the module docstring), waiting up to
    ``watchdog_lock_timeout_s`` for a step boundary and ``watchdog_save_timeout_s``
    for the save.
    ``stall_exit_s`` / ``min_steps_per_s`` (None: off): the progress watchdog (see the
    module docstring) ends a run with no step boundary for ``stall_exit_s``, or with
    fewer than ``min_steps_per_s`` steps per second over the last
    ``min_steps_per_s_window_s`` once ``min_steps_per_s_after_s`` have passed since the
    first step (and, with ``min_steps_per_s_until_s``, only until that long after it).
    ``stall_hard_exit_s`` (None: off): the GIL-free hard exit (see the module docstring)
    this long after the last step boundary, or after the loop's stop.
    ``chain_total_s`` (None: off): a chained run's total training seconds, of which
    this segment trains ``chain_segment_s`` at most (see the module docstring, with
    ``chain_resume``, ``chain_save_every_s`` and ``chain_finish_tolerance_s``).
    """

    budget_s: float = 4 * 3600.0
    reserve_s: float = 300.0
    job_start_env: str = "FR_JOB_START"
    student_tail_s: float = 0.0
    watchdog_grace_s: float | None = None
    watchdog_lock_timeout_s: float = 30.0
    watchdog_save_timeout_s: float = 300.0
    stall_exit_s: float | None = None
    min_steps_per_s: float | None = None
    min_steps_per_s_after_s: float = 1800.0
    min_steps_per_s_window_s: float = 600.0
    # The slow-node check stops this long after the first step (None: it runs to the end).
    min_steps_per_s_until_s: float | None = None
    # faulthandler's exit 1 this long after the last step boundary or the stop (None: off).
    stall_hard_exit_s: float | None = None
    # Chained segments (None: off): the whole run's training seconds over its segments.
    chain_total_s: float | None = None
    # This segment's training seconds at most (None: until its deadline).
    chain_segment_s: float | None = None
    # Refuse to start without a chain checkpoint to resume.
    chain_resume: bool = False
    # A safety checkpoint every this many seconds of a segment's training (None: off).
    chain_save_every_s: float | None = None
    # A run end at most this far past the segment's stop is trained to.
    chain_finish_tolerance_s: float = 30.0

    def pre_train(self) -> None:
        """Fix the deadline (and the student tail's start); arm the watchdog."""
        _reset_state()
        # Data parallel: rank 0's clock decides each step's progress (so every rank
        # sets the same LR) and when to stop, save or start the student tail (so every
        # rank joins the same collectives), broadcast on a CPU (gloo) group.
        self._sync_group: Any = None
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self._sync_group = dist.new_group(backend="gloo")
            log.info(
                "time budget: %d ranks follow rank 0's progress and stop/save "
                "decisions",
                dist.get_world_size(),
            )
        start = job_start_time(self.job_start_env)
        self._job_start = start if start is not None else time.time()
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
        if self.chain_total_s is not None:
            self._chain_pre_train()
        if self.student_tail_s > 0:
            # Fail now, not hours in, if the train module cannot train the student alone.
            self.trainer.train_module.student_tail_params()
            log.info(
                "time budget: student tail over the last %.0f s (starts in %.0f s)",
                self.student_tail_s,
                self._main_end - time.time(),
            )
            if self.chain_total_s is not None and (
                self._chain_done >= self._chain_main_span
            ):
                # The tail began in an earlier segment: only the student trains.
                self.trainer.train_module.start_student_tail()
        self._step_lock = threading.Lock()
        # Armed at the end of the first step (_post_step).
        self._backstop = self._build_backstop()
        self._watchdog: BudgetWatchdog | None = None
        if self.watchdog_grace_s is not None:
            self._watchdog = BudgetWatchdog(
                self._deadline + self.watchdog_grace_s,
                self._step_lock,
                self._watchdog_save,
                lock_timeout_s=self.watchdog_lock_timeout_s,
                save_timeout_s=self.watchdog_save_timeout_s,
            )
            self._watchdog.start()
            log.info(
                "time budget: watchdog armed for %.0f s after the deadline (%.0f s "
                "before the budget's end)",
                self.watchdog_grace_s,
                self.reserve_s - self.watchdog_grace_s,
            )
        self._progress_watchdog: ProgressWatchdog | None = None
        if self.stall_exit_s is not None or self.min_steps_per_s is not None:
            self._progress_watchdog = self._build_progress_watchdog()
            self._progress_watchdog.start()

    def _build_backstop(self) -> HardExitBackstop | None:
        """The hard exit of ``stall_hard_exit_s`` (None when off)."""
        hard_s = self.stall_hard_exit_s
        if hard_s is None:
            return None
        if not hard_s > 0:
            raise ValueError(f"stall_hard_exit_s must be > 0, got {hard_s}")
        rearm_every_s = min(10.0, hard_s / 10)
        if (
            self.stall_exit_s is not None
            and hard_s - rearm_every_s <= self.stall_exit_s
        ):
            log.warning(
                "time budget: stall_hard_exit_s (%.0f s) is not past stall_exit_s (%.0f s) "
                "by %.0f s: a stall may end with exit 1 before the progress watchdog's %d",
                hard_s,
                self.stall_exit_s,
                rearm_every_s,
                WATCHDOG_EXIT_STALL,
            )
        log.info(
            "time budget: hard exit (exit 1 with every thread's stack, needs no GIL) "
            "after %.0f s without a step boundary, from the first step's end, and %.0f s "
            "after the loop stops",
            hard_s,
            hard_s,
        )
        return HardExitBackstop(hard_s, rearm_every_s=rearm_every_s)

    def _kick_backstop(self, force: bool = False) -> None:
        """Re-arm the hard exit, if it is on and armed (the first step's end arms it)."""
        backstop: HardExitBackstop | None = getattr(self, "_backstop", None)
        if backstop is not None and backstop.armed:
            backstop.kick(force=force)

    def _cancel_backstop(self) -> None:
        """End the hard exit for good (post_train, an error, close)."""
        backstop = getattr(self, "_backstop", None)
        if backstop is not None:
            backstop.cancel()

    def _build_progress_watchdog(self) -> ProgressWatchdog:
        """The progress watchdog of ``stall_exit_s`` / ``min_steps_per_s``."""
        if self.stall_exit_s is not None and self.stall_exit_s <= 0:
            raise ValueError(f"stall_exit_s must be > 0, got {self.stall_exit_s}")
        if self.min_steps_per_s is not None and self.min_steps_per_s <= 0:
            raise ValueError(f"min_steps_per_s must be > 0, got {self.min_steps_per_s}")
        if self.min_steps_per_s_window_s <= 0 or self.min_steps_per_s_after_s < 0:
            raise ValueError(
                "min_steps_per_s_window_s must be > 0 and min_steps_per_s_after_s >= 0, "
                f"got {self.min_steps_per_s_window_s} and {self.min_steps_per_s_after_s}"
            )
        until_s = self.min_steps_per_s_until_s
        if until_s is not None and until_s <= 0:
            raise ValueError(f"min_steps_per_s_until_s must be > 0, got {until_s}")
        # The rate once a minute (more often for windows under 10 min).
        rate_every_s = min(60.0, self.min_steps_per_s_window_s / 10)
        polls = [10.0]
        if self.stall_exit_s is not None:
            polls.append(self.stall_exit_s / 10)
            log.info(
                "time budget: stall exit (code %d) after %.0f s without a step boundary, "
                "from the first step's end",
                WATCHDOG_EXIT_STALL,
                self.stall_exit_s,
            )
        if self.min_steps_per_s is not None:
            polls.append(rate_every_s)
            log.info(
                "time budget: slow-node exit (code %d) below %g steps/s over the last "
                "%.0f s, from %.0f s after the first step%s",
                WATCHDOG_EXIT_SLOW,
                self.min_steps_per_s,
                self.min_steps_per_s_window_s,
                self.min_steps_per_s_after_s,
                "" if until_s is None else f" until {until_s:.0f} s after it",
            )
            first_check_s = max(
                self.min_steps_per_s_after_s, self.min_steps_per_s_window_s
            )
            if until_s is not None and until_s <= first_check_s:
                log.warning(
                    "time budget: min_steps_per_s_until_s (%.0f s) is not past the first "
                    "possible slow-node check (%.0f s after the first step): it never fires",
                    until_s,
                    first_check_s,
                )
        return ProgressWatchdog(
            stall_s=self.stall_exit_s,
            min_steps_per_s=self.min_steps_per_s,
            after_s=self.min_steps_per_s_after_s,
            window_s=self.min_steps_per_s_window_s,
            until_s=until_s,
            rate_every_s=rate_every_s,
            poll_s=min(polls),
            stopping=self._loop_stopping,
        )

    def _loop_stopping(self) -> bool:
        """Whether the loop ended or ends at this step (the final save and evals follow).

        Asked by the progress watchdog before it acts, from its thread.
        """
        if self._stopped:
            return True
        trainer = self.trainer
        try:
            if trainer.is_canceled:
                return True
            for duration in (trainer.hard_stop, trainer.max_duration):
                if duration is not None and duration.due(
                    step=trainer.global_step,
                    tokens=trainer.global_train_tokens_seen,
                    epoch=trainer.epoch,
                ):
                    return True
        except Exception:  # the loop failed (on_error disarms the watchdog)
            return True
        return False

    def _watchdog_save(self) -> object:
        """The watchdog's save: stop at this step, the checkpointer's synchronous save."""
        from olmo_core.train.callbacks import CheckpointerCallback

        trainer = self.trainer
        trainer.hard_stop = Duration.steps(trainer.global_step)
        # The loop stops here: the save gets the hard exit's full time.
        self._kick_backstop(force=True)
        for callback in trainer.callbacks.values():
            if isinstance(callback, CheckpointerCallback) and callback.enabled:
                return callback._save_checkpoint(save_async=False)
        return trainer.save_checkpoint()

    def _disarm(self) -> None:
        for name in ("_watchdog", "_progress_watchdog"):
            watchdog = getattr(self, name, None)
            if watchdog is not None:
                watchdog.disarm()

    def pre_epoch(self) -> None:
        """``FR_DUMP_STACKS_S``: one dump of every thread's stack if no step ends by then.

        For debugging hangs before the first step (the watchdogs arm only after it). One
        dump, not repeated ones: faulthandler reads running threads' frames without the
        GIL, which can crash a busy process (it crashed one rank during a compile).
        """
        dump_s = float(os.environ.get("FR_DUMP_STACKS_S") or 0)
        if dump_s > 0 and getattr(self, "_t0", None) is None:
            faulthandler.dump_traceback_later(dump_s, repeat=False, file=sys.stderr)
            log.info("time budget: one stack dump in %.0f s unless a step ends", dump_s)

    def pre_step(self, batch: object) -> None:
        """Hold the step lock (the watchdog saves only between steps)."""
        del batch
        lock = getattr(self, "_step_lock", None)
        if lock is not None and not getattr(self, "_holding", False):
            lock.acquire()
            self._holding = True
        progress = getattr(self, "_progress_watchdog", None)
        if progress is not None:
            progress.step_started()
        self._kick_backstop()

    def post_checkpoint_saved(self, path: object) -> None:
        """A save between steps ended: the progress watchdog leaves out its pause.

        A chained run also writes the saved checkpoint's chain state (``chain.json``).
        """
        progress = getattr(self, "_progress_watchdog", None)
        if progress is not None:
            progress.restart()
        self._kick_backstop(force=True)
        if self.chain_total_s is not None:
            self._chain_write_state(path)

    # ------------------------------------------------------------ chained segments

    def state_dict(self) -> dict[str, Any]:
        """A chained run's state (training seconds done, segments); else empty."""
        if self.chain_total_s is None:
            return {}
        state = self._chain_state()
        # post_checkpoint_saved writes it (an async save ends steps later).
        snapshots: dict[int, dict[str, Any]] | None = getattr(
            self, "_chain_snapshots", None
        )
        if snapshots is None:
            snapshots = {}
            self._chain_snapshots = snapshots
        snapshots[state["step"]] = state
        return {"chain": state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Keep a loaded chain state for ``pre_train`` (the trainer loads before it)."""
        chain = state_dict.get("chain")
        if chain is not None and self.chain_total_s is None:
            log.warning(
                "time budget: the checkpoint is from a chained run, but chaining is off: "
                "its schedule position (%.0f of %.0f training s) is ignored",
                chain.get("done_s", 0.0),
                chain.get("total_s", 0.0),
            )
        self._chain_loaded = chain

    def _chain_pre_train(self) -> None:
        """Resume a chain's training seconds and schedule position, or start one."""
        assert self.chain_total_s is not None
        total = float(self.chain_total_s)
        tail = max(self.student_tail_s, 0.0)
        if total <= tail:
            raise ValueError(
                f"chain_total_s ({total:g}) must exceed student_tail_s ({tail:g})"
            )
        tolerance = self.chain_finish_tolerance_s
        if tolerance < 0 or (
            self.watchdog_grace_s is not None and tolerance >= self.watchdog_grace_s
        ):
            raise ValueError(
                f"chain_finish_tolerance_s ({tolerance:g}) must be >= 0 and below "
                f"watchdog_grace_s ({self.watchdog_grace_s})"
            )
        for name in ("chain_segment_s", "chain_save_every_s"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")
        step = self.trainer.global_step
        loaded = getattr(self, "_chain_loaded", None)
        if loaded is None:
            if self.chain_resume:
                raise RuntimeError(
                    "chained run: resume asked for, but no checkpoint with a chain state "
                    f"was loaded (step {step})"
                )
            if step > 0:
                raise RuntimeError(
                    f"chained run: the loaded checkpoint (step {step}) has no chain state"
                )
            done, segment, history = 0.0, 1, []
        else:
            done = float(loaded["done_s"])
            segment = int(loaded["segment"]) + 1
            history = list(loaded.get("segments", []))
            if float(loaded["total_s"]) != total:
                log.warning(
                    "time budget: chain total changed from %.0f to %.0f training s: the "
                    "schedule continues at %.0f s of the new total",
                    float(loaded["total_s"]),
                    total,
                    done,
                )
            _STATE["warmup_end_progress"] = loaded.get("warmup_end_progress")
        if total - done <= tolerance:
            raise RuntimeError(
                f"chained run already finished: {done:.0f} of {total:.0f} training s done"
            )
        self._chain_done_before = done
        self._chain_done = done
        self._chain_segment = segment
        self._chain_history = history
        self._chain_start_step = step
        self._chain_main_span = total - tail
        self._chain_startup_s: float | None = None
        self._chain_last_save = 0.0
        _STATE["progress"] = done / self._chain_main_span
        # Provisional (training starting now); fixed at the end of the first step.
        self._main_end = time.time() + self._chain_main_span - done
        log.info(
            "time budget: chain segment %d at step %d: %.0f of %.0f training s done "
            "(%.1f%%); this segment trains %s, until its deadline at most",
            segment,
            step,
            done,
            total,
            100.0 * done / total,
            f"the remaining {total - done:.0f} s"
            if self.chain_segment_s is None or self.chain_segment_s >= total - done
            else f"{self.chain_segment_s:.0f} s of the remaining {total - done:.0f} s",
        )

    def _chain_first_step(self, now: float) -> None:
        """Place this segment's stop and the main schedule's end on its clock.

        The segment ends at its deadline or after ``chain_segment_s`` of training,
        whichever is first, or at the run's end if that is at most the tolerance later.
        """
        assert self.chain_total_s is not None
        done = self._chain_done_before
        self._chain_end = now + self.chain_total_s - done
        self._main_end = now + self._chain_main_span - done
        self._chain_startup_s = now - self._job_start
        self._chain_last_save = now
        segment_end = self._deadline
        if self.chain_segment_s is not None:
            segment_end = min(segment_end, now + self.chain_segment_s)
        ends_run = self._chain_end <= segment_end + self.chain_finish_tolerance_s
        self._stop_at = self._chain_end if ends_run else segment_end
        log.info(
            "time budget: chain segment %d trains from %.0f s after job start for "
            "%.0f s, %s",
            self._chain_segment,
            self._chain_startup_s,
            self._stop_at - now,
            "to the run's end"
            if ends_run
            else (
                "to its deadline"
                if segment_end == self._deadline
                else "its share (chain_segment_s)"
            ),
        )

    def _chain_progress(self, now: float) -> float:
        """The run's training seconds so far (recorded) and its schedule progress."""
        done = self._chain_done_before + (now - (self._t0 or now))
        self._chain_done = done
        self.trainer.record_metric("time_budget/chain_train_s", done)
        self.trainer.record_metric(
            "time_budget/chain_segment", float(self._chain_segment)
        )
        return done / self._chain_main_span

    def _due(self, now: float) -> bool:
        """Whether training stops at this step: the deadline (chain: the segment's stop)."""
        if self.chain_total_s is None:
            return now >= self._deadline
        return now >= self._stop_at

    def _chain_state(self) -> dict[str, Any]:
        """The chain state at the last finished step (what a checkpoint saves)."""
        assert self.chain_total_s is not None
        total = float(self.chain_total_s)
        step = int(self.trainer.global_step)
        if getattr(self, "_chain_segment", None) is None:
            # Before pre_train (the checkpointer's step-0 save of a new run).
            loaded = getattr(self, "_chain_loaded", None) or {}
            done = float(loaded.get("done_s", 0.0))
            segment = int(loaded.get("segment", 0)) + 1
            warmup_end = loaded.get("warmup_end_progress")
            segments = list(loaded.get("segments", []))
        else:
            done = self._chain_done
            segment = self._chain_segment
            warmup_end = _STATE["warmup_end_progress"]
            current = {
                "segment": segment,
                "start_step": self._chain_start_step,
                "end_step": step,
                "train_s": done - self._chain_done_before,
                "startup_s": self._chain_startup_s,
                "job_start": self._job_start,
            }
            segments = [*self._chain_history, current]
        return {
            "version": 1,
            "total_s": total,
            "done_s": done,
            "remaining_s": max(total - done, 0.0),
            "finished": total - done <= self.chain_finish_tolerance_s,
            "segment": segment,
            "step": step,
            "warmup_end_progress": warmup_end,
            "segments": segments,
        }

    def _chain_safety_save(self) -> None:
        """An ephemeral checkpoint now; the segment's previous one is removed."""
        from olmo_core.train.callbacks import CheckpointerCallback

        for callback in self.trainer.callbacks.values():
            if isinstance(callback, CheckpointerCallback) and callback.enabled:
                path = callback._save_checkpoint(ephemeral=True)
                # As the checkpointer's own ephemeral saves: keep only the newest.
                callback._ephemeral_checkpoints.append(path)
                while len(callback._ephemeral_checkpoints) > 1:
                    callback._schedule_for_removal(
                        callback._ephemeral_checkpoints.pop(0)
                    )
                log.info(
                    "time budget: chain safety checkpoint %s (%.0f training s done)",
                    path,
                    self._chain_done,
                )
                return
        log.warning("time budget: no enabled checkpointer, no chain safety checkpoint")

    def _chain_write_state(self, path: object) -> None:
        """Write the saved checkpoint's chain state into the save folder (rank 0).

        ``chain.json`` (overwritten), a line of ``chain_log.jsonl``, and
        ``chain_finished`` when the run's total is done. A failure is logged, not raised
        (the checkpoint itself is saved).
        """
        try:
            # Every rank drops the saved step's snapshot (only rank 0 writes).
            match = re.fullmatch(r"step(\d+)", os.path.basename(str(path).rstrip("/")))
            snapshots = getattr(self, "_chain_snapshots", None) or {}
            state = snapshots.pop(int(match.group(1)), None) if match else None
            if get_rank() != 0:
                return
            folder = str(self.trainer.save_folder)
            if is_url(folder):
                log.warning("time budget: chain state files need a local save folder")
                return
            if state is None:
                state = self._chain_state()
            record = {
                **state,
                "checkpoint": str(path),
                "saved_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            }
            text = json.dumps(record, indent=1)
            tmp = os.path.join(folder, f".{CHAIN_STATE_FILE}.tmp{os.getpid()}")
            with open(tmp, "w") as f:
                f.write(text + "\n")
            os.replace(tmp, os.path.join(folder, CHAIN_STATE_FILE))
            with open(os.path.join(folder, CHAIN_LOG_FILE), "a") as f:
                f.write(json.dumps(record) + "\n")
            if record["finished"]:
                with open(os.path.join(folder, CHAIN_FINISHED_FILE), "w") as f:
                    f.write(text + "\n")
            log.info(
                "time budget: chain state of %s: %.0f of %.0f training s done%s",
                path,
                record["done_s"],
                record["total_s"],
                " (finished)" if record["finished"] else "",
            )
        except Exception:  # the checkpoint is saved; only the state files failed
            log.exception("time budget: could not write the chain state files")

    def _release_step(self) -> None:
        if getattr(self, "_holding", False):
            self._holding = False
            self._step_lock.release()

    def post_train(self) -> None:
        """Training ended: disarm the watchdogs (the final save is done: no hard exit)."""
        self._disarm()
        self._cancel_backstop()
        self._release_step()

    def on_error(self, exc: BaseException) -> None:
        """Training failed: disarm the watchdogs."""
        del exc
        self._disarm()
        self._cancel_backstop()
        self._release_step()

    def close(self) -> None:
        """Disarm the watchdogs."""
        self._disarm()
        self._cancel_backstop()

    def post_step(self) -> None:
        """Update the progress; stop at the deadline."""
        try:
            self._post_step()
        finally:
            self._release_step()

    def _post_step(self) -> None:
        now = time.time()
        if self._progress_watchdog is not None:
            self._progress_watchdog.step_finished(self.trainer.global_step)
        if self._backstop is not None:
            self._backstop.kick()  # the first step's end arms it
        if self._t0 is None:
            self._t0 = now
            if self._backstop is None and float(
                os.environ.get("FR_DUMP_STACKS_S") or 0
            ):
                faulthandler.cancel_dump_traceback_later()
            log.info(
                "time budget: first step done %.0f s after job start",
                now - self._job_start,
            )
            if self.chain_total_s is not None:
                self._chain_first_step(now)
        if self.chain_total_s is None:
            span = max(self._main_end - self._t0, 1e-6)
            progress = (now - self._t0) / span
        else:
            progress = self._chain_progress(now)
        train_module = self.trainer.train_module
        start_tail = (
            self.student_tail_s > 0
            and now >= self._main_end
            and not train_module.student_tail
        )
        stop = not self._stopped and self._due(now)
        save = (
            not stop
            and self.chain_save_every_s is not None
            and not self._stopped
            and now - self._chain_last_save >= self.chain_save_every_s
            # Not within the tolerance of the stop: the final save follows, and a save
            # there would already count as the run's end (chain_finished twice).
            and self._stop_at - now > self.chain_finish_tolerance_s
        )
        progress, start_tail, stop, save = self._agree(progress, start_tail, stop, save)
        _STATE["progress"] = progress
        self.trainer.record_metric("time_budget/progress", progress)
        self.trainer.record_metric(
            "time_budget/elapsed_h", (now - self._job_start) / 3600.0
        )
        if self.student_tail_s > 0:
            # Whether this step trained only the student; then start the tail.
            self.trainer.record_metric(
                "time_budget/student_tail", float(train_module.student_tail)
            )
            if start_tail:
                log.info(
                    "time budget: student tail from step %d (%.0f s before the deadline)",
                    self.trainer.global_step + 1,
                    self._deadline - now,
                )
                train_module.start_student_tail()
        if stop:
            self._stopped = True
            # The loop stops by itself: no watchdog, but the hard exit covers the final
            # save (re-armed for its full time; post_train cancels it).
            self._disarm()
            self._kick_backstop(force=True)
            step = self.trainer.global_step
            log.info(
                "time budget: deadline reached at step %d (%.2f h after job start)",
                step,
                (now - self._job_start) / 3600.0,
            )
            if self.chain_total_s is not None:
                remaining = self.chain_total_s - self._chain_done
                log.info(
                    "time budget: chain segment %d ends: %.0f of %.0f training s done, %s",
                    self._chain_segment,
                    self._chain_done,
                    self.chain_total_s,
                    "the run is finished"
                    if remaining <= self.chain_finish_tolerance_s
                    else f"{remaining:.0f} s left for the next segments",
                )
            self.trainer.hard_stop = Duration.steps(step)
        elif save:
            self._chain_safety_save()
            self._chain_last_save = time.time()

    def _agree(
        self, progress: float, start_tail: bool, stop: bool, save: bool
    ) -> tuple[float, bool, bool, bool]:
        """Rank 0's values of this step's progress and decisions (data parallel)."""
        group = getattr(self, "_sync_group", None)
        if group is None:
            return progress, start_tail, stop, save
        values = torch.tensor(
            [progress, float(start_tail), float(stop), float(save)],
            dtype=torch.float64,
        )
        dist.broadcast(values, src=0, group=group)
        return (
            float(values[0]),
            bool(values[1]),
            bool(values[2]),
            bool(values[3]),
        )
