"""Tests for the wall-clock schedules in olmoearth_pretrain.train.time_budget."""

import math
from typing import Any
from unittest.mock import MagicMock

import pytest

from olmoearth_pretrain.train import time_budget
from olmoearth_pretrain.train.time_budget import (
    TimeBudgetCallback,
    TimeBudgetCosWithWarmup,
    TimeBudgetWSD,
)


@pytest.fixture(autouse=True)
def reset_progress() -> Any:
    """Every test starts and ends at progress 0."""
    time_budget._reset_state()
    yield
    time_budget._reset_state()


def _lr(scheduler: Any, step: int, progress: float, initial_lr: float = 1.0) -> float:
    time_budget._STATE["progress"] = progress
    return scheduler.get_lr(initial_lr, step, 0)


def test_wsd_one_minus_sqrt_curve() -> None:
    """Warmup by steps, constant, then 1 - sqrt over the last 20% of the time, to 0."""
    s = TimeBudgetWSD(warmup=100, decay_fraction=0.2)
    assert _lr(s, 0, 0.0) == 0.0
    assert _lr(s, 50, 0.001) == pytest.approx(0.5)
    for progress in (0.01, 0.3, 0.79):
        assert _lr(s, 1000, progress) == 1.0
    assert _lr(s, 1000, 0.8) == pytest.approx(1.0)  # the window's start, to rounding
    assert _lr(s, 1000, 0.85) == pytest.approx(0.5)  # f = 1/4
    assert _lr(s, 1000, 0.9) == pytest.approx(1 - math.sqrt(0.5))
    assert _lr(s, 1000, 0.98) == pytest.approx(1 - math.sqrt(0.9))
    assert _lr(s, 1000, 1.0) == 0.0
    assert _lr(s, 1000, 1.3) == 0.0  # past the deadline (the save reserve)


def test_wsd_linear_to_alpha_f() -> None:
    """Linear decay to alpha_f * lr; the curve scales with the initial LR."""
    s = TimeBudgetWSD(warmup=0, decay_fraction=0.5, decay_shape="linear", alpha_f=0.1)
    assert _lr(s, 10, 0.5, 2e-4) == pytest.approx(2e-4)
    assert _lr(s, 10, 0.75, 2e-4) == pytest.approx(2e-4 * (0.1 + 0.9 * 0.5))
    assert _lr(s, 10, 1.0, 2e-4) == pytest.approx(2e-5)


def test_wsd_is_monotone_after_warmup() -> None:
    """Non-increasing in progress after warmup, for both shapes."""
    for shape in ("1-sqrt", "linear"):
        s = TimeBudgetWSD(warmup=10, decay_fraction=0.3, decay_shape=shape)
        values = [_lr(s, 100, p / 100) for p in range(0, 111)]
        assert all(a >= b for a, b in zip(values, values[1:]))
        assert values[0] == 1.0 and values[100] == 0.0


def test_wsd_warmup_matches_cosine_warmup() -> None:
    """Before the decay window, WSD's warmup is TimeBudgetCosWithWarmup's."""
    wsd = TimeBudgetWSD(warmup=200, warmup_min_lr=0.1)
    cos = TimeBudgetCosWithWarmup(warmup=200, warmup_min_lr=0.1)
    for step in (0, 1, 77, 199):
        assert _lr(wsd, step, 0.01) == pytest.approx(_lr(cos, step, 0.01))


def test_wsd_decay_inside_warmup() -> None:
    """A decay window that starts during warmup still ends at alpha_f * lr."""
    s = TimeBudgetWSD(warmup=100, decay_fraction=1.0)
    assert _lr(s, 50, 0.25) == pytest.approx(0.5 * (1 - math.sqrt(0.25)))
    assert _lr(s, 50, 1.0) == 0.0


def test_wsd_zero_decay_fraction_is_constant() -> None:
    """decay_fraction=0: constant after warmup."""
    s = TimeBudgetWSD(warmup=0, decay_fraction=0.0)
    assert _lr(s, 5, 0.999) == 1.0 and _lr(s, 5, 1.5) == 1.0


def test_wsd_validation() -> None:
    """Bad decay settings fail at construction."""
    with pytest.raises(ValueError):
        TimeBudgetWSD(decay_fraction=1.5)
    with pytest.raises(ValueError):
        TimeBudgetWSD(decay_shape="cosine")


def test_wsd_follows_the_budget_callback_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decay is placed by the TimeBudgetCallback's wall-clock progress."""
    clock = {"now": 1000.0}
    monkeypatch.setattr(time_budget.time, "time", lambda: clock["now"])
    monkeypatch.setenv("FR_TEST_JOB_START", "1000")
    callback = TimeBudgetCallback(
        budget_s=1100.0, reserve_s=100.0, job_start_env="FR_TEST_JOB_START"
    )
    callback.trainer = MagicMock(global_step=1)
    callback.pre_train()
    clock["now"] = 1000.0  # first step ends: t0, progress 0
    callback.post_step()
    s = TimeBudgetWSD(warmup=0, decay_fraction=0.2)
    for now, expected in [
        (1400.0, 1.0),
        (1800.0, 1.0),
        (1850.0, 0.5),
        (2000.0, 0.0),
    ]:
        clock["now"] = now
        callback.post_step()
        assert s.get_lr(1.0, 10, 0) == pytest.approx(expected)


# ------------------------------------------------------------------ job start, watchdog


def test_job_start_time_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Epoch seconds, ``container`` (PID 1's start), unset or garbage: None."""
    import time

    monkeypatch.setenv("FR_TEST_JOB_START", "1234.5")
    assert time_budget.job_start_time("FR_TEST_JOB_START") == 1234.5
    monkeypatch.setenv("FR_TEST_JOB_START", "soon")
    assert time_budget.job_start_time("FR_TEST_JOB_START") is None
    monkeypatch.delenv("FR_TEST_JOB_START")
    assert time_budget.job_start_time("FR_TEST_JOB_START") is None
    assert time_budget.seconds_since_job_start("FR_TEST_JOB_START") is None
    start = time_budget.container_start_time()
    if start is None:
        pytest.skip("no /proc")
    assert start is not None
    assert time.time() - 10 * 365 * 86400 < start <= time.time()
    monkeypatch.setenv("FR_TEST_JOB_START", "container")
    assert time_budget.job_start_time("FR_TEST_JOB_START") == start
    since = time_budget.seconds_since_job_start("FR_TEST_JOB_START")
    assert since is not None and since >= 0


class _Exit:
    """Records the watchdog's exit codes instead of ending the process."""

    def __init__(self) -> None:
        self.codes: list[int] = []

    def __call__(self, code: int) -> None:
        self.codes.append(code)


def _watchdog(save: Any, lock: Any = None, **kwargs: Any) -> tuple[Any, _Exit]:
    import threading
    import time

    exit_fn = _Exit()
    dog = time_budget.BudgetWatchdog(
        time.time() - 1.0,
        lock or threading.Lock(),
        save,
        exit_fn=exit_fn,
        **kwargs,
    )
    return dog, exit_fn


def test_watchdog_saves_between_steps_and_exits_0() -> None:
    """Past its time with no step running: one save, then exit code 0."""
    saved: list[int] = []

    def save() -> str:
        saved.append(1)
        return "step7"

    dog, exit_fn = _watchdog(save)
    dog.start()
    dog.join(5)
    assert dog.fired and saved == [1] and exit_fn.codes == [0]


def test_watchdog_stuck_inside_a_step_exits_without_saving() -> None:
    """The step lock never frees: no save, WATCHDOG_EXIT_IN_STEP."""
    import threading

    lock = threading.Lock()
    lock.acquire()
    saved = []
    dog, exit_fn = _watchdog(lambda: saved.append(1), lock, lock_timeout_s=0.05)
    dog.start()
    dog.join(5)
    assert saved == [] and exit_fn.codes == [time_budget.WATCHDOG_EXIT_IN_STEP]


def test_watchdog_failed_or_hung_save() -> None:
    """A save that raises, or outlasts save_timeout_s: WATCHDOG_EXIT_SAVE."""
    import time

    def boom() -> None:
        raise OSError("disk")

    dog, exit_fn = _watchdog(boom)
    dog.start()
    dog.join(5)
    assert exit_fn.codes == [time_budget.WATCHDOG_EXIT_SAVE]
    dog, exit_fn = _watchdog(lambda: time.sleep(0.5), save_timeout_s=0.05)
    dog.start()
    dog.join(5)
    # The timer exits first (os._exit would end the process there).
    assert exit_fn.codes[0] == time_budget.WATCHDOG_EXIT_SAVE


def test_watchdog_disarmed_never_fires() -> None:
    """Disarmed before its time: the thread ends without a save or an exit."""
    import threading
    import time

    exit_fn = _Exit()
    saved = []
    dog = time_budget.BudgetWatchdog(
        time.time() + 0.2, threading.Lock(), lambda: saved.append(1), exit_fn=exit_fn
    )
    dog.start()
    dog.disarm()
    dog.join(5)
    assert not dog.fired and saved == [] and exit_fn.codes == []


def _callback_with_watchdog(
    monkeypatch: pytest.MonkeyPatch, budget_s: float, grace_s: float
) -> tuple[TimeBudgetCallback, _Exit, list[int]]:
    """A callback whose budget ends ``budget_s`` after now, watchdog exits recorded."""
    import time

    exit_fn = _Exit()
    monkeypatch.setattr(time_budget.os, "_exit", exit_fn)
    monkeypatch.setenv("FR_TEST_JOB_START", str(time.time()))
    callback = TimeBudgetCallback(
        budget_s=budget_s,
        reserve_s=0.0,
        job_start_env="FR_TEST_JOB_START",
        watchdog_grace_s=grace_s,
        watchdog_lock_timeout_s=0.1,
        watchdog_save_timeout_s=5.0,
    )
    saved: list[int] = []
    trainer = MagicMock(global_step=3, callbacks={})

    def save_checkpoint() -> str:
        saved.append(trainer.global_step)
        return "step3"

    trainer.save_checkpoint = save_checkpoint
    callback.trainer = trainer
    return callback, exit_fn, saved


def test_callback_watchdog_saves_a_hung_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop hangs between steps across the deadline: save step 3, exit 0."""
    callback, exit_fn, saved = _callback_with_watchdog(monkeypatch, 0.05, 0.05)
    callback.pre_train()
    callback.pre_step({})
    callback.post_step()  # before the deadline; then the "batch read" hangs
    assert callback._watchdog is not None
    callback._watchdog.join(5)
    assert saved == [3] and exit_fn.codes == [0]
    assert callback.trainer.hard_stop is not None


def test_callback_watchdog_in_a_hung_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop hangs inside a step: no save, exit WATCHDOG_EXIT_IN_STEP."""
    callback, exit_fn, saved = _callback_with_watchdog(monkeypatch, 0.05, 0.05)
    callback.pre_train()
    callback.pre_step({})  # ... and never reaches post_step
    assert callback._watchdog is not None
    callback._watchdog.join(5)
    assert saved == [] and exit_fn.codes == [time_budget.WATCHDOG_EXIT_IN_STEP]


def test_callback_normal_stop_disarms(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline found by post_step stops the loop and disarms the watchdog."""
    import time

    callback, exit_fn, saved = _callback_with_watchdog(monkeypatch, 0.05, 0.3)
    callback.pre_train()
    time.sleep(0.1)
    callback.pre_step({})
    callback.post_step()
    assert callback._watchdog is not None
    assert callback.trainer.hard_stop is not None and callback._watchdog.disarmed
    callback.post_train()
    callback._watchdog.join(5)
    assert not callback._watchdog.fired and saved == [] and exit_fn.codes == []


def test_callback_without_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    """watchdog_grace_s None (default): no thread; the steps take no lock."""
    callback = TimeBudgetCallback(budget_s=100.0, reserve_s=0.0)
    callback.trainer = MagicMock(global_step=1)
    callback.pre_train()
    assert callback._watchdog is None
    callback.pre_step({})
    callback.post_step()
    assert not callback._step_lock.locked()
