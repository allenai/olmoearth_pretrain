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


def test_watchdog_without_a_finished_step_exits_without_saving() -> None:
    """No step finished (start-up past the deadline): no save, WATCHDOG_EXIT_NO_STEP."""
    saved: list[int] = []
    dog, exit_fn = _watchdog(lambda: saved.append(1), trained=lambda: False)
    dog.start()
    dog.join(5)
    assert dog.fired and saved == []
    assert exit_fn.codes == [time_budget.WATCHDOG_EXIT_NO_STEP]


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


def test_callback_watchdog_during_the_start_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The warm-ups run past the deadline (no step yet): no step-0 save, a non-zero exit."""
    callback, exit_fn, saved = _callback_with_watchdog(monkeypatch, 0.05, 0.05)
    callback.trainer.global_step = 0
    callback.pre_train()  # ... and the train module's pre_train never ends in time
    assert callback._watchdog is not None
    callback._watchdog.join(5)
    assert saved == [] and exit_fn.codes == [time_budget.WATCHDOG_EXIT_NO_STEP]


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


# ------------------------------------------------------------------ progress watchdog


class _Clock:
    """A settable monotonic clock."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _progress(**kwargs: Any) -> tuple[Any, _Exit, _Clock]:
    """A ProgressWatchdog on a fake clock, exits recorded (no thread: call check())."""
    clock = _Clock()
    exit_fn = _Exit()
    dog = time_budget.ProgressWatchdog(exit_fn=exit_fn, clock=clock, **kwargs)
    return dog, exit_fn, clock


def test_progress_stall_waits_for_the_first_step() -> None:
    """Before the first step ends (compile, warm-ups) no stall counts, however long."""
    dog, exit_fn, clock = _progress(stall_s=900.0)
    assert dog.check() is None
    dog.step_started()  # step 1: compiles for an hour
    clock.now += 3600.0
    assert dog.check() is None and not dog.armed and exit_fn.codes == []
    dog.step_finished(1)
    assert dog.armed
    clock.now += 899.0
    assert dog.check() is None and exit_fn.codes == []


def test_progress_stall_fires_after_arming(caplog: pytest.LogCaptureFixture) -> None:
    """No step boundary for stall_s after the first step: ERROR, WATCHDOG_EXIT_STALL."""
    import logging

    dog, exit_fn, clock = _progress(stall_s=900.0)
    for step in range(1, 6):
        dog.step_started()
        clock.now += 0.1
        dog.step_finished(step)
        assert dog.check() is None
    dog.step_started()  # step 6 hangs
    clock.now += 901.0
    with caplog.at_level(logging.ERROR):
        assert dog.check() == time_budget.WATCHDOG_EXIT_STALL
    assert exit_fn.codes == [time_budget.WATCHDOG_EXIT_STALL] == [77]
    assert dog.fired == 77
    assert "stuck inside step 6; last finished step 5" in caplog.text


def test_progress_stall_between_steps(caplog: pytest.LogCaptureFixture) -> None:
    """A hang after a step's end (a batch read) counts too, and says so."""
    import logging

    dog, exit_fn, clock = _progress(stall_s=60.0)
    dog.step_started()
    dog.step_finished(41)
    clock.now += 61.0
    with caplog.at_level(logging.ERROR):
        assert dog.check() == time_budget.WATCHDOG_EXIT_STALL
    assert "between steps (a batch read or callbacks) after step 41" in caplog.text


def test_progress_stall_not_while_stopping(caplog: pytest.LogCaptureFixture) -> None:
    """Once the loop stops (the final save and evals): no exit, disarmed, logged.

    The log line must not read "progress watchdog: ...", which the requeue script
    takes for a bad-node exit.
    """
    stopping = {"value": False}
    dog, exit_fn, clock = _progress(stall_s=10.0, stopping=lambda: stopping["value"])
    dog.step_finished(1)
    stopping["value"] = True
    clock.now += 600.0
    with caplog.at_level("WARNING"):
        assert dog.check() is None and exit_fn.codes == [] and dog.disarmed
    assert "the progress watchdog stands down" in caplog.text
    assert "progress watchdog:" not in caplog.text


def _run_steps(
    dog: Any, clock: _Clock, steps_per_s: float, seconds: float, step: int
) -> tuple[int, float | None]:
    """Steps at a fixed rate for ``seconds``, a check each simulated second.

    Returns the last step and the training time (since the first step) of the first
    exit, or None.
    """
    dt = 1.0 / steps_per_s
    end = clock.now + seconds
    next_check = clock.now + 1.0
    while clock.now < end:
        clock.now += dt
        step += 1
        dog.step_started()
        dog.step_finished(step)
        while clock.now >= next_check:
            if dog.check() is not None:
                assert dog._first is not None
                return step, clock.now - dog._first
            next_check += 1.0
    return step, None


def test_progress_slow_node_fires_after_after_s() -> None:
    """2 steps/s against a minimum of 5: exit WATCHDOG_EXIT_SLOW, not before after_s."""
    dog, exit_fn, clock = _progress(min_steps_per_s=5.0, after_s=1800.0, window_s=600.0)
    _, fired_at = _run_steps(dog, clock, 2.0, 4000.0, 0)
    assert exit_fn.codes == [time_budget.WATCHDOG_EXIT_SLOW] == [78]
    assert fired_at is not None and 1800.0 <= fired_at < 1800.0 + 61.0


def test_progress_slow_node_not_on_a_fast_node() -> None:
    """11 steps/s for the whole run (and 5.5 steps/s, just above 5): no exit."""
    for rate in (11.0, 5.5):
        dog, exit_fn, clock = _progress(min_steps_per_s=5.0, after_s=1800.0)
        _run_steps(dog, clock, rate, 4000.0, 0)
        assert exit_fn.codes == [] and dog.fired is None


def test_progress_slow_node_window_inside_training() -> None:
    """A slow start-up or a checkpoint pause before restart() never enters the window.

    A 400 s pause with no steps in a 600 s window at 11 steps/s would read ~3.7
    steps/s; after restart() the window starts after it.
    """
    for restart in (True, False):
        dog, exit_fn, clock = _progress(
            min_steps_per_s=5.0, after_s=1800.0, window_s=600.0
        )
        dog.step_started()
        clock.now += 3000.0  # the first step's compile: not training time
        step, fired = _run_steps(dog, clock, 11.0, 2000.0, 0)
        assert fired is None
        clock.now += 400.0  # a checkpoint save between steps
        if restart:
            dog.restart()
        _, fired = _run_steps(dog, clock, 11.0, 1500.0, step)
        assert (fired is None) == restart, restart
        assert exit_fn.codes == ([] if restart else [time_budget.WATCHDOG_EXIT_SLOW])


def test_progress_watchdog_thread_exits_and_disarms() -> None:
    """The thread: a stall exit through exit_fn; disarmed, it ends without one."""
    import time

    exit_fn = _Exit()
    dog = time_budget.ProgressWatchdog(stall_s=0.1, poll_s=0.01, exit_fn=exit_fn)
    dog.start()
    time.sleep(0.3)  # not armed yet: the first step "compiles"
    assert exit_fn.codes == []
    dog.step_finished(1)
    dog.join(5)
    assert exit_fn.codes == [time_budget.WATCHDOG_EXIT_STALL]
    exit_fn = _Exit()
    dog = time_budget.ProgressWatchdog(stall_s=0.1, poll_s=0.01, exit_fn=exit_fn)
    dog.start()
    dog.step_finished(1)
    dog.disarm()
    dog.join(5)
    assert exit_fn.codes == [] and dog.fired is None


def _loop_trainer(global_step: int = 1) -> Any:
    """A MagicMock trainer whose loop is running (not canceled, no stop due)."""
    from olmo_core.train.common import Duration

    trainer = MagicMock(global_step=global_step, callbacks={})
    trainer.is_canceled = False
    trainer.hard_stop = None
    trainer.max_duration = Duration.steps(10**9)
    trainer.global_train_tokens_seen = 0
    trainer.epoch = 1
    return trainer


def _callback_with_progress(
    monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> tuple[TimeBudgetCallback, _Exit]:
    """A callback with a far deadline and the progress watchdog, exits recorded."""
    import time

    exit_fn = _Exit()
    monkeypatch.setattr(time_budget.os, "_exit", exit_fn)
    monkeypatch.setenv("FR_TEST_JOB_START", str(time.time()))
    callback = TimeBudgetCallback(
        budget_s=3600.0, reserve_s=0.0, job_start_env="FR_TEST_JOB_START", **kwargs
    )
    callback.trainer = _loop_trainer()
    return callback, exit_fn


def _step(callback: TimeBudgetCallback) -> None:
    callback.trainer.global_step += 1
    callback.pre_step({})
    callback.post_step()


def test_callback_stall_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """stall_exit_s: not during the first step; after it, no boundary -> exit 77."""
    import time

    callback, exit_fn = _callback_with_progress(monkeypatch, stall_exit_s=0.4)
    callback.pre_train()
    dog = callback._progress_watchdog
    assert dog is not None and dog.poll_s == pytest.approx(0.04)
    callback.trainer.global_step = 1
    callback.pre_step({})
    time.sleep(0.8)  # the first step compiles: not armed
    assert exit_fn.codes == [] and not dog.armed
    callback.post_step()
    for _ in range(3):
        _step(callback)
    assert dog._last_step == 4
    callback.trainer.global_step += 1
    callback.pre_step({})  # step 5 hangs
    dog.join(5)
    assert exit_fn.codes == [time_budget.WATCHDOG_EXIT_STALL]
    callback.close()


def test_callback_slow_node_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """min_steps_per_s: far fewer steps than the minimum over the window -> exit 78."""
    callback, exit_fn = _callback_with_progress(
        monkeypatch,
        min_steps_per_s=1000.0,
        min_steps_per_s_after_s=0.0,
        min_steps_per_s_window_s=0.2,
    )
    callback.pre_train()
    dog = callback._progress_watchdog
    assert dog is not None
    assert dog.rate_every_s == pytest.approx(0.02) and dog.stall_s is None
    for _ in range(3):
        _step(callback)
    dog.join(5)
    assert exit_fn.codes == [time_budget.WATCHDOG_EXIT_SLOW]
    callback.close()


def test_callback_progress_off_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline stops the loop: the progress watchdog stands down for the save."""
    import time

    callback, exit_fn = _callback_with_progress(monkeypatch, stall_exit_s=0.1)
    callback.budget_s = 0.05
    callback.pre_train()
    time.sleep(0.1)
    _step(callback)  # past the deadline: hard_stop, both watchdogs disarmed
    dog = callback._progress_watchdog
    assert dog is not None and dog.disarmed
    assert callback.trainer.hard_stop is not None
    time.sleep(0.3)  # the final save
    dog.join(5)
    assert exit_fn.codes == []


def test_callback_progress_not_after_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop due (hard_stop, a cancel) holds the exit until post_train disarms.

    The checkpointer's post_train (priority 1) saves before the callback's.
    """
    from olmo_core.train.common import Duration

    for stop in ("hard_stop", "cancel"):
        callback, exit_fn = _callback_with_progress(monkeypatch, stall_exit_s=0.1)
        callback.pre_train()
        _step(callback)
        if stop == "hard_stop":
            callback.trainer.hard_stop = Duration.steps(callback.trainer.global_step)
        else:
            callback.trainer.is_canceled = True
        dog = callback._progress_watchdog
        assert dog is not None
        dog.join(5)  # it wakes, sees the stop, disarms
        assert exit_fn.codes == [] and dog.disarmed and dog.fired is None


def test_callback_checkpoint_saved_restarts(monkeypatch: pytest.MonkeyPatch) -> None:
    """post_checkpoint_saved restarts the progress watchdog's clocks."""
    callback, _ = _callback_with_progress(monkeypatch, stall_exit_s=600.0)
    callback.pre_train()
    _step(callback)
    dog = callback._progress_watchdog
    assert dog is not None
    before = dog._boundary
    callback.post_checkpoint_saved("step2")
    assert dog._restarted and dog._boundary >= before
    callback.close()
    dog.join(5)


def test_callback_progress_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-positive thresholds fail at pre_train."""
    for kwargs in (
        {"stall_exit_s": 0.0},
        {"min_steps_per_s": -1.0},
        {"min_steps_per_s": 5.0, "min_steps_per_s_window_s": 0.0},
        {"min_steps_per_s": 5.0, "min_steps_per_s_until_s": 0.0},
    ):
        callback, _ = _callback_with_progress(monkeypatch, **kwargs)
        with pytest.raises(ValueError):
            callback.pre_train()


def test_callback_progress_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both options None (the default): no thread, the steps as before."""
    import threading

    callback, exit_fn = _callback_with_progress(monkeypatch)
    assert callback.stall_exit_s is None and callback.min_steps_per_s is None
    callback.pre_train()
    assert callback._progress_watchdog is None
    assert not any(t.name == "progress-watchdog" for t in threading.enumerate())
    for _ in range(3):
        _step(callback)
    callback.post_checkpoint_saved("x")
    callback.post_train()
    assert exit_fn.codes == [] and not callback._step_lock.locked()


def test_slow_check_stops_after_until_s() -> None:
    """With until_s, a slow window late in the run does not exit (the run is kept)."""
    from olmoearth_pretrain.train.time_budget import ProgressWatchdog

    clock = [0.0]
    exits: list[int] = []
    wd = ProgressWatchdog(
        min_steps_per_s=7.0,
        after_s=100.0,
        window_s=50.0,
        until_s=300.0,
        rate_every_s=10.0,
        exit_fn=exits.append,
        clock=lambda: clock[0],
    )
    step = 0
    wd.step_started()
    wd.step_finished(step)
    # Fast until t=400 (10 steps/s), then slow (1 step/s): past until_s, so no exit.
    while clock[0] < 1000.0:
        clock[0] += 1.0
        rate = 10 if clock[0] < 400.0 else 1
        for _ in range(rate):
            step += 1
            wd.step_started()
            wd.step_finished(step)
        wd.check()
    assert exits == []


def test_slow_check_fires_before_until_s() -> None:
    """until_s only ends the check late: a slow window before it still exits."""
    from olmoearth_pretrain.train.time_budget import (
        WATCHDOG_EXIT_SLOW,
        ProgressWatchdog,
    )

    clock = [0.0]
    exits: list[int] = []
    wd = ProgressWatchdog(
        min_steps_per_s=7.0,
        after_s=100.0,
        window_s=50.0,
        until_s=300.0,
        rate_every_s=10.0,
        exit_fn=exits.append,
        clock=lambda: clock[0],
    )
    step = 0
    wd.step_started()
    wd.step_finished(step)
    # Fast until t=150, then slow (1 step/s): the window is all slow by t=200 < until_s.
    while clock[0] < 300.0 and not exits:
        clock[0] += 1.0
        for _ in range(10 if clock[0] < 150.0 else 1):
            step += 1
            wd.step_started()
            wd.step_finished(step)
        wd.check()
    assert exits == [WATCHDOG_EXIT_SLOW] and clock[0] < 300.0


def test_callback_warns_when_until_s_never_reached(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An until_s at or before the first possible check is logged (the check is dead)."""
    callback, _ = _callback_with_progress(
        monkeypatch,
        min_steps_per_s=5.0,
        min_steps_per_s_after_s=1800.0,
        min_steps_per_s_until_s=900.0,
    )
    with caplog.at_level("WARNING"):
        callback.pre_train()
    callback.post_train()
    assert "it never fires" in caplog.text


# ------------------------------------------------------------------ hard exit (no GIL)


@pytest.fixture(autouse=True)
def no_leftover_faulthandler_timer() -> Any:
    """No test leaves faulthandler's exit timer armed in the test process."""
    import faulthandler

    yield
    faulthandler.cancel_dump_traceback_later()


class _FaultTimer:
    """Records faulthandler's dump_traceback_later / cancel calls (nothing armed)."""

    def __init__(self) -> None:
        self.arms: list[tuple[float, bool]] = []
        self.cancels = 0

    def arm(
        self, timeout: float, repeat: bool = False, file: Any = None, exit: bool = False
    ) -> None:
        del repeat, file
        self.arms.append((timeout, exit))

    def cancel(self) -> None:
        self.cancels += 1


def test_backstop_rearms_at_most_every_rearm_s() -> None:
    """The first kick arms; kicks within rearm_every_s are free; force re-arms."""
    timer, clock = _FaultTimer(), _Clock()
    backstop = time_budget.HardExitBackstop(
        60.0, rearm_every_s=10.0, clock=clock, arm_fn=timer.arm, cancel_fn=timer.cancel
    )
    assert not backstop.armed
    backstop.kick()
    assert backstop.armed and timer.arms == [(60.0, True)]
    clock.now += 9.0
    backstop.kick()
    assert len(timer.arms) == 1
    clock.now += 1.0
    backstop.kick()
    assert len(timer.arms) == 2
    backstop.kick(force=True)
    assert len(timer.arms) == 3
    backstop.cancel()
    assert not backstop.armed and timer.cancels == 1
    backstop.kick(force=True)  # e.g. an async save's thread, after post_train
    assert len(timer.arms) == 3 and not backstop.armed
    backstop.cancel()
    assert timer.cancels == 1
    with pytest.raises(ValueError):
        time_budget.HardExitBackstop(0.0)
    # A stderr without a file descriptor: logged and off, the step goes on.
    import io

    unarmable = time_budget.HardExitBackstop(60.0, file=io.StringIO())
    unarmable.kick()
    assert not unarmable.armed
    unarmable.kick(force=True)
    assert not unarmable.armed
    with pytest.raises(ValueError):
        time_budget.HardExitBackstop(5.0, rearm_every_s=5.0)


def _callback_with_backstop(
    monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> tuple[TimeBudgetCallback, _FaultTimer]:
    """A callback with the hard exit, faulthandler's timer recorded (never armed)."""
    timer = _FaultTimer()
    monkeypatch.setattr(time_budget.faulthandler, "dump_traceback_later", timer.arm)
    monkeypatch.setattr(
        time_budget.faulthandler, "cancel_dump_traceback_later", timer.cancel
    )
    callback, _ = _callback_with_progress(monkeypatch, **kwargs)
    return callback, timer


def test_callback_backstop_armed_from_the_first_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not during the first step (compile); armed at its end; post_train cancels."""
    callback, timer = _callback_with_backstop(
        monkeypatch, stall_exit_s=900.0, stall_hard_exit_s=1020.0
    )
    callback.pre_train()
    backstop = callback._backstop
    assert backstop is not None and backstop.rearm_every_s == 10.0
    callback.trainer.global_step = 1
    callback.pre_step({})
    assert timer.arms == []  # the first step compiles: not armed
    callback.post_step()
    assert timer.arms == [(1020.0, True)]
    for _ in range(5):
        _step(callback)  # within 10 s: no re-arm
    assert len(timer.arms) == 1
    callback.post_checkpoint_saved("step6")  # a save between steps: re-armed
    assert len(timer.arms) == 2
    callback.post_train()
    assert timer.cancels == 1 and not backstop.armed
    callback.close()
    assert timer.cancels == 1


def test_callback_backstop_covers_the_final_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deadline stop re-arms it for the save (the Python watchdogs stand down)."""
    import time

    callback, timer = _callback_with_backstop(
        monkeypatch, stall_exit_s=0.1, stall_hard_exit_s=60.0
    )
    callback.budget_s = 0.05
    callback.pre_train()
    time.sleep(0.1)
    _step(callback)  # the first step ends past the deadline: armed, then the stop
    dog = callback._progress_watchdog
    assert dog is not None and dog.disarmed and callback.trainer.hard_stop is not None
    assert timer.arms == [(60.0, True), (60.0, True)] and timer.cancels == 0
    callback.post_train()  # the checkpointer's post_train (the save) ran before
    assert timer.cancels == 1


def test_callback_backstop_rearmed_for_the_budget_watchdog_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The budget watchdog's save (the loop hung across the deadline) gets its time."""
    callback, timer = _callback_with_backstop(
        monkeypatch, stall_exit_s=900.0, stall_hard_exit_s=1020.0
    )
    callback.pre_train()
    _step(callback)
    callback.trainer.save_checkpoint = lambda: "step2"
    assert len(timer.arms) == 1
    assert callback._watchdog_save() == "step2"
    assert len(timer.arms) == 2 and callback.trainer.hard_stop is not None


def test_callback_backstop_off_by_default_and_cancelled_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stall_hard_exit_s None: nothing armed; on_error cancels an armed one."""
    callback, timer = _callback_with_backstop(monkeypatch, stall_exit_s=900.0)
    callback.pre_train()
    assert callback._backstop is None
    _step(callback)
    callback.post_train()
    assert timer.arms == [] and timer.cancels == 0

    callback, timer = _callback_with_backstop(monkeypatch, stall_hard_exit_s=100.0)
    callback.pre_train()
    _step(callback)
    callback.on_error(RuntimeError("boom"))
    assert len(timer.arms) == 1 and timer.cancels == 1
    with pytest.raises(ValueError):
        _callback_with_backstop(monkeypatch, stall_hard_exit_s=0.0)[0].pre_train()


def test_callback_backstop_warns_when_not_past_the_stall_exit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A hard exit that could fire before the stall exit is logged."""
    callback, _ = _callback_with_backstop(
        monkeypatch, stall_exit_s=900.0, stall_hard_exit_s=905.0
    )
    with caplog.at_level("WARNING"):
        callback.pre_train()
    callback.close()
    assert "is not past stall_exit_s" in caplog.text


# A child process: the budget callback with the progress watchdog (stall_exit_s=0.3,
# os._exit as in a run), a few steps, then a hang in a C call that holds the GIL (as a
# thread blocked on a wedged GPU driver does), inside a step or in the final save.
_HANG_CHILD = r"""
import ctypes, os, sys, time
from unittest.mock import MagicMock
from olmo_core.train.common import Duration
from olmoearth_pretrain.train.time_budget import TimeBudgetCallback

where, hard = sys.argv[1], sys.argv[2]
os.environ["FR_TEST_JOB_START"] = str(time.time())
callback = TimeBudgetCallback(
    budget_s=0.6 if where in ("final_save", "after_post_train") else 3600.0,
    reserve_s=0.0,
    job_start_env="FR_TEST_JOB_START",
    stall_exit_s=0.3,
    stall_hard_exit_s=None if hard == "off" else float(hard),
)
trainer = MagicMock(global_step=0, callbacks={})
trainer.is_canceled = False
trainer.hard_stop = None
trainer.max_duration = Duration.steps(10**9)
trainer.global_train_tokens_seen = 0
trainer.epoch = 1
callback.trainer = trainer
callback.pre_train()

def step():
    trainer.global_step += 1
    callback.pre_step({})
    callback.post_step()

def hold_the_gil(seconds):
    # PyDLL: the GIL is not released during the call.
    ctypes.PyDLL(None).sleep(seconds)

while not callback._stopped and trainer.global_step < 3:
    step()
    time.sleep(0.25)
if where == "in_step":
    trainer.global_step += 1
    callback.pre_step({})
    print("HANGING", flush=True, file=sys.stderr)
    hold_the_gil(3)
    time.sleep(5)  # the GIL is free again: the progress watchdog's thread can run
elif where in ("final_save", "after_post_train"):
    while not callback._stopped:
        step()
        time.sleep(0.05)
    if where == "final_save":
        print("HANGING", flush=True, file=sys.stderr)
        hold_the_gil(3)
    else:
        callback.post_train()
        print("HANGING", flush=True, file=sys.stderr)
        time.sleep(1.5)  # a slow shutdown after the save: not ended
print("RETURNED", flush=True, file=sys.stderr)
callback.close()
"""


@pytest.mark.parametrize(
    "where,hard,code,lo,hi",
    [
        # Today's failure: the stall exit (0.3 s) cannot run while the GIL is held; it
        # exits only once the C call returns (3 s), so a call that never returns hangs.
        ("in_step", "off", time_budget.WATCHDOG_EXIT_STALL, 2.5, 20.0),
        # The hard exit needs no GIL: exit 1 one second after the last boundary.
        ("in_step", "1.0", 1, 0.5, 2.5),
        # The final save after the deadline stop is covered too.
        ("final_save", "1.0", 1, 0.5, 2.5),
        # post_train cancels it: a slow shutdown after the save is not ended.
        ("after_post_train", "1.0", 0, 1.4, 20.0),
    ],
)
def test_hard_exit_ends_a_process_whose_threads_cannot_run(
    tmp_path: Any, where: str, hard: str, code: int, lo: float, hi: float
) -> None:
    """A child whose main thread holds the GIL in a C call: only the hard exit ends it."""
    import os
    import pathlib
    import subprocess
    import sys
    import time

    if not hasattr(__import__("ctypes"), "PyDLL"):
        pytest.skip("needs ctypes.PyDLL")
    script = tmp_path / "hang_child.py"
    script.write_text(_HANG_CHILD)
    # The child imports this test's copy of the package.
    root = str(pathlib.Path(time_budget.__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1")
    proc = subprocess.Popen(
        [sys.executable, str(script), where, hard],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
        env=env,
        cwd=root,
    )
    assert proc.stderr is not None
    lines = []
    for line in proc.stderr:  # until the hang starts (imports take a while)
        lines.append(line)
        if line.startswith("HANGING"):
            break
    start = time.monotonic()
    _, rest = proc.communicate(timeout=60)
    elapsed = time.monotonic() - start
    err = "".join(lines) + rest
    assert proc.returncode == code, err[-3000:]
    assert lo <= elapsed <= hi, (elapsed, err[-3000:])
    if code == 1:
        # faulthandler's dump: the header, and the main thread in the blocking call.
        assert "Timeout (0:00:01)!" in err
        assert "hold_the_gil" in err
        assert "progress watchdog:" not in err  # its thread never ran
    elif code == time_budget.WATCHDOG_EXIT_STALL:
        assert "progress watchdog: no step boundary" in err
    else:
        assert "RETURNED" in err and "Timeout" not in err
