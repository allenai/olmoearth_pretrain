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
