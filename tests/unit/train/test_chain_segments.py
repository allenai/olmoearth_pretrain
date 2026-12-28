"""Chained training segments: ``TimeBudgetCallback.chain_*`` and the recipes' FR_CHAIN_*.

A chain of segments must follow the LR schedule of one job that trains the chain's total,
at matching training seconds; a resumed segment must continue the step, the optimizer
state, the data position and the schedule; with chaining off nothing may change.
"""

import copy
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from olmo_core.train.callbacks import Callback, CheckpointerCallback
from olmo_core.train.common import Duration
from olmo_core.train.config import LoadStrategy, TrainerConfig

from olmoearth_pretrain.train import time_budget
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from olmoearth_pretrain.train.time_budget import (
    CHAIN_FINISHED_FILE,
    CHAIN_LOG_FILE,
    CHAIN_STATE_FILE,
    TimeBudgetCallback,
    TimeBudgetCosWithWarmup,
    TimeBudgetWSD,
    read_chain_state,
)
from tests.unit.train.test_lean import (  # noqa: F401  (fixtures)
    compact_dir,
    restore_matmul_precision,
)
from tests.unit.train.test_lean_accum import FAST_RECIPE, accum_loader, tiny_module

CHAIN_ENV = (
    "FR_CHAIN_TOTAL_S",
    "FR_CHAIN_SEGMENT_S",
    "FR_CHAIN_RESUME",
    "FR_CHAIN_SAVE_EVERY_S",
    "FR_CHAIN_RUN",
    "FR_BUDGET_S",
    "FR_EMA",
)


@pytest.fixture(autouse=True)
def reset_progress() -> Any:
    """Every test starts and ends at progress 0."""
    time_budget._reset_state()
    yield
    time_budget._reset_state()


@pytest.fixture
def no_chain_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No FR_CHAIN_* (or budget / EMA) variables from the calling shell."""
    for name in CHAIN_ENV:
        monkeypatch.delenv(name, raising=False)


class _Clock:
    """A settable wall clock for ``time_budget`` alone (the rest keeps the real one)."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """``time_budget``'s ``time.time`` (only): a settable clock."""
    import time
    from types import SimpleNamespace

    fake = _Clock(0.0)
    monkeypatch.setattr(
        time_budget,
        "time",
        SimpleNamespace(time=fake, monotonic=time.monotonic, sleep=time.sleep),
    )
    return fake


def _trainer(save_folder: str = "/nonexistent") -> Any:
    """A MagicMock trainer at step 0 whose loop runs."""
    trainer = MagicMock(global_step=0, callbacks={}, save_folder=save_folder)
    trainer.hard_stop = None
    trainer.train_module.student_tail = False
    return trainer


def _run(
    callback: TimeBudgetCallback,
    clock: _Clock,
    trainer: Any,
    scheduler: Any,
    startup_s: float = 0.0,
    step_s: float = 10.0,
    max_steps: int = 10_000,
) -> list[tuple[int, float, float]]:
    """One job: ``pre_train`` at job start, ``startup_s``, then steps of ``step_s``.

    Returns ``(step, progress the step's LR used, LR)`` per step, as the train module's
    ``optim_step`` (between ``pre_step`` and ``post_step``) computes it.
    """
    callback.trainer = trainer
    trainer.hard_stop = None
    callback.pre_train()
    clock.now += startup_s
    out = []
    for _ in range(max_steps):
        clock.now += step_s
        trainer.global_step += 1
        callback.pre_step({})
        progress = time_budget.time_budget_progress()
        out.append(
            (
                trainer.global_step,
                progress,
                scheduler.get_lr(1.0, trainer.global_step, 0),
            )
        )
        callback.post_step()
        if trainer.hard_stop is not None:
            break
    callback.post_train()
    return out


def _segment(
    monkeypatch: pytest.MonkeyPatch, clock: _Clock, job_start: float, **kwargs: Any
) -> TimeBudgetCallback:
    """A chained callback whose job starts at ``job_start`` (no reserve, no watchdog)."""
    clock.now = job_start
    monkeypatch.setenv("FR_TEST_JOB_START", str(job_start))
    return TimeBudgetCallback(
        reserve_s=0.0, job_start_env="FR_TEST_JOB_START", **kwargs
    )


@pytest.mark.parametrize(
    "scheduler",
    [
        TimeBudgetCosWithWarmup(warmup=3, alpha_f=0.1),
        TimeBudgetWSD(warmup=3, decay_fraction=0.5),
    ],
)
def test_two_segments_follow_the_single_run_lr_curve(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, scheduler: Any
) -> None:
    """Segments of 300 + 300 training s give the 600 s run's LR at each training second.

    The single run is one job that trains 600 s (a chain of one segment); each segment
    trains its share, ``chain_segment_s`` = 300 s. The resumed segment's start-up (here
    77 s plus its first step) is not training time. The LR a
    step uses depends on the training seconds done before it, so each (done, LR) pair of
    the chain is one of the single run's; the chain's first resumed step repeats the
    previous step's done value (its own first step is not counted), so it has one step
    more.
    """
    single = _run(
        _segment(monkeypatch, clock, 1000.0, budget_s=10_000.0, chain_total_s=600.0),
        clock,
        _trainer(),
        scheduler,
    )
    time_budget._reset_state()
    first = _segment(
        monkeypatch,
        clock,
        1000.0,
        budget_s=10_000.0,
        chain_total_s=600.0,
        chain_segment_s=300.0,
    )
    trainer = _trainer()
    chain = _run(first, clock, trainer, scheduler)
    state = first.state_dict()
    assert state["chain"]["done_s"] == pytest.approx(300.0)
    assert not state["chain"]["finished"]
    # A new process: fresh module state, the trainer's step restored from the checkpoint.
    time_budget._reset_state()
    second = _segment(
        monkeypatch,
        clock,
        50_000.0,
        budget_s=10_000.0,
        chain_total_s=600.0,
        chain_segment_s=300.0,
    )
    second.load_state_dict(copy.deepcopy(state))
    resumed = _run(second, clock, trainer, scheduler, startup_s=77.0)
    assert resumed[0][0] == chain[-1][0] + 1  # the step continues
    assert resumed[0][1] == pytest.approx(chain[-1][1] + 10.0 / 600.0)
    chain += resumed

    def by_done(rows: list[tuple[int, float, float]]) -> dict[float, float]:
        return {round(p * 600.0, 6): lr for _, p, lr in rows}

    single_lr, chain_lr = by_done(single), by_done(chain)
    assert set(chain_lr) == set(single_lr)
    for done, lr in chain_lr.items():
        assert lr == pytest.approx(single_lr[done], abs=1e-12), done
    assert len(chain) == len(single) + 1
    end = second.state_dict()["chain"]
    assert end["finished"] and end["done_s"] == pytest.approx(600.0)
    assert end["segment"] == 2
    assert [s["segment"] for s in end["segments"]] == [1, 2]
    assert end["segments"][1]["startup_s"] == pytest.approx(87.0)
    assert end["segments"][1]["start_step"] == chain[len(chain) - len(resumed) - 1][0]


def test_chain_restores_the_warmup_end(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cosine starts where warmup ended; a resumed segment keeps that point."""
    scheduler = TimeBudgetCosWithWarmup(warmup=5, alpha_f=0.0)
    first = _segment(monkeypatch, clock, 0.0, budget_s=110.0, chain_total_s=200.0)
    trainer = _trainer()
    _run(first, clock, trainer, scheduler)
    p0 = time_budget._STATE["warmup_end_progress"]
    assert p0 == pytest.approx(30.0 / 200.0)
    state = first.state_dict()
    assert state["chain"]["warmup_end_progress"] == p0
    time_budget._reset_state()
    second = _segment(monkeypatch, clock, 9000.0, budget_s=1000.0, chain_total_s=200.0)
    second.load_state_dict(state)
    rows = _run(second, clock, trainer, scheduler)
    assert time_budget._STATE["warmup_end_progress"] == p0
    # The last step's LR: the cosine from p0 at 190 of 200 training s.
    frac = (190.0 / 200.0 - p0) / (1.0 - p0)
    assert rows[-1][2] == pytest.approx(0.5 * (1.0 + math.cos(math.pi * frac)))


def test_segment_stops_at_its_deadline_share_or_the_run_end(
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A segment stops at the earliest of its deadline, its share and the run's end.

    A run end within the tolerance past the segment's stop is trained to.
    """
    scheduler = TimeBudgetCosWithWarmup(warmup=0)
    # Deadline at 210 (job start 0), first step ends at 10: 200 s of the 500 s total.
    cb = _segment(monkeypatch, clock, 0.0, budget_s=210.0, chain_total_s=500.0)
    rows = _run(cb, clock, _trainer(), scheduler)
    assert clock.now == pytest.approx(210.0) and len(rows) == 21
    assert cb._chain_done == pytest.approx(200.0)
    # The total ends 20 s after the deadline (tolerance 30 s): trained to the end.
    cb = _segment(monkeypatch, clock, 0.0, budget_s=210.0, chain_total_s=220.0)
    _run(cb, clock, _trainer(), scheduler)
    assert clock.now == pytest.approx(230.0)
    assert cb.state_dict()["chain"]["finished"]
    # The total ends before the deadline: stop there, finished.
    cb = _segment(monkeypatch, clock, 0.0, budget_s=1000.0, chain_total_s=100.0)
    _run(cb, clock, _trainer(), scheduler)
    assert clock.now == pytest.approx(110.0)
    assert cb.state_dict()["chain"]["finished"]
    # The share first (start-up 55 s + the first step: 145 s to the deadline).
    cb = _segment(
        monkeypatch,
        clock,
        0.0,
        budget_s=210.0,
        chain_total_s=500.0,
        chain_segment_s=120.0,
    )
    _run(cb, clock, _trainer(), scheduler, startup_s=55.0)
    assert clock.now == pytest.approx(185.0) and cb._chain_done == pytest.approx(120.0)
    # The deadline before the share's end (a slow start-up): the deadline.
    cb = _segment(
        monkeypatch,
        clock,
        0.0,
        budget_s=210.0,
        chain_total_s=500.0,
        chain_segment_s=180.0,
    )
    _run(cb, clock, _trainer(), scheduler, startup_s=55.0)
    # (the first step past the deadline at 210: steps end at 65, 75, ... 215)
    assert clock.now == pytest.approx(215.0) and cb._chain_done == pytest.approx(150.0)
    # The run ends 20 s after the share: trained to the end.
    cb = _segment(
        monkeypatch,
        clock,
        0.0,
        budget_s=1000.0,
        chain_total_s=140.0,
        chain_segment_s=120.0,
    )
    _run(cb, clock, _trainer(), scheduler)
    assert cb._chain_done == pytest.approx(140.0)
    assert cb.state_dict()["chain"]["finished"]


def test_chain_refuses_bad_starts(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume without a chain checkpoint, a step without chain state, a finished run."""
    cb = _segment(monkeypatch, clock, 0.0, budget_s=100.0, chain_total_s=50.0)
    cb.chain_resume = True
    cb.trainer = _trainer()
    with pytest.raises(RuntimeError, match="resume"):
        cb.pre_train()
    cb = _segment(monkeypatch, clock, 0.0, budget_s=100.0, chain_total_s=50.0)
    cb.trainer = _trainer()
    cb.trainer.global_step = 7
    with pytest.raises(RuntimeError, match="no chain state"):
        cb.pre_train()
    cb = _segment(monkeypatch, clock, 0.0, budget_s=100.0, chain_total_s=50.0)
    cb.load_state_dict(
        {"chain": {"done_s": 40.0, "total_s": 50.0, "segment": 1, "segments": []}}
    )
    cb.trainer = _trainer()
    cb.trainer.global_step = 7
    with pytest.raises(RuntimeError, match="already finished"):
        cb.pre_train()
    cb = _segment(
        monkeypatch, clock, 0.0, budget_s=100.0, chain_total_s=50.0, student_tail_s=60.0
    )
    cb.trainer = _trainer()
    with pytest.raises(ValueError, match="student_tail_s"):
        cb.pre_train()
    cb = _segment(
        monkeypatch,
        clock,
        0.0,
        budget_s=100.0,
        chain_total_s=50.0,
        watchdog_grace_s=20.0,
    )
    cb.trainer = _trainer()
    with pytest.raises(ValueError, match="tolerance"):
        cb.pre_train()


def test_student_tail_spans_the_chain(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tail is the last student_tail_s of the total; a later segment starts in it."""
    scheduler = TimeBudgetCosWithWarmup(warmup=0)
    trainer = _trainer()
    started: list[int] = []

    def start() -> None:
        started.append(trainer.global_step)
        trainer.train_module.student_tail = True

    trainer.train_module.start_student_tail = start
    # Total 300 s, tail 100 s: the main schedule ends at 200 training s; segment 1 trains
    # 150 s, segment 2 reaches 200 s after 50 s.
    first = _segment(
        monkeypatch,
        clock,
        0.0,
        budget_s=160.0,
        chain_total_s=300.0,
        student_tail_s=100.0,
    )
    rows = _run(first, clock, trainer, scheduler)
    assert started == [] and rows[-1][1] == pytest.approx(140.0 / 200.0)
    state = first.state_dict()
    second = _segment(
        monkeypatch,
        clock,
        5000.0,
        budget_s=1000.0,
        chain_total_s=300.0,
        student_tail_s=100.0,
    )
    second.load_state_dict(state)
    _run(second, clock, trainer, scheduler)
    assert started == [rows[-1][0] + 6]  # 50 s after the resumed first step
    # A segment that resumes inside the tail starts it before its first step.
    trainer.train_module.student_tail = False
    started.clear()
    third = _segment(
        monkeypatch,
        clock,
        9000.0,
        budget_s=1000.0,
        chain_total_s=500.0,
        student_tail_s=100.0,
    )
    third.load_state_dict(second.state_dict())  # 300 of now 500 s: tail from 400
    third.trainer = trainer
    third.pre_train()
    assert started == []
    fourth = _segment(
        monkeypatch,
        clock,
        9000.0,
        budget_s=1000.0,
        chain_total_s=350.0,
        student_tail_s=100.0,
    )
    fourth.load_state_dict(second.state_dict())  # 300 of 350 s: inside the tail
    fourth.trainer = trainer
    fourth.pre_train()
    assert started == [trainer.global_step]


def test_chain_state_files(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """chain.json / chain_log.jsonl after each save, chain_finished at the run's end.

    An async save ends steps later: the files hold the state of the saved step.
    """
    trainer = _trainer(str(tmp_path))
    cb = _segment(monkeypatch, clock, 0.0, budget_s=1000.0, chain_total_s=100.0)
    cb.trainer = trainer
    cb.pre_train()
    for _ in range(4):
        clock.now += 10.0
        trainer.global_step += 1
        cb.post_step()
    saved = cb.state_dict()  # the save of step 4 starts (30 training s done) ...
    for _ in range(3):
        clock.now += 10.0
        trainer.global_step += 1
        cb.post_step()
    cb.post_checkpoint_saved(str(tmp_path / "step4"))  # ... and ends at step 7
    state = read_chain_state(str(tmp_path))
    assert state is not None
    assert state["step"] == 4 and state["done_s"] == pytest.approx(30.0)
    assert state == {
        **saved["chain"],
        **{k: state[k] for k in ("checkpoint", "saved_at")},
    }
    assert not (tmp_path / CHAIN_FINISHED_FILE).exists()
    while trainer.hard_stop is None:
        clock.now += 10.0
        trainer.global_step += 1
        cb.post_step()
    cb.state_dict()
    cb.post_checkpoint_saved(str(tmp_path / f"step{trainer.global_step}"))
    state = read_chain_state(str(tmp_path))
    assert state is not None and state["finished"]
    assert json.loads((tmp_path / CHAIN_FINISHED_FILE).read_text()) == state
    lines = (tmp_path / CHAIN_LOG_FILE).read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [4, trainer.global_step]
    assert (tmp_path / CHAIN_STATE_FILE).exists()


def test_chain_state_files_only_on_rank_0(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Other ranks write nothing, and drop each saved step's snapshot too."""
    monkeypatch.setattr(time_budget, "get_rank", lambda: 1)
    trainer = _trainer(str(tmp_path))
    cb = _segment(monkeypatch, clock, 0.0, budget_s=1000.0, chain_total_s=100.0)
    cb.trainer = trainer
    cb.pre_train()
    for _ in range(3):
        clock.now += 10.0
        trainer.global_step += 1
        cb.post_step()
        cb.state_dict()
        cb.post_checkpoint_saved(str(tmp_path / f"step{trainer.global_step}"))
    assert cb._chain_snapshots == {}
    assert list(tmp_path.iterdir()) == []


def test_chain_safety_checkpoints(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """chain_save_every_s: an ephemeral save each interval; only the newest is kept."""
    ckpt = CheckpointerCallback(save_interval=10**8, ephemeral_save_interval=None)
    paths: list[str] = []

    def save(save_async: Any = None, ephemeral: bool = False) -> str:
        assert ephemeral
        paths.append(f"step{trainer.global_step}")
        return paths[-1]

    ckpt._save_checkpoint = save  # type: ignore[method-assign]
    trainer = _trainer()
    trainer.callbacks = {"checkpointer": ckpt}
    cb = _segment(
        monkeypatch,
        clock,
        0.0,
        budget_s=1000.0,
        chain_total_s=200.0,
        chain_save_every_s=50.0,
    )
    _run(cb, clock, trainer, TimeBudgetCosWithWarmup(warmup=0))
    # First step at 10 s; saves at 60, 110, 160 (steps 6, 11, 16); the end at 210.
    assert paths == ["step6", "step11", "step16"]
    assert ckpt._ephemeral_checkpoints == ["step16"]
    assert ckpt._checkpoints_to_remove == ["step6", "step11"]


def test_off_by_default_is_unchanged(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """chain_total_s None: no state, no chain metrics, the single-job progress."""
    clock.now = 1000.0
    monkeypatch.setenv("FR_TEST_JOB_START", "1000")
    cb = TimeBudgetCallback(
        budget_s=1100.0, reserve_s=100.0, job_start_env="FR_TEST_JOB_START"
    )
    assert cb.chain_total_s is None and not cb.chain_resume
    trainer = _trainer()
    cb.trainer = trainer
    cb.pre_train()
    clock.now = 1050.0
    trainer.global_step = 1
    cb.post_step()  # t0 = 1050; span = 2000 - 1050
    for now in (1100.0, 1525.0, 1999.0):
        clock.now = now
        trainer.global_step += 1
        cb.post_step()
        assert time_budget.time_budget_progress() == (now - 1050.0) / (2000.0 - 1050.0)
    assert trainer.hard_stop is None
    clock.now = 2000.0
    cb.post_step()
    assert trainer.hard_stop is not None
    assert cb.state_dict() == {}
    names = {c.args[0] for c in trainer.record_metric.call_args_list}
    assert names == {"time_budget/progress", "time_budget/elapsed_h"}
    # A chained checkpoint loaded without chaining: ignored (a warning).
    cb.load_state_dict({"chain": {"done_s": 1.0, "total_s": 2.0}})
    assert cb.state_dict() == {}


# ------------------------------------------------------------------ recipe options


def _rc() -> Any:
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    return rc


@pytest.mark.usefixtures("no_chain_env")
def test_recipe_chain_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_CHAIN_* parsing: off by default, values, refusals."""
    rc = _rc()
    assert rc.chain_options() == {}
    monkeypatch.setenv("FR_CHAIN_TOTAL_S", "0")
    assert rc.chain_options() == {}
    monkeypatch.setenv("FR_CHAIN_RESUME", "1")
    with pytest.raises(ValueError, match="need FR_CHAIN_TOTAL_S"):
        rc.chain_options()
    monkeypatch.setenv("FR_CHAIN_TOTAL_S", "104400")
    assert rc.chain_options() == {
        "total_s": 104400.0,
        "segment_s": None,
        "budget_s": float(rc.DEFAULT_BUDGET_S),
        "resume": True,
        "save_every_s": None,
        "run": None,
    }
    monkeypatch.setenv("FR_CHAIN_SEGMENT_S", "25200")
    monkeypatch.setenv("FR_CHAIN_SAVE_EVERY_S", "3600")
    monkeypatch.setenv("FR_CHAIN_RUN", "fr_x29h")
    options = rc.chain_options()
    assert options["segment_s"] == 25200.0 and options["save_every_s"] == 3600.0
    assert options["budget_s"] == 25200.0 + rc.RESERVE_S + rc.CHAIN_STARTUP_ALLOWANCE_S
    assert options["run"] == "fr_x29h"
    monkeypatch.setenv("FR_BUDGET_S", "28000")
    assert rc.chain_options()["budget_s"] == 28000.0
    for name, bad in (
        ("FR_CHAIN_SEGMENT_S", "-5"),
        ("FR_BUDGET_S", "100"),  # not above the reserve
        ("FR_CHAIN_TOTAL_S", "-1"),
        ("FR_CHAIN_RESUME", "2"),
        ("FR_CHAIN_RUN", "a/b"),
    ):
        with monkeypatch.context() as m:
            m.setenv(name, bad)
            with pytest.raises(ValueError):
                rc.chain_options()


@pytest.mark.usefixtures("no_chain_env")
def test_recipe_trainer_unchanged_without_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No FR_CHAIN_*: the budget callback, load strategy and save folder as before."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    rc = _rc()
    for name in ("FR_BUDGET_WATCHDOG", "FR_STALL_EXIT_S", "FR_MIN_SPS"):
        monkeypatch.delenv(name, raising=False)
    common = lean_bench.common_components("t")
    config = lc.build_trainer_config(common, "scripts/fast_recipe/lean_v13_small.py")
    assert config.callbacks["time_budget"] == TimeBudgetCallback(
        budget_s=rc.DEFAULT_BUDGET_S,
        reserve_s=rc.RESERVE_S,
        student_tail_s=0.0,
        watchdog_grace_s=rc.WATCHDOG_GRACE_S,
        watchdog_lock_timeout_s=rc.WATCHDOG_LOCK_TIMEOUT_S,
        watchdog_save_timeout_s=rc.RESERVE_S
        - rc.WATCHDOG_GRACE_S
        - rc.WATCHDOG_LOCK_TIMEOUT_S,
    )
    assert config.load_strategy == LoadStrategy.if_available
    assert config.save_folder == common.save_folder
    assert config.callbacks["wandb"].restart_on_same_run

    monkeypatch.setenv("FR_CHAIN_TOTAL_S", "104400")
    monkeypatch.setenv("FR_CHAIN_SEGMENT_S", "25200")
    monkeypatch.setenv("FR_CHAIN_RESUME", "1")
    monkeypatch.setenv("FR_CHAIN_RUN", "fr_x29h")
    chained = lc.build_trainer_config(common, "scripts/fast_recipe/lean_v13_small.py")
    callback = chained.callbacks["time_budget"]
    assert callback == dataclasses.replace(
        config.callbacks["time_budget"],
        budget_s=25200.0 + rc.RESERVE_S + rc.CHAIN_STARTUP_ALLOWANCE_S,
        chain_total_s=104400.0,
        chain_segment_s=25200.0,
        chain_resume=True,
    )
    assert chained.load_strategy == LoadStrategy.always
    # A W&B run per segment (resuming one across Beaker jobs fails on its config).
    assert not chained.callbacks["wandb"].restart_on_same_run
    assert chained.save_folder == str(Path(common.save_folder).parent / "fr_x29h")
    monkeypatch.setenv("FR_EMA", "0.999")
    with pytest.raises(ValueError, match="FR_EMA"):
        lc.build_trainer_config(common, "scripts/fast_recipe/lean_v13_small.py")


# ------------------------------------------------------------------ a real Trainer


class _Tick(Callback):
    """Advances the fake clock by ``step_s`` per step; records what each step used."""

    priority = 100  # before the budget callback

    def __init__(self, clock: _Clock, step_s: float = 10.0) -> None:
        self.clock = clock
        self.step_s = step_s
        self.rows: list[dict[str, Any]] = []
        self.loaded_optim: dict[str, Any] | None = None

    def pre_train(self) -> None:
        # The trainer has loaded the checkpoint (if any) before pre_train.
        self.loaded_optim = copy.deepcopy(
            self.trainer.train_module.optimizer.state_dict()
        )

    def pre_step(self, batch: Any) -> None:
        self.clock.now += self.step_s
        tensors = batch[1].tensors()
        self._batch = float(sum(t.double().sum() for t in tensors.values()))

    def post_train_batch(self) -> None:
        optim = self.trainer.train_module.optimizer
        self.rows.append(
            {
                "step": self.trainer.global_step,
                "progress": time_budget.time_budget_progress(),
                "lrs": [float(g["lr"]) for g in optim.param_groups],
                "batch": self._batch,
            }
        )


def _fit_segment(
    root: Path,
    save_folder: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    job_start: float,
    segment_s: float | None,
    total_s: float,
    resume: bool = False,
    save_every_s: float | None = None,
    extra_callbacks: dict[str, Callback] | None = None,
) -> tuple[Any, _Tick]:
    """One job of a tiny lean model on CPU under a real olmo-core Trainer."""
    clock.now = job_start
    monkeypatch.setenv("FR_TEST_JOB_START", str(job_start))
    time_budget._reset_state()
    loader = accum_loader(root, [LeanBucket(2, 2, 4, 1)], 4, 1)
    module = tiny_module(loader, 4)
    module.scheduler = TimeBudgetCosWithWarmup(warmup=2, alpha_f=0.1)
    tick = _Tick(clock)
    trainer = TrainerConfig(
        save_folder=str(save_folder),
        work_dir=str(save_folder.parent / "work"),
        device="cpu",
        load_strategy=LoadStrategy.always if resume else LoadStrategy.if_available,
        max_duration=Duration.steps(10**6),
        metrics_collect_interval=1,
        cancel_check_interval=10**6,
        callbacks={
            "tick": tick,
            "time_budget": TimeBudgetCallback(
                budget_s=10_000.0,
                reserve_s=0.0,
                job_start_env="FR_TEST_JOB_START",
                chain_total_s=total_s,
                chain_segment_s=segment_s,
                chain_resume=resume,
                chain_save_every_s=save_every_s,
            ),
            "checkpointer": CheckpointerCallback(
                save_interval=10**8, ephemeral_save_interval=None, save_async=False
            ),
            **(extra_callbacks or {}),
        },
    ).build(module, loader)
    trainer.fit()
    return trainer, tick


@pytest.mark.usefixtures("restore_matmul_precision")
def test_real_trainer_resumes_a_chain(
    clock: _Clock,
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two segments under olmo-core's Trainer and checkpointer vs one job (CPU, Muon).

    The resumed segment continues the step, the data position (the same batch at each
    step), the optimizer state (Muon momentum, AdamW moments, exactly) and the LR
    schedule at the training seconds done; the state files mark only the end finished.
    """
    _, single = _fit_segment(
        compact_dir, tmp_path / "single", clock, monkeypatch, 1000.0, None, 80.0
    )
    folder = tmp_path / "chain"
    first_trainer, first = _fit_segment(
        compact_dir, folder, clock, monkeypatch, 1000.0, 40.0, 80.0
    )
    state = read_chain_state(str(folder))
    assert state is not None and not state["finished"]
    assert (
        state["done_s"] == pytest.approx(40.0)
        and state["step"] == first.rows[-1]["step"]
    )
    assert not (folder / CHAIN_FINISHED_FILE).exists()
    end_optim = copy.deepcopy(first_trainer.train_module.optimizer.state_dict())

    second_trainer, second = _fit_segment(
        compact_dir, folder, clock, monkeypatch, 90_000.0, 40.0, 80.0, resume=True
    )
    # The optimizer state as segment 1 saved it.
    assert second.loaded_optim is not None
    assert end_optim["state"]
    for index, value in end_optim["state"].items():
        for name, tensor in value.items():
            loaded = second.loaded_optim["state"][index][name]
            assert torch.equal(torch.as_tensor(loaded), torch.as_tensor(tensor)), name
    rows = first.rows + second.rows
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
    by_step = {r["step"]: r for r in single.rows}
    for r in rows:
        if r["step"] in by_step:
            assert r["batch"] == by_step[r["step"]]["batch"], r["step"]

    def at(row: dict[str, Any]) -> tuple[float, int]:
        # The warmup's 2 steps go by step (both at 0 s done), the rest by time.
        return round(row["progress"] * 80.0, 6), min(row["step"], 3)

    single_lr = {at(r): r["lrs"] for r in single.rows}
    for r in rows:
        assert r["lrs"] == pytest.approx(single_lr[at(r)], rel=1e-12), r["step"]
    assert len(rows) == len(single.rows) + 1
    state = read_chain_state(str(folder))
    assert state is not None and state["finished"] and state["segment"] == 2
    assert (folder / CHAIN_FINISHED_FILE).exists()
    assert second_trainer.global_step == rows[-1]["step"]
    steps = sorted(int(p.name[4:]) for p in folder.glob("step*"))
    assert steps == [0, first.rows[-1]["step"], rows[-1]["step"]]


class _Crash(Callback):
    """Fails the job after step ``step``, as a node failure would.

    Keeps the optimizer state after step ``keep_step`` (after the budget callback's
    ``post_step`` and its saves).
    """

    priority = -10  # after the budget callback

    def __init__(self, step: int, keep_step: int) -> None:
        self.crash_step = step
        self.keep_step = keep_step
        self.kept: dict[str, Any] | None = None

    def post_step(self) -> None:
        if self.trainer.global_step == self.keep_step:
            self.kept = copy.deepcopy(self.trainer.train_module.optimizer.state_dict())
        if self.trainer.global_step == self.crash_step:
            raise RuntimeError("simulated node failure")


@pytest.mark.usefixtures("restore_matmul_precision")
def test_real_trainer_resumes_a_crashed_segment_from_its_safety_checkpoint(
    clock: _Clock,
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A segment that dies mid-way is rerun from its latest safety checkpoint.

    The rerun loads that checkpoint's step, optimizer state, data position and training
    seconds (the seconds trained after it are not counted twice), follows the single
    job's LR curve, and only its end is marked finished (once).
    """
    _, single = _fit_segment(
        compact_dir, tmp_path / "single", clock, monkeypatch, 1000.0, None, 120.0
    )
    folder = tmp_path / "chain"
    # Safety saves every 30 training s: steps 4 (30 s), 7 (60 s); dies after step 9.
    crash = _Crash(step=9, keep_step=7)
    with pytest.raises(RuntimeError, match="simulated node failure"):
        _fit_segment(
            compact_dir,
            folder,
            clock,
            monkeypatch,
            1000.0,
            None,
            120.0,
            save_every_s=30.0,
            extra_callbacks={"crash": crash},
        )
    state = read_chain_state(str(folder))
    assert state is not None and state["step"] == 7 and not state["finished"]
    assert state["done_s"] == pytest.approx(60.0)
    second_trainer, second = _fit_segment(
        compact_dir,
        folder,
        clock,
        monkeypatch,
        90_000.0,
        None,
        120.0,
        resume=True,
        save_every_s=30.0,
    )
    assert second.rows[0]["step"] == 8
    assert crash.kept is not None and crash.kept["state"]
    for index, value in crash.kept["state"].items():
        for name, tensor in value.items():
            loaded = second.loaded_optim["state"][index][name]  # type: ignore[index]
            assert torch.equal(torch.as_tensor(loaded), torch.as_tensor(tensor)), name
    by_step = {r["step"]: r for r in single.rows}
    for r in second.rows:
        if r["step"] in by_step:
            assert r["batch"] == by_step[r["step"]]["batch"], r["step"]

    def at(row: dict[str, Any]) -> tuple[float, int]:
        return round(row["progress"] * 120.0, 6), min(row["step"], 3)

    single_lr = {at(r): r["lrs"] for r in single.rows}
    for r in second.rows:
        assert r["lrs"] == pytest.approx(single_lr[at(r)], rel=1e-12), r["step"]
    # 60 s done at step 7; the rerun's first step (8) is not counted: 60 more s to 14.
    assert second_trainer.global_step == 14
    end = read_chain_state(str(folder))
    assert end is not None and end["finished"] and end["done_s"] == pytest.approx(120.0)
    assert end["segment"] == 2 and [s["segment"] for s in end["segments"]] == [1, 2]
    assert end["segments"][0]["end_step"] == 7
    # The rerun's safety save at 90 s (step 11) would be within the 30 s tolerance of
    # the run's end: skipped, so only the end is finished (and writes chain_finished).
    log = [json.loads(x) for x in (folder / CHAIN_LOG_FILE).read_text().splitlines()]
    assert [x["step"] for x in log] == [0, 4, 7, 14]
    assert [x["finished"] for x in log] == [False, False, False, True]
    assert (folder / CHAIN_FINISHED_FILE).exists()


def test_no_safety_checkpoint_within_the_tolerance_of_the_stop(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A safety save due within chain_finish_tolerance_s of the stop is skipped."""
    ckpt = CheckpointerCallback(save_interval=10**8, ephemeral_save_interval=None)
    paths: list[str] = []

    def save(save_async: Any = None, ephemeral: bool = False) -> str:
        paths.append(f"step{trainer.global_step}")
        return paths[-1]

    ckpt._save_checkpoint = save  # type: ignore[method-assign]
    trainer = _trainer()
    trainer.callbacks = {"checkpointer": ckpt}
    # First step at 10 s, the run's end at 180: saves due at 60, 110 and 160, the last
    # 20 s before the end (tolerance 30 s).
    cb = _segment(
        monkeypatch,
        clock,
        0.0,
        budget_s=1000.0,
        chain_total_s=170.0,
        chain_save_every_s=50.0,
    )
    _run(cb, clock, trainer, TimeBudgetCosWithWarmup(warmup=0))
    assert paths == ["step6", "step11"]
    assert cb.state_dict()["chain"]["finished"] and trainer.global_step == 18
