"""The student's own LR (``student_lr_mult``) and the student tail (``student_tail_s``).

``FR_STUDENT_LR_MULT`` puts the detached student (the pooler's student and the
distillation back-projections) into its own AdamW group at ``m`` x the LR;
``FR_STUDENT_TAIL_S`` trains only that group during the last seconds of the budget.
"""

import copy
import math
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from olmo_core.distributed.checkpoint import (
    load_model_and_optim_state,
    save_state_dict,
)
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.optim import AdamWConfig
from torch import nn

from olmoearth_pretrain.train import time_budget
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from olmoearth_pretrain.train.muon import (
    MuonAdamW,
    MuonAdamWConfig,
    student_param_names,
)
from olmoearth_pretrain.train.time_budget import (
    TimeBudgetCallback,
    TimeBudgetCosWithWarmup,
)
from tests.unit.train.test_lean import (  # noqa: F401  (fixtures)
    compact_dir,
    restore_matmul_precision,
)
from tests.unit.train.test_lean_accum import accum_loader, tiny_module
from tests.unit.train.test_muon import _tiny_v13_model, _train_module

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
STUDENT_PREFIXES = (
    "encoder.attention_pooler.student.",
    "location_token_distillation_head.",
)
ENV = ("FR_OPTIM", "FR_MUON_LR", "FR_STUDENT_LR_MULT", "FR_STUDENT_TAIL_S")


@pytest.fixture(autouse=True)
def reset_progress() -> Any:
    """Every test starts and ends at time-budget progress 0."""
    time_budget._reset_state()
    yield
    time_budget._reset_state()


@pytest.fixture
def no_student_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No FR_* optimizer / student variables from the calling shell."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def _recipe_common() -> Any:
    sys.path.insert(0, str(FAST_RECIPE))
    import recipe_common as rc

    return rc


def _names(model: nn.Module, group: dict[str, Any]) -> list[str]:
    names = {id(p): n for n, p in model.named_parameters()}
    return [names[id(p)] for p in group["params"]]


def _random_grads(model: nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn(p.shape, generator=g) * 1e-2


def _snapshot(model: nn.Module, optim: torch.optim.Optimizer) -> dict[str, Any]:
    return {
        n: (
            p.detach().clone(),
            {k: v.clone() for k, v in optim.state[p].items() if torch.is_tensor(v)},
        )
        for n, p in model.named_parameters()
        if p.requires_grad
    }


# ------------------------------------------------------------------ defaults


@pytest.mark.usefixtures("restore_matmul_precision", "no_student_env")
def test_default_off_is_unchanged() -> None:
    """No FR_STUDENT_*: the same optimizer configs, groups and budget callback as before."""
    rc = _recipe_common()
    adamw = AdamWConfig(lr=2e-4, weight_decay=0.02, fused=True)
    assert rc.optim_config(adamw) is adamw
    assert rc.student_lr_mult() is None and rc.student_tail_s() == 0.0
    muon = rc.optim_config(adamw, "muon")
    assert muon == MuonAdamWConfig.from_adamw(adamw)
    assert muon.student_lr_mult is None
    model = _tiny_v13_model()
    groups = MuonAdamWConfig.from_adamw(adamw).build_groups(model)
    assert [g["use_muon"] for g in groups] == [False, True]
    assert not any("student" in g or "lr" in g for g in groups)
    assert TimeBudgetCallback().student_tail_s == 0.0


# ------------------------------------------------------------------ student LR


@pytest.mark.usefixtures("restore_matmul_precision")
@pytest.mark.parametrize("muon", [True, False])
def test_student_group_lr_is_mult_times_base(muon: bool) -> None:
    """The student (and only it) in a last group at 5x the LR, on every schedule step."""
    model = _tiny_v13_model()
    config = MuonAdamWConfig.from_adamw(
        AdamWConfig(lr=1e-4, weight_decay=0.02, fused=False),
        student_lr_mult=5.0,
        muon_params=None if muon else [],
    )
    optim = config.build(model)
    student = optim.param_groups[-1]
    assert student["student"] and not student["use_muon"]
    assert [g["use_muon"] for g in optim.param_groups] == (
        [False, True, False] if muon else [False, False]
    )
    student_names = _names(model, student)
    assert sorted(student_names) == sorted(student_param_names(model))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert sorted(student_names) == sorted(
        n for n in trainable if n.startswith(STUDENT_PREFIXES)
    )
    # Both modules present: the Linear + LayerNorm, and both prefix back-projections.
    assert any(n.startswith(STUDENT_PREFIXES[0]) for n in student_names)
    assert any(n.startswith(STUDENT_PREFIXES[1]) for n in student_names)
    others = [n for g in optim.param_groups[:-1] for n in _names(model, g)]
    assert sorted(others + student_names) == sorted(trainable)
    assert student["lr"] == student["initial_lr"] == pytest.approx(5e-4)
    assert optim.param_groups[0]["lr"] == 1e-4

    # The wall-clock cosine scales every group from its own peak: student = 5 x base.
    tm = _train_module(model, optim)
    tm.scheduler = TimeBudgetCosWithWarmup(warmup=10, alpha_f=0.0)
    for step, progress in [(5, 0.0), (20, 0.3), (40, 0.9)]:
        tm._trainer.global_step = step
        time_budget._STATE["progress"] = progress
        _random_grads(model, step)
        tm.optim_step()
        lrs = [g["lr"] for g in optim.param_groups]
        assert lrs[-1] == pytest.approx(5 * lrs[0]) and lrs[0] > 0
        assert lrs[0] == pytest.approx(tm.scheduler.get_lr(1e-4, step, 0))


@pytest.mark.usefixtures("restore_matmul_precision", "no_student_env")
def test_recipe_student_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_STUDENT_LR_MULT / FR_STUDENT_TAIL_S set the student group (AdamW or Muon)."""
    rc = _recipe_common()
    adamw = AdamWConfig(lr=2e-4, weight_decay=0.02, fused=True)
    monkeypatch.setenv("FR_STUDENT_LR_MULT", "5")
    config = rc.optim_config(copy.deepcopy(adamw))
    assert isinstance(config, MuonAdamWConfig)
    assert config.muon_params == [] and config.student_lr_mult == 5.0
    for field in ("lr", "betas", "eps", "weight_decay", "fused"):
        assert getattr(config, field) == getattr(adamw, field)
    monkeypatch.setenv("FR_OPTIM", "muon")
    config = rc.optim_config(copy.deepcopy(adamw))
    assert config.muon_params is None and config.student_lr_mult == 5.0
    # A CLI LR override (applied after the recipe builds the config) carries over.
    config.lr = 3e-4
    optim = config.build(_tiny_v13_model())
    assert optim.param_groups[-1]["lr"] == pytest.approx(1.5e-3)
    assert optim.param_groups[0]["lr"] == optim.param_groups[1]["lr"] == 3e-4
    # The tail alone: a student group at 1x.
    monkeypatch.delenv("FR_STUDENT_LR_MULT")
    monkeypatch.setenv("FR_STUDENT_TAIL_S", "300")
    assert rc.student_tail_s() == 300.0
    assert rc.optim_config(copy.deepcopy(adamw)).student_lr_mult == 1.0
    monkeypatch.setenv("FR_STUDENT_LR_MULT", "0")
    with pytest.raises(ValueError):
        rc.optim_config(copy.deepcopy(adamw))


# ------------------------------------------------------------------ tail


class _TailModule:
    """The train-module side of the student tail, recorded."""

    def __init__(self, fail: bool = False) -> None:
        self.student_tail = False
        self.started = 0
        self.fail = fail

    def student_tail_params(self) -> list[Any]:
        if self.fail:
            raise OLMoConfigurationError("no student group")
        return []

    def start_student_tail(self) -> None:
        self.student_tail = True
        self.started += 1


def test_callback_ends_main_schedule_at_tail_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Progress 1 (LR 0) at deadline - tail; the tail starts once; stop at the deadline."""
    clock = {"now": 1000.0}
    monkeypatch.setattr(time_budget.time, "time", lambda: clock["now"])
    monkeypatch.setenv("FR_TEST_JOB_START", "1000")
    callback = TimeBudgetCallback(
        budget_s=1100.0,
        reserve_s=100.0,
        job_start_env="FR_TEST_JOB_START",
        student_tail_s=200.0,
    )
    tm = _TailModule()
    metrics: dict[str, float] = {}
    callback.trainer = MagicMock(global_step=1, train_module=tm, hard_stop=None)
    callback.trainer.record_metric.side_effect = lambda k, v: metrics.__setitem__(k, v)
    callback.pre_train()
    callback.post_step()  # t0 = 1000: deadline 2000, the tail from 1800
    cos = TimeBudgetCosWithWarmup(warmup=0, alpha_f=0.0)
    assert cos.get_lr(1.0, 10, 0) == 1.0
    for now, progress, tail, started in [
        (1400.0, 0.5, 0.0, 0),
        (1799.0, 799 / 800, 0.0, 0),
        (1800.0, 1.0, 0.0, 1),  # this step was a full step; the next ones are not
        (1900.0, 1.125, 1.0, 1),
        (1999.0, 1.24875, 1.0, 1),
    ]:
        clock["now"] = now
        callback.post_step()
        assert metrics["time_budget/progress"] == pytest.approx(progress)
        assert metrics["time_budget/student_tail"] == tail
        assert tm.started == started
        assert callback.trainer.hard_stop is None
        # The main cosine (alpha_f 0) ends at the tail start.
        expected = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
        assert cos.get_lr(1.0, 10, 0) == pytest.approx(expected, abs=1e-12)
    clock["now"] = 2000.0
    callback.post_step()
    assert callback.trainer.hard_stop is not None

    # Off: the progress runs to the deadline and no tail metric is logged.
    off = TimeBudgetCallback(
        budget_s=1100.0, reserve_s=100.0, job_start_env="FR_TEST_JOB_START"
    )
    metrics.clear()
    off.trainer = MagicMock(global_step=1, train_module=_TailModule(fail=True))
    off.trainer.record_metric.side_effect = lambda k, v: metrics.__setitem__(k, v)
    clock["now"] = 1000.0
    off.pre_train()
    off.post_step()
    clock["now"] = 1800.0
    off.post_step()
    assert metrics["time_budget/progress"] == pytest.approx(0.8)
    assert "time_budget/student_tail" not in metrics


def test_callback_checks_the_tail_before_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A train module that cannot train the student alone fails in pre_train."""
    callback = TimeBudgetCallback(budget_s=1000.0, student_tail_s=100.0)
    callback.trainer = MagicMock(train_module=_TailModule(fail=True))
    with pytest.raises(OLMoConfigurationError):
        callback.pre_train()


@pytest.mark.usefixtures("restore_matmul_precision")
@pytest.mark.parametrize("fused", [False, True])
def test_tail_steps_only_the_student(fused: bool) -> None:
    """In the tail the other weights and their optimizer state stay bitwise unchanged.

    The student groups step at their constant peak LR, the others' LR is 0, and the
    clipped gradient norm is the student's alone.
    """
    model = _tiny_v13_model()
    optim = MuonAdamWConfig.from_adamw(
        AdamWConfig(lr=1e-4, weight_decay=0.02, fused=fused), student_lr_mult=5.0
    ).build(model)
    tm = _train_module(model, optim)
    tm.scheduler = TimeBudgetCosWithWarmup(warmup=0, alpha_f=0.0)
    tm._trainer.global_step = 10
    student = set(student_param_names(model))

    # A step before the tail trains every group.
    time_budget._STATE["progress"] = 0.5
    before = _snapshot(model, optim)
    _random_grads(model, 1)
    tm.optim_step()
    after = _snapshot(model, optim)
    assert all(not torch.equal(before[n][0], after[n][0]) for n in after)

    # The tail: the main schedule is over (progress >= 1).
    with pytest.raises(OLMoConfigurationError):
        _train_module(model, torch.optim.AdamW(model.parameters())).start_student_tail()
    assert not tm.student_tail
    tm.start_student_tail()
    assert tm.student_tail and optim.student_only
    for step, progress in [(11, 1.05), (12, 1.2)]:
        tm._trainer.global_step = step
        time_budget._STATE["progress"] = progress
        before = _snapshot(model, optim)
        _random_grads(model, step)
        student_norm = torch.linalg.vector_norm(
            torch.stack(
                [p.grad.norm() for n, p in model.named_parameters() if n in student]
            )
        )
        tm._trainer.record_metric.reset_mock()
        tm.optim_step()
        after = _snapshot(model, optim)
        for name, (weight, state) in after.items():
            if name in student:
                assert not torch.equal(weight, before[name][0]), name
            else:
                assert torch.equal(weight, before[name][0]), name
                assert state.keys() == before[name][1].keys()
                assert all(torch.equal(v, before[name][1][k]) for k, v in state.items())
        lrs = [g["lr"] for g in optim.param_groups]
        assert lrs == [0.0, 0.0, pytest.approx(5e-4)]
        recorded = {
            c.args[0]: c.args[1] for c in tm._trainer.record_metric.call_args_list
        }
        assert recorded["LR (group 2)"] == pytest.approx(5e-4)
        assert recorded["LR (group 0)"] == recorded["LR (group 1)"] == 0.0
        torch.testing.assert_close(recorded["total grad norm"], student_norm)


@pytest.mark.usefixtures("restore_matmul_precision")
def test_lean_tail_steps_only_the_student(compact_dir: Path) -> None:  # noqa: F811
    """The lean module (CUDA graphs on a GPU, eager on CPU) in the tail.

    Its step still computes every gradient into the persistent buffers; the optimizer
    step changes only the student's weights.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bucket = LeanBucket(2, 2, 4, 1)
    loader = accum_loader(compact_dir, [bucket], 4, 1)
    module = tiny_module(loader, 4, device=device)
    module.optimizer = MuonAdamWConfig.from_adamw(
        AdamWConfig(lr=1e-3, weight_decay=0.02, fused=True), student_lr_mult=5.0
    ).build(module.model)
    assert isinstance(module.optimizer, MuonAdamW)
    student = set(student_param_names(module.model))
    batches = iter(loader)

    def step() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        before = {n: p.detach().clone() for n, p in module.model.named_parameters()}
        module.run_lean_step(next(batches))
        assert all(
            p.grad is not None and bool(p.grad.abs().sum() > 0)
            for n, p in module.model.named_parameters()
            if n in student
        )
        module.optim_step()
        after = {n: p.detach().clone() for n, p in module.model.named_parameters()}
        return before, after

    before, after = step()
    changed = {n for n in after if not torch.equal(before[n], after[n])}
    assert student <= changed and len(changed - student) > 0
    module.start_student_tail()
    for _ in range(2):
        before, after = step()
        changed = {n for n in after if not torch.equal(before[n], after[n])}
        assert changed == student


@pytest.mark.usefixtures("restore_matmul_precision")
def test_checkpoint_round_trip_with_student_group(tmp_path: Path) -> None:
    """DCP save/load (flattened, as the train module saves) keeps the student group."""

    def build() -> tuple[nn.Module, MuonAdamW]:
        model = _tiny_v13_model()
        return model, MuonAdamWConfig.from_adamw(
            AdamWConfig(lr=1e-4, weight_decay=0.02, fused=True), student_lr_mult=5.0
        ).build(model)

    model, optim = build()
    _random_grads(model, 0)
    optim.step()
    optim.student_only = True  # as in the tail, when the final checkpoint is saved
    _random_grads(model, 1)
    optim.step()
    options = dist_cp_sd.StateDictOptions(
        flatten_optimizer_state_dict=True, cpu_offload=True
    )
    save_state_dict(
        str(tmp_path / "model_and_optim"),
        {
            "model": dist_cp_sd.get_model_state_dict(model, options=options),
            "optim": dist_cp_sd.get_optimizer_state_dict(model, optim, options=options),
        },
    )
    loaded, loaded_optim = build()
    load_model_and_optim_state(
        str(tmp_path / "model_and_optim"),
        loaded,
        loaded_optim,
        flatten_optimizer_state=True,
    )
    for p, q in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(p, q)
        for key in optim.state[p]:
            assert torch.equal(optim.state[p][key], loaded_optim.state[q][key])
    assert [g.get("student", False) for g in loaded_optim.param_groups] == [
        False,
        False,
        True,
    ]
    assert loaded_optim.param_groups[-1]["initial_lr"] == pytest.approx(5e-4)
    assert not loaded_optim.student_only
