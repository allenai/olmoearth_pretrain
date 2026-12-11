"""Tests for the checkpoint_sweep_evals.py entry point."""

import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from olmoearth_pretrain.internal import checkpoint_sweep_evals, experiment

TASKS = {"task_a": "config_a", "task_b": "config_b"}

TRAIN_SCRIPT = """
from types import SimpleNamespace


def build_common_components(*args):
    return SimpleNamespace()


def build_model_config(common):
    return None


def build_trainer_config(common):
    evaluator = SimpleNamespace(tasks={tasks!r})
    return SimpleNamespace(callbacks={{"downstream_evaluator": evaluator}})
"""


class _ConfigBuilt(Exception):
    """Raised in place of build_evaluate_config, with its trainer config builder."""


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: dict[str, str],
    tasks: dict[str, str],
) -> Any:
    """Run the script's __main__ block up to config building; return the builder."""
    train_script = tmp_path / "train_script.py"
    train_script.write_text(TRAIN_SCRIPT.format(tasks=tasks))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("TRAIN_SCRIPT_PATH", str(train_script))
    monkeypatch.delenv("OE_LOOP_EVAL_FROM_TRAIN_CONFIG", raising=False)
    monkeypatch.delenv("OE_EVAL_TASK_SUBSET", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        sys, "argv", ["checkpoint_sweep_evals.py", "dry_run_evaluate", "run", "local"]
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    def build_evaluate_config(*, trainer_config_builder: Any, **kwargs: Any) -> None:
        raise _ConfigBuilt(trainer_config_builder)

    monkeypatch.setattr(experiment, "build_evaluate_config", build_evaluate_config)
    with pytest.raises(_ConfigBuilt) as built:
        runpy.run_path(checkpoint_sweep_evals.__file__, run_name="__main__")
    return built.value.args[0]


def test_eval_task_subset_selects_those_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the in-loop flag, the subset picks those tasks from the run's own."""
    env = {"OE_LOOP_EVAL_FROM_TRAIN_CONFIG": "1", "OE_EVAL_TASK_SUBSET": " task_b,"}
    builder = _run_main(monkeypatch, tmp_path, env, TASKS)
    assert builder.keywords["eval_tasks"] == {"task_b": "config_b"}


@pytest.mark.parametrize(
    ("env", "tasks", "match"),
    [
        (
            {"OE_EVAL_TASK_SUBSET": "task_a"},
            TASKS,
            "needs OE_LOOP_EVAL_FROM_TRAIN_CONFIG",
        ),
        (
            {"OE_LOOP_EVAL_FROM_TRAIN_CONFIG": "1", "OE_EVAL_TASK_SUBSET": " , "},
            TASKS,
            "names no tasks",
        ),
        (
            {"OE_LOOP_EVAL_FROM_TRAIN_CONFIG": "1", "OE_EVAL_TASK_SUBSET": "task_a"},
            {},
            "not in the run's tasks",
        ),
    ],
)
def test_eval_task_subset_that_cannot_be_applied_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: dict[str, str],
    tasks: dict[str, str],
    match: str,
) -> None:
    """A subset that cannot be applied raises instead of running the whole catalog."""
    with pytest.raises(ValueError, match=match):
        _run_main(monkeypatch, tmp_path, env, tasks)
