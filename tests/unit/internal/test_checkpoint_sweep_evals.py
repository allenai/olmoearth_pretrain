"""Tests for checkpoint_sweep_evals.py."""

import pytest

from olmoearth_pretrain.internal.checkpoint_sweep_evals import select_eval_task_subset

TASKS = {"task_a": "config_a", "task_b": "config_b"}


def test_eval_task_subset_selects_those_tasks() -> None:
    """The subset picks those tasks from the run's own, ignoring blanks."""
    assert select_eval_task_subset(TASKS, " task_b,") == {"task_b": "config_b"}


@pytest.mark.parametrize(
    ("tasks", "subset", "match"),
    [
        (TASKS, " , ", "names no tasks"),
        ({}, "task_a", "not in the run's tasks"),
    ],
)
def test_eval_task_subset_that_cannot_be_applied_raises(
    tasks: dict[str, str], subset: str, match: str
) -> None:
    """A subset that cannot be applied raises instead of running the whole catalog."""
    with pytest.raises(ValueError, match=match):
        select_eval_task_subset(tasks, subset)
