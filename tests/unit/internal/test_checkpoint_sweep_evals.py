"""Tests for checkpoint_sweep_evals.py."""

from types import SimpleNamespace

import pytest

from olmoearth_pretrain.data.normalize import NormalizationConfig
from olmoearth_pretrain.internal.checkpoint_sweep_evals import (
    build_trainer_config,
    get_train_run_input_normalization,
    select_eval_task_subset,
)
from olmoearth_pretrain.internal.experiment import CommonComponents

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


def test_eval_job_normalizes_as_the_training_run() -> None:
    """The eval job's evaluator gets the normalization the training dataset used."""
    norm = NormalizationConfig(
        computed_config="computed_s1only_20261214.json",
        percentile_modalities=["sentinel1"],
    )
    user_mod = SimpleNamespace(
        build_dataset_config=lambda common: SimpleNamespace(normalization=norm)
    )
    common = CommonComponents(
        run_name="run", save_folder="/tmp/run", training_modalities=["sentinel1"]
    )
    found = get_train_run_input_normalization(user_mod, common)  # type: ignore[arg-type]
    assert found is norm
    trainer = build_trainer_config(common, eval_tasks={}, input_normalization=found)
    assert trainer.callbacks["downstream_evaluator"].input_normalization == norm


def test_module_without_dataset_config_keeps_default_normalization() -> None:
    """A module with no build_dataset_config leaves the default stats."""
    common = CommonComponents(
        run_name="run", save_folder="/tmp/run", training_modalities=["sentinel1"]
    )
    assert get_train_run_input_normalization(SimpleNamespace(), common) is None  # type: ignore[arg-type]
