"""Tests for checkpoint_sweep_evals.py."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from torch import nn

from olmoearth_pretrain.internal.checkpoint_sweep_evals import (
    check_content_query_config,
    select_eval_task_subset,
)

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


def _model(content: bool) -> nn.Module:
    """A stand-in with ``encoder.attention_pooler.content_query`` set or None."""
    model = nn.Module()
    pooler = SimpleNamespace(content_query=nn.Linear(1, 1) if content else None)
    model.encoder = SimpleNamespace(attention_pooler=pooler)  # type: ignore[assignment]
    return model


@pytest.mark.parametrize("trained", [True, False, None])
@pytest.mark.parametrize("built", [True, False])
def test_content_query_mismatch_raises(
    tmp_path: Path, trained: bool | None, built: bool
) -> None:
    """A content-query checkpoint must be rebuilt with content queries, and only then."""
    pooler: dict = {"pooler_dim": 8}
    if trained is not None:
        pooler["content_query"] = trained
    config = {"model": {"encoder_config": {"attention_pooler_config": pooler}}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    if bool(trained) != built:
        with pytest.raises(ValueError, match="content_query="):
            check_content_query_config(str(tmp_path), _model(built))
    else:
        check_content_query_config(str(tmp_path), _model(built))


def test_content_query_check_needs_a_config(tmp_path: Path) -> None:
    """A step dir without config.json (e.g. a converted checkpoint) is not checked."""
    check_content_query_config(str(tmp_path), _model(True))
