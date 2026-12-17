"""Tests for how DownstreamEvaluatorCallback gates and logs tiling-diagnostics tasks."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from olmoearth_pretrain.evals.metrics import EvalTaskResult
from olmoearth_pretrain.internal.all_evals import TILING_DIAG_TASKS
from olmoearth_pretrain.train.callbacks.evaluator_callback import (
    CHECKPOINT_STEP_METRIC,
    DownstreamEvaluatorCallback,
)


def _callback(model: object) -> DownstreamEvaluatorCallback:
    """A callback with only the state the methods under test read."""
    cb = DownstreamEvaluatorCallback.__new__(DownstreamEvaluatorCallback)
    cb._trainer = MagicMock()
    cb._trainer.train_module.model = model
    cb._trainer.global_step = 10
    cb.run_on_test = False
    return cb


def _evaluator(task_name: str) -> Any:
    """A stand-in for the DownstreamEvaluator fields the requirement check reads."""
    task = TILING_DIAG_TASKS[task_name]
    return SimpleNamespace(
        evaluation_name=task_name,
        location_query_patch_size=task.location_query_patch_size,
        input_modalities=task.input_modalities,
        config=SimpleNamespace(timeseries=False),
    )


def _model(attention_pooler: bool) -> SimpleNamespace:
    """A LatentMIM-like model whose encoder may have an AttentionPooler."""
    pooler = object() if attention_pooler else None
    return SimpleNamespace(encoder=SimpleNamespace(attention_pooler=pooler))


@pytest.mark.parametrize(
    ("task_name", "attention_pooler", "expected"),
    [
        ("tiling_128px", False, True),
        ("tiling_128px", True, True),
        # Location queries raise on encoders without an AttentionPooler.
        ("tiling_128px_per_pixel", False, False),
        ("tiling_128px_per_pixel", True, True),
    ],
)
def test_location_query_tasks_need_an_attention_pooler(
    task_name: str, attention_pooler: bool, expected: bool
) -> None:
    """Tasks that set location_query_patch_size are skipped without an AttentionPooler."""
    cb = _callback(_model(attention_pooler))
    assert cb._check_input_requirements(_evaluator(task_name)) is expected


def test_location_query_task_skipped_for_model_without_encoder_attr() -> None:
    """A bare model (no .encoder) without an AttentionPooler is also skipped."""
    cb = _callback(SimpleNamespace())
    assert not cb._check_input_requirements(_evaluator("tiling_128px_per_pixel"))


def test_pca_image_is_logged_without_a_wandb_step() -> None:
    """The PCA image must not pin wandb's step, or later logs for earlier steps are dropped."""
    cb = _callback(_model(attention_pooler=True))
    wandb_callback = MagicMock(enabled=True)
    cb._get_wandb_callback = lambda: wandb_callback  # type: ignore[method-assign]
    evaluator = MagicMock(evaluation_name="tiling_128px")
    evaluator.val.return_value = EvalTaskResult(
        val_result=None,
        test_result=None,
        pca_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
    )

    cb._perform_eval(evaluator)

    wandb_callback.wandb.log.assert_called_once()
    args, kwargs = wandb_callback.wandb.log.call_args
    assert "step" not in kwargs
    assert "eval_embed_diagnostics/tiling_128px/pca_rgb" in args[0]
    assert args[0][CHECKPOINT_STEP_METRIC] == 10
