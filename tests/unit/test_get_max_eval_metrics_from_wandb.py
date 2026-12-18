"""Tests for best-LR selection in scripts/tools/get_max_eval_metrics_from_wandb.py."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("wandb")

ROOT = Path(__file__).parents[2]
_spec = importlib.util.spec_from_file_location(
    "get_max_eval_metrics_from_wandb",
    ROOT / "scripts" / "tools" / "get_max_eval_metrics_from_wandb.py",
)
assert _spec is not None and _spec.loader is not None
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

TASKS = {
    "vessel_length": {"dataset": "vessel_length", "primary_metric": "RMSE"},
    "mados": {"dataset": "mados", "primary_metric": "MICRO_F1"},
}


def _run(name: str, summary: dict) -> SimpleNamespace:
    config = {"trainer": {"callbacks": {"downstream_evaluator": {"tasks": TASKS}}}}
    return SimpleNamespace(name=name, config=config, summary=summary)


def _runs() -> list[SimpleNamespace]:
    return [
        _run(
            "m_lr0.1",
            {
                "eval/vessel_length": 5.0,
                "eval/test/vessel_length": 6.0,
                "eval_other/vessel_length/mae": 4.0,
                "eval_other/test/vessel_length/mae": 4.5,
                "eval/mados": 0.6,
                "eval/test/mados": 0.55,
            },
        ),
        _run(
            "m_lr0.01",
            {
                "eval/vessel_length": 3.0,
                "eval/test/vessel_length": 3.5,
                "eval_other/vessel_length/mae": 2.0,
                "eval_other/test/vessel_length/mae": 2.5,
                "eval/mados": 0.4,
                "eval/test/mados": 0.35,
            },
        ),
    ]


def test_grouped_selects_lowest_error_and_highest_score() -> None:
    """RMSE/MAE pick the LR with the lowest val error; F1 the highest val score."""
    val, test, best_runs = script.get_max_metrics_grouped(
        {"m": _runs()}, get_test_metrics=True
    )
    assert val["m"]["eval/vessel_length"] == 3.0
    assert val["m"]["eval/vessel_length/rmse"] == 3.0
    assert val["m"]["eval/vessel_length/mae"] == 2.0
    assert test["m"]["eval/test/vessel_length"] == 3.5
    assert test["m"]["eval/test/vessel_length/mae"] == 2.5
    assert best_runs["m"]["eval/vessel_length"].name == "m_lr0.01"

    assert val["m"]["eval/mados"] == 0.6
    assert test["m"]["eval/test/mados"] == 0.55


def test_grouped_skips_nan_val_metric() -> None:
    """A diverged first run (NaN val) must not stay best and report its test value."""
    runs = _runs()
    runs[0].summary["eval/vessel_length"] = float("nan")
    runs[0].summary["eval/mados"] = float("nan")
    val, test, best_runs = script.get_max_metrics_grouped(
        {"m": runs}, get_test_metrics=True
    )
    assert val["m"]["eval/vessel_length"] == 3.0
    assert test["m"]["eval/test/vessel_length"] == 3.5
    assert best_runs["m"]["eval/vessel_length"].name == "m_lr0.01"
    assert val["m"]["eval/mados"] == 0.4


def test_is_better_ignores_non_finite() -> None:
    """NaN/inf never become best, in either direction."""
    for higher in (True, False):
        assert not script._is_better(float("nan"), None, higher)
        assert not script._is_better(float("inf"), None, higher)
        assert not script._is_better(float("nan"), 1.0, higher)


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("eval/vessel_length", False),
        ("eval/test/vessel_length", False),
        ("eval/vessel_length/rmse", False),
        ("eval/test/vessel_length/mae", False),
        ("eval/vessel_length/neg_rmse", True),
        ("eval/vessel_length/r2", True),
        ("eval/mados", True),
        ("eval/unregistered_task", True),
        ("eval/mados/class_f1/water", True),
        ("eval/test/vessel_length_bootstrap_mean", False),
        ("eval/test/vessel_length_bootstrap_ci_lower", False),
        ("eval/test/mados_bootstrap_ci_upper", True),
    ],
)
def test_higher_is_better(key: str, expected: bool) -> None:
    """Direction comes from the primary metric for bare keys, else the last segment."""
    assert script._higher_is_better(key, TASKS) is expected
