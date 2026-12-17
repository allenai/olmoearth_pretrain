"""Tests for the finetune checkpoint fingerprint."""

import pytest
import torch

from olmoearth_pretrain.train.callbacks.evaluator_callback import (
    DownstreamTaskConfig,
    finetune_checkpoint_fingerprint,
)


def _state(scale: float = 1.0) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "w": torch.randn(4, 3) * scale,
        "b": torch.zeros(3, dtype=torch.bfloat16),
        "step": torch.tensor(7),
    }


@pytest.fixture(autouse=True)
def _git_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_REF", "abc123")


def test_same_inputs_same_fingerprint() -> None:
    """A retried job finds its own checkpoint."""
    task = DownstreamTaskConfig(dataset="m-eurosat", ft_lr=1e-4)
    assert finetune_checkpoint_fingerprint(
        task, _state()
    ) == finetune_checkpoint_fingerprint(
        DownstreamTaskConfig(dataset="m-eurosat", ft_lr=1e-4), _state()
    )


def test_different_weights_change_fingerprint() -> None:
    """Evaluating a different pretraining checkpoint does not reuse a finetune."""
    task = DownstreamTaskConfig(dataset="m-eurosat", ft_lr=1e-4)
    assert finetune_checkpoint_fingerprint(
        task, _state()
    ) != finetune_checkpoint_fingerprint(task, _state(scale=2.0))


def test_different_task_config_changes_fingerprint() -> None:
    """Changing finetune settings does not reuse a finetune."""
    state = _state()
    assert finetune_checkpoint_fingerprint(
        DownstreamTaskConfig(dataset="m-eurosat", epochs=50), state
    ) != finetune_checkpoint_fingerprint(
        DownstreamTaskConfig(dataset="m-eurosat", epochs=20), state
    )


def test_different_commit_changes_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-running on new code does not reuse a finetune."""
    task = DownstreamTaskConfig(dataset="m-eurosat")
    before = finetune_checkpoint_fingerprint(task, _state())
    monkeypatch.setenv("GIT_REF", "def456")
    assert finetune_checkpoint_fingerprint(task, _state()) != before
