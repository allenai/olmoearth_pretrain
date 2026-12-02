"""Tests for point-pair classification in the eval wrappers."""

import pytest
import torch

from olmoearth_pretrain.evals.datasets.configs import TaskType
from olmoearth_pretrain.evals.embeddings import get_embeddings
from olmoearth_pretrain.evals.eval_wrapper import (
    DINOv3EvalWrapper,
    OlmoEarthEvalWrapper,
)
from olmoearth_pretrain.evals.finetune import model as finetune_model
from olmoearth_pretrain.evals.finetune.evaluate import eval_cls
from olmoearth_pretrain.evals.finetune.model import BackboneWithHead
from olmoearth_pretrain.nn.pooling import PoolingType
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

BATCH, HEIGHT, WIDTH, DIM = 2, 4, 4, 3
GRID = torch.arange(BATCH * HEIGHT * WIDTH * DIM, dtype=torch.float32).reshape(
    BATCH, HEIGHT, WIDTH, DIM
)
# Window fractions: (0.1, 0.9) -> cell (0, 3); (0.6, 0.3) -> cell (2, 1);
# (0.99, 0.01) -> cell (3, 0); (0.5, 0.5) -> cell (2, 2).
LABELS = torch.tensor(
    [[1, 0.1, 0.9, 0.6, 0.3], [0, 0.99, 0.01, 0.5, 0.5]], dtype=torch.float32
)
SAMPLE = MaskedOlmoEarthSample(timestamps=torch.zeros(BATCH, 1, 3, dtype=torch.long))


class LocationTokenModel(torch.nn.Module):
    """Stand-in encoder that returns GRID as its location tokens."""

    use_attention_pooler = True

    def __init__(self) -> None:
        """Hold one parameter so the wrapper can find a device."""
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(
        self, sample: MaskedOlmoEarthSample, patch_size: int, fast_pass: bool
    ) -> dict[str, torch.Tensor]:
        """Return the fixed location-token grid."""
        return {"location_tokens": GRID.to(self.anchor.device)}


def wrapper(task_type: TaskType) -> OlmoEarthEvalWrapper:
    """An OlmoEarth wrapper around LocationTokenModel."""
    return OlmoEarthEvalWrapper(
        model=LocationTokenModel(),
        task_type=task_type,
        patch_size=1,
        pooling_type=PoolingType.MEAN,
    )


def test_wrapper_gathers_tokens_under_points_and_pools() -> None:
    """Points map to the grid cell containing them; the grid mean is appended."""
    features, classes = wrapper(TaskType.POINT_PAIR_CLASSIFICATION)(SAMPLE, LABELS)

    assert features.shape == (BATCH, 3 * DIM)
    torch.testing.assert_close(features[0, :3], GRID[0, 0, 3])
    torch.testing.assert_close(features[0, 3:6], GRID[0, 2, 1])
    torch.testing.assert_close(features[1, :3], GRID[1, 3, 0])
    torch.testing.assert_close(features[1, 3:6], GRID[1, 2, 2])
    torch.testing.assert_close(features[:, 6:], GRID.mean(dim=(1, 2)))
    assert classes.tolist() == [1, 0]
    assert classes.dtype == torch.long


def test_get_embeddings_uses_wrapper_features() -> None:
    """get_embeddings needs no point-pair logic of its own."""
    classes = LABELS[:, 0].long()
    pooled, _ = get_embeddings([(SAMPLE, classes)], wrapper(TaskType.CLASSIFICATION))
    torch.testing.assert_close(pooled, GRID.mean(dim=(1, 2)))

    features, pair_classes = get_embeddings(
        [(SAMPLE, LABELS)], wrapper(TaskType.POINT_PAIR_CLASSIFICATION)
    )
    assert features.shape == (BATCH, 3 * DIM)
    torch.testing.assert_close(pair_classes, classes)


def test_other_wrappers_reject_point_pair() -> None:
    """Only wrappers that implement point-pair features accept the task type."""
    with pytest.raises(NotImplementedError, match="point-pair"):
        DINOv3EvalWrapper(
            model=LocationTokenModel(),
            task_type=TaskType.POINT_PAIR_CLASSIFICATION,
            patch_size=1,
            pooling_type=PoolingType.MEAN,
        )


def test_finetune_head_and_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finetuning gets per-sample logits and is scored against the class labels."""
    monkeypatch.setattr(
        finetune_model,
        "get_eval_wrapper",
        lambda model, **kwargs: OlmoEarthEvalWrapper(model=model, **kwargs),
    )
    ft = BackboneWithHead(
        model=LocationTokenModel(),
        task_type=TaskType.POINT_PAIR_CLASSIFICATION,
        patch_size=1,
        pooling_type=PoolingType.MEAN,
        num_classes=2,
    )
    logits, classes = ft(SAMPLE, LABELS)
    assert logits.shape == (BATCH, 2)
    assert classes.tolist() == [1, 0]

    loader = [(SAMPLE, LABELS)]
    result = eval_cls(ft, loader, torch.device("cpu"), is_multilabel=False)  # type: ignore[arg-type]
    assert 0.0 <= result.primary <= 1.0
