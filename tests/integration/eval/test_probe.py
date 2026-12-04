"""Test Linear Probe."""

import pytest
import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.datasets.configs import EvalDatasetConfig, TaskType
from olmoearth_pretrain.evals.linear_probe import train_and_eval_probe
from olmoearth_pretrain.evals.metrics import EvalResult, EvalTaskResult


def test_probe_cls() -> None:
    """Test linear probe for classification."""
    batch_size, embedding_dim = 64, 16
    train_embeddings = torch.rand(64, embedding_dim)
    val_embeddings = torch.rand(64, embedding_dim)
    test_embeddings = torch.rand(64, embedding_dim)
    train_labels = torch.ones(64).long()
    train_labels[:32] = 0
    val_labels = torch.ones(64).long()
    val_labels[:32] = 0
    test_labels = torch.ones(64).long()
    test_labels[:32] = 0

    config = EvalDatasetConfig(
        task_type=TaskType.CLASSIFICATION,
        imputes=[],
        num_classes=2,
        is_multilabel=False,
        supported_modalities=[Modality.SENTINEL2_L2A.name],
    )

    # just testing it runs - since the data is random,
    # performance should be about random (accuracy = 0.5)
    result = train_and_eval_probe(
        config=config,
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        val_embeddings=val_embeddings,
        val_labels=val_labels,
        test_embeddings=test_embeddings,
        test_labels=test_labels,
        device=train_embeddings.device,
        batch_size=batch_size,
        lr=0.1,
    )
    assert isinstance(result, EvalTaskResult)
    assert isinstance(result.val_result, EvalResult)
    assert isinstance(result.test_result, EvalResult)

    # Classification returns EvalResult with accuracy
    assert "accuracy" in result.val_result.metrics
    assert "accuracy" in result.test_result.metrics


def test_probe_result_independent_of_eval_interval() -> None:
    """How often validation runs must not change how the probe trains."""
    num_samples, embedding_dim, epochs = 32, 16, 10
    generator = torch.Generator().manual_seed(0)
    train_embeddings = torch.rand(num_samples, embedding_dim, generator=generator)
    val_embeddings = torch.rand(num_samples, embedding_dim, generator=generator)
    labels = torch.ones(num_samples).long()
    labels[: num_samples // 2] = 0

    config = EvalDatasetConfig(
        task_type=TaskType.CLASSIFICATION,
        imputes=[],
        num_classes=2,
        is_multilabel=False,
        supported_modalities=[Modality.SENTINEL2_L2A.name],
    )

    def val_metrics(eval_interval: int) -> dict[str, float]:
        torch.manual_seed(0)
        result = train_and_eval_probe(
            config=config,
            train_embeddings=train_embeddings,
            train_labels=labels,
            val_embeddings=val_embeddings,
            val_labels=labels,
            test_embeddings=None,
            test_labels=None,
            device=train_embeddings.device,
            # One batch per epoch, so both runs see the same batches.
            batch_size=num_samples,
            lr=0.1,
            epochs=epochs,
            eval_interval=eval_interval,
        )
        assert result.val_result is not None
        return result.val_result.metrics

    assert val_metrics(1) == pytest.approx(val_metrics(epochs))


def test_probe_seg() -> None:
    """Test linear probe for segmentation."""
    (
        batch_size,
        h,
        w,
        embedding_dim,
        patch_size,
    ) = (
        64,
        8,
        8,
        16,
        4,
    )
    train_embeddings = torch.rand(64, h // patch_size, w // patch_size, embedding_dim)
    val_embeddings = torch.rand(64, h // patch_size, w // patch_size, embedding_dim)
    test_embeddings = torch.rand(64, h // patch_size, w // patch_size, embedding_dim)
    train_labels = torch.ones(64, h, w).long()
    train_labels[:32] = 0
    val_labels = torch.ones(64, h, w).long()
    val_labels[:32] = 0
    test_labels = torch.ones(64, h, w).long()
    test_labels[:32] = 0

    config = EvalDatasetConfig(
        task_type=TaskType.SEGMENTATION,
        imputes=[],
        num_classes=2,
        is_multilabel=False,
        height_width=h,
        supported_modalities=[Modality.SENTINEL2_L2A.name],
    )

    # just testing it runs - since the data is random,
    # performance should be about random (accuracy = 0.5)
    result = train_and_eval_probe(
        config=config,
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        val_embeddings=val_embeddings,
        val_labels=val_labels,
        test_embeddings=test_embeddings,
        test_labels=test_labels,
        device=train_embeddings.device,
        batch_size=batch_size,
        lr=0.1,
    )
    assert isinstance(result, EvalTaskResult)
    assert isinstance(result.val_result, EvalResult)
    assert isinstance(result.test_result, EvalResult)

    # Segmentation returns EvalResult with segmentation metrics
    expected_metrics = {
        "miou",
        "overall_acc",
        "macro_acc",
        "macro_f1",
        "micro_f1",
        "auroc",
        "prauc",
    } | {f"f1_class_{i}" for i in range(config.num_classes)}
    assert set(result.val_result.metrics.keys()) == expected_metrics
    assert set(result.test_result.metrics.keys()) == expected_metrics

    # All metric values should be floats between 0 and 1
    for metric_name in expected_metrics:
        assert isinstance(result.val_result.metrics[metric_name], float)
        assert isinstance(result.test_result.metrics[metric_name], float)
        assert 0.0 <= result.val_result.metrics[metric_name] <= 1.0
        assert 0.0 <= result.test_result.metrics[metric_name] <= 1.0


def test_probe_regression() -> None:
    """Test linear probe for spatial regression."""
    batch_size, h, w, embedding_dim, patch_size = 16, 8, 8, 16, 4
    train_embeddings = torch.rand(32, h // patch_size, w // patch_size, embedding_dim)
    val_embeddings = torch.rand(32, h // patch_size, w // patch_size, embedding_dim)
    test_embeddings = torch.rand(32, h // patch_size, w // patch_size, embedding_dim)
    train_labels = torch.rand(32, h, w)
    val_labels = torch.rand(32, h, w)
    test_labels = torch.rand(32, h, w)

    config = EvalDatasetConfig(
        task_type=TaskType.PER_PIXEL_REGRESSION,
        imputes=[],
        num_classes=1,
        is_multilabel=False,
        height_width=h,
        supported_modalities=[Modality.SENTINEL2_L2A.name],
    )

    result = train_and_eval_probe(
        config=config,
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        val_embeddings=val_embeddings,
        val_labels=val_labels,
        test_embeddings=test_embeddings,
        test_labels=test_labels,
        device=train_embeddings.device,
        batch_size=batch_size,
        lr=0.1,
    )

    assert isinstance(result, EvalTaskResult)
    assert isinstance(result.val_result, EvalResult)
    assert isinstance(result.test_result, EvalResult)
    expected_metrics = {"mae", "rmse", "neg_rmse", "r2"}
    assert set(result.val_result.metrics.keys()) == expected_metrics
    assert set(result.test_result.metrics.keys()) == expected_metrics
