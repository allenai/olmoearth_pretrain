"""get_eval_dataset hands the pretrain normalization to every dataset family."""

from typing import Any

import pytest

import olmoearth_pretrain.evals.datasets as eval_datasets
from olmoearth_pretrain.data.normalize import NormalizationConfig

# Dataset name -> the name get_eval_dataset builds it with.
CASES = {
    "pretrain_subset": "PretrainSubsetDataset",
    "gb2-x": "GeobenchV2Dataset",
    "m-eurosat": "GeobenchDataset",
    "mados": "MADOSDataset",
    "sen1floods11": "Sen1Floods11Dataset",
    "pastis": "PASTISRDataset",
    "fifty_cities": "FiftyCitiesDataset",
    "breizhcrops": "BreizhCropsDataset",
    "similar_but_different": "SBDDataset",
    "some_registry_task": "from_registry_entry",
}


@pytest.mark.parametrize("dataset,builder", CASES.items())
def test_normalization_reaches_dataset(
    monkeypatch: pytest.MonkeyPatch, dataset: str, builder: str
) -> None:
    """The NormalizationConfig given to get_eval_dataset reaches the builder."""
    seen: dict[str, Any] = {}

    def record(*args: Any, **kwargs: Any) -> object:
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(eval_datasets, builder, record)
    monkeypatch.setattr(eval_datasets, "get_dataset_entry", lambda name: object())
    normalization = NormalizationConfig(computed_config="computed_s1only_20261214.json")
    eval_datasets.get_eval_dataset(
        dataset,
        split="train",
        norm_stats_from_pretrained=True,
        normalization=normalization,
        h5py_dir="unused",
    )
    assert seen["normalization"] is normalization
