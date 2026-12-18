"""Tests for stripping rslearn transforms the eval pipeline applies itself."""

from typing import Any

from olmoearth_pretrain.evals.datasets.rslearn_builder import (
    _strip_normalize_transforms,
)

_S1_TO_DB = "rslearn.train.transforms.sentinel1.Sentinel1ToDecibels"
_NORMALIZE = "rslearn.train.transforms.normalize.Normalize"
_FLIP = "rslearn.train.transforms.flip.Flip"


def _data_config(transforms: list[dict[str, Any]]) -> dict[str, Any]:
    return {"init_args": {"train_config": {"transforms": transforms}}}


def test_strips_normalize_and_linear_to_db() -> None:
    """Normalize and the default (linear to dB) Sentinel1ToDecibels are removed."""
    config = _data_config(
        [
            {"class_path": _NORMALIZE, "init_args": {"mean": 0, "std": 1}},
            {"class_path": _S1_TO_DB, "init_args": {"selectors": ["sentinel1"]}},
            {"class_path": _S1_TO_DB},
            {"class_path": _FLIP},
        ]
    )
    _strip_normalize_transforms(config)
    assert config["init_args"]["train_config"]["transforms"] == [{"class_path": _FLIP}]


def test_keeps_from_decibels() -> None:
    """Sentinel1ToDecibels(from_decibels=True) converts dB to linear, so it stays.

    The loader's convert_to_db runs after rslearn's transforms; dropping this one
    would take the log of values already in dB.
    """
    from_db = {
        "class_path": _S1_TO_DB,
        "init_args": {"selectors": ["sentinel1"], "from_decibels": True},
    }
    config = _data_config([from_db, {"class_path": _NORMALIZE}])
    _strip_normalize_transforms(config)
    assert config["init_args"]["train_config"]["transforms"] == [from_db]
