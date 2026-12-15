"""``full_depth_target.py`` with Sentinel-1 border noise masked and new S1 stats.

Relative to ``full_depth_target.py``, and only this:

* Every patch holding a Sentinel-1 value below -37 dB (``SENTINEL1_MIN_VALID_DB``) is
  set to missing for that timestep, so pre-2018 GRD border noise is neither encoded
  nor a target (the target encoder drops missing tokens too).
* Inputs are normalized with ``STATS_FILE`` (mean +/- 2 std). Training, the in-loop
  eval jobs and later checkpoint sweeps all use it (checkpoint_sweep_evals reads it
  from this module's dataset config).

``full_depth_s1clean_s1pct.py`` is the same run with Sentinel-1 scaled by p1-p99.
"""

import logging
import sys
from pathlib import Path

# The ablations import the recipes from the directory above, and each other from here.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from full_depth_target import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
    trainer_config,
)
from full_depth_target import (  # noqa: E402
    build_dataset_config as _fdt_build_dataset_config,
)
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.data.constants import SENTINEL1_MIN_VALID_DB  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.normalize import (  # noqa: E402
    NormalizationConfig,
    load_computed_config,
)
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/full_depth_s1clean_meanstd.py"
# computed.json with only the sentinel1 entry replaced (full pass over the training
# set, S1 below -37 dB filtered). computed_20261214.json would change every modality.
STATS_FILE = "computed_s1only_20261214.json"
NORMALIZATION = NormalizationConfig(computed_config=STATS_FILE)

# base.py derives the WorldCover and CDL supervision class values from computed.json
# (normalize_class_codes). They match the targets only if this file normalizes those
# modalities the same way.
for _name in ("worldcover", "cdl"):
    assert load_computed_config(STATS_FILE)[_name] == load_computed_config()[_name], (
        f"{STATS_FILE} changes {_name}'s stats, so base.py's {_name} class values "
        "would no longer match the normalized targets"
    )


def dataset_config(
    common: CommonComponents, normalization: NormalizationConfig
) -> OlmoEarthDatasetConfig:
    """The reference dataset with S1 noise masked and ``normalization`` applied."""
    config = _fdt_build_dataset_config(common)
    config.normalization = normalization
    config.s1_noise_floor_db = SENTINEL1_MIN_VALID_DB
    return config


def s1clean_trainer_config(
    common: CommonComponents, normalization: NormalizationConfig, module_path: str
) -> TrainerConfig:
    """The reference trainer, its evals normalized as training."""
    config = trainer_config(common, module_path)
    config.callbacks["downstream_evaluator"].input_normalization = normalization
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """Build the dataset config."""
    return dataset_config(common, NORMALIZATION)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """Build the trainer config."""
    return s1clean_trainer_config(common, NORMALIZATION, MODULE_PATH)


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
