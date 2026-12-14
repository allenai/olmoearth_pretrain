"""Full-depth-target RC recipe with Sentinel-1 border noise masked and recomputed stats.

Relative to ``rc_full_depth_target.py``, and only this:

* Every patch holding a Sentinel-1 value below -37 dB (``SENTINEL1_MIN_VALID_DB``) is
  set to missing for that timestep, so pre-2018 GRD border noise is neither encoded
  nor a target (the target encoder drops missing tokens too).
* Inputs are normalized with ``computed_20261211.json`` (mean +/- 2 std), computed
  from 100k training files with the same -37 dB filter, instead of ``computed.json``.
  The in-loop and Beaker eval jobs use the same stats, so evals see inputs scaled as
  in training.

``rc_full_depth_s1clean_s1pct.py`` is the same run with Sentinel-1 scaled by p1-p99.
"""

import logging
import sys
from pathlib import Path

# The ablations import the recipes from the directory above, and each other from here.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from olmo_core.train.config import TrainerConfig  # noqa: E402
from rc_full_depth_target import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
    point_loop_evals_at,
)
from rc_full_depth_target import (  # noqa: E402
    build_dataset_config as _fdt_build_dataset_config,
)
from rc_full_depth_target import (  # noqa: E402
    build_trainer_config as _fdt_build_trainer_config,
)

from olmoearth_pretrain.data.constants import SENTINEL1_MIN_VALID_DB  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.normalize import NormalizationConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/rc_full_depth_s1clean_meanstd.py"
NORMALIZATION = NormalizationConfig(computed_config="computed_20261211.json")


def dataset_config(
    common: CommonComponents, normalization: NormalizationConfig
) -> OlmoEarthDatasetConfig:
    """The full-depth arm's dataset with S1 noise masked and ``normalization``."""
    config = _fdt_build_dataset_config(common)
    config.normalization = normalization
    config.s1_noise_floor_db = SENTINEL1_MIN_VALID_DB
    return config


def trainer_config(
    common: CommonComponents, normalization: NormalizationConfig, module_path: str
) -> TrainerConfig:
    """The full-depth arm's trainer, its evals normalized as training."""
    config = point_loop_evals_at(_fdt_build_trainer_config(common), module_path)
    config.callbacks["downstream_evaluator"].input_normalization = normalization
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """Build the dataset config."""
    return dataset_config(common, NORMALIZATION)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """Build the trainer config."""
    return trainer_config(common, NORMALIZATION, MODULE_PATH)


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
