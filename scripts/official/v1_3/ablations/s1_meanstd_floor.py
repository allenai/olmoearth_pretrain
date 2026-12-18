"""``s1_meanstd.py`` with Sentinel-1 noise masking added.

THE CHANGE, AND ONLY IT: the dataset sets ``s1_noise_floor_db`` to
``SENTINEL1_MIN_VALID_DB`` (-37 dB), so every patch holding a Sentinel-1 value below the
floor is set to missing for that timestep (``mask_s1_noise``). The normalization stats
(``computed_s1only_20261214.json``), model, train module, data loader and evals are
``s1_meanstd.py``'s.

Compare with ``v13c_s1_meanstd`` (``s1_meanstd.py``, same stats, no masking). The
earlier masked runs (``v13_fdt_s1clean_*``) also replaced every modality's stats, which
moved the CDL supervision targets off their hard-coded class values, so they can't
measure the masking.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from olmo_core.train.config import TrainerConfig  # noqa: E402
from s1_meanstd import (  # noqa: E402, F401
    NORMALIZATION,
    build_common_components,
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from s1_meanstd import build_dataset_config as _s1_build_dataset_config  # noqa: E402
from s1_meanstd import build_trainer_config as _s1_build_trainer_config  # noqa: E402

from olmoearth_pretrain.data.constants import SENTINEL1_MIN_VALID_DB  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/s1_meanstd_floor.py"


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """s1_meanstd.py's dataset, with S1 patches below the noise floor masked."""
    config = _s1_build_dataset_config(common)
    config.s1_noise_floor_db = SENTINEL1_MIN_VALID_DB
    return config


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """s1_meanstd.py's trainer; in-loop evals rebuild from this module."""
    config = _s1_build_trainer_config(common)
    config.callbacks["downstream_evaluator"].beaker_eval_module_path = MODULE_PATH
    return config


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
