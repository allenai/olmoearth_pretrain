"""``rc_full_depth_s1clean_meanstd.py`` with Sentinel-1 scaled by p1-p99.

The only difference: Sentinel-1 maps each band's p1 to 0 and p99 to 1 (from
``computed_20261211.json``: VV -21.5 to 1.7 dB, VH -26.6 to -6.8 dB) instead of
mean +/- 2 std. Every other modality keeps the recomputed mean +/- 2 std. Training
and evals use the same scaling.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rc_full_depth_s1clean_meanstd as meanstd  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402
from rc_full_depth_target import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)

from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.normalize import NormalizationConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/rc_full_depth_s1clean_s1pct.py"
NORMALIZATION = NormalizationConfig(
    computed_config="computed_20261211.json", percentile_modalities=["sentinel1"]
)


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """Build the dataset config."""
    return meanstd.dataset_config(common, NORMALIZATION)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """Build the trainer config."""
    return meanstd.trainer_config(common, NORMALIZATION, MODULE_PATH)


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
