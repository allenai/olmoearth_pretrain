"""``s1_meanstd.py`` with Sentinel-1 scaled by p1-p99 instead of mean +/- 2 std.

THE CHANGE, AND ONLY IT (relative to ``base.py``): Sentinel-1 maps each band's p1 to 0
and its p99 to 1, from ``computed_s1only_20261214.json`` (a full pass over the training
set, S1 values below -37 dB left out): VV -21.47 to 1.66 dB, VH -26.58 to -6.84 dB.
That file is ``computed.json`` with only the ``sentinel1`` entry replaced, so every
other modality is normalized exactly as in ``base.py`` (mean +/- 2 std from
``computed.json``). The model, train module and data loader are ``base.py``'s. No S1
noise masking.

The in-loop eval jobs and later checkpoint sweeps normalize with the same stats
(checkpoint_sweep_evals reads them from this module's dataset config).

Compare with the full ``base.py`` run in PR #695 (``v13_speedup_full_stack10_b``) and
with ``s1_meanstd.py``.
"""

import logging
import sys
from pathlib import Path

# The ablations import the release recipe from the directory above.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from base import build_dataset_config as _base_build_dataset_config  # noqa: E402
from base import build_trainer_config as _base_build_trainer_config  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.normalize import NormalizationConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/s1_p1p99.py"
NORMALIZATION = NormalizationConfig(
    computed_config="computed_s1only_20261214.json",
    percentile_modalities=["sentinel1"],
)


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """base.py's dataset, with Sentinel-1 scaled by p1-p99."""
    config = _base_build_dataset_config(common)
    config.normalization = NORMALIZATION
    return config


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """base.py's trainer; its in-loop evals use the same stats and rebuild from here."""
    config = _base_build_trainer_config(common)
    evaluator = config.callbacks["downstream_evaluator"]
    evaluator.input_normalization = NORMALIZATION
    evaluator.beaker_eval_module_path = MODULE_PATH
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
