"""``base.py`` normalized with stats from a full pass over the training set.

THE CHANGE: inputs are normalized with ``computed_20261214.json`` instead of
``computed.json``. It re-measures every modality in the h5 set over all 1,138,828
training files (Sentinel-1 values below -37 dB left out); era5_10, eurocrops, naip and
naip_10, which the h5 set lacks, keep computed.json's entries. Sentinel-1 is scaled by
mean +/- 2 std like every other modality.

The WorldCover and CDL supervision class values are derived from the same stats (PR
#707's derivation), so each label still maps to its own class. Everything else is
``base.py``'s. The in-loop eval jobs and later checkpoint sweeps normalize with the same
stats (checkpoint_sweep_evals reads them from this module's dataset config).

Compare with PR #707's run ``v13_speedup_full_stack10_worldcover``: ``base.py`` with
the label fix and computed.json.
"""

import logging
import sys
from pathlib import Path

# The ablations import the release recipe from the directory above.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402
    _CDL_CODES,
    _WORLDCOVER_CODES,
    build_common_components,
    build_dataloader_config,
    build_train_module_config,
    build_visualize_config,
)
from base import build_dataset_config as _base_build_dataset_config  # noqa: E402
from base import build_model_config as _base_build_model_config  # noqa: E402
from base import build_trainer_config as _base_build_trainer_config  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.normalize import (  # noqa: E402
    NormalizationConfig,
    normalize_class_codes,
)
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/all_modality_stats.py"
NORMALIZATION = NormalizationConfig(computed_config="computed_20261214.json")


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """base.py's dataset, normalized with the full-pass stats."""
    config = _base_build_dataset_config(common)
    config.normalization = NORMALIZATION
    return config


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """base.py's model, with the WorldCover and CDL class values from the same stats."""
    config = _base_build_model_config(common)
    assert config.supervision_head_config is not None
    heads = config.supervision_head_config.modality_configs
    worldcover = normalize_class_codes(
        Modality.WORLDCOVER, _WORLDCOVER_CODES, NORMALIZATION
    )
    heads["worldcover"].class_values = worldcover
    heads["worldcover"].class_match_tolerance = (
        min(b - a for a, b in zip(worldcover, worldcover[1:])) / 2
    )
    heads["cdl"].class_values = normalize_class_codes(
        Modality.CDL, _CDL_CODES, NORMALIZATION
    )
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
