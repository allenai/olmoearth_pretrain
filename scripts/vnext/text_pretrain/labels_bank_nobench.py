r"""labels_bank_clean.py with every eval-benchmark source dataset taken out of the open-set bank.

The labels-bank run's bank included source datasets of 10 of its downstream benchmarks, and its
windows cover many of their test samples. This bank drops the 29 open-set datasets that are a
source of (or closely related to) any benchmark in the eval catalog; everything else is unchanged.
Bank: piperbots/2026-12-16-piperw-labels-bank-nobench (make_bank.py, excluded.json).

python scripts/vnext/text_pretrain/labels_bank_nobench.py launch labels_bank_v1_3_gemma_clean_nobench ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_bank_clean as clean_bank  # noqa: E402
import text_mix as base  # noqa: E402
from labels_bank_frozen_clean import BANK_H5PY_DIR  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

_DIR = "/weka/dfive-default/agent/piperbots/2026-12-16-piperw-labels-bank-nobench"
NOBENCH_H5PY_DIR = f"{_DIR}/h5/697317"
# The head still builds its caption table, but with no caption_cell in the data it never reads it;
# the v1 caption embeddings this pointed at were deleted.
NO_CAPTIONS_DIR = f"{_DIR}/no_captions"


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """labels_bank_clean.py's model, with a placeholder caption table."""
    config = clean_bank.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.embeddings_dir = NO_CAPTIONS_DIR
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """labels_bank_clean.py's datasets with the benchmark-free bank."""
    config = clean_bank.build_dataset_config(common)
    (bank,) = [d for d in config.dataset_configs if d.h5py_dir == BANK_H5PY_DIR]
    bank.h5py_dir = NOBENCH_H5PY_DIR
    return config


if __name__ == "__main__":
    main(
        common_components_builder=base.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=base.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=base.build_dataloader_config,
        trainer_config_builder=base.build_trainer_config,
        visualize_config_builder=base.build_visualize_config,
    )
