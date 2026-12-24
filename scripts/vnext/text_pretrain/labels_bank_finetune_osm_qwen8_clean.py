r"""labels_bank_frozen_osm_clean.py (Qwen8 vocabulary + OSM label store), fine-tuned from the published v1.3.

Same data, vocabulary and head as labels_bank_frozen_qwen8_osm_clean; the encoder trains too, on
labels_bank_finetune_clean.py's schedule (finetune.py: 50k steps, backbone 2e-5, head 1e-3). The difference
between the two runs is what unfreezing the encoder adds with the Qwen8 text space.

python scripts/vnext/text_pretrain/labels_bank_finetune_osm_qwen8_clean.py launch labels_bank_osm_finetune_v1_3pub_qwen8_clean \
        ai2/saturn --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_bank_finetune_clean as bank  # noqa: E402
import labels_finetune as base  # noqa: E402
from labels_finetune_clean import build_model_config as clean_model_config  # noqa: E402
from osm_labels import (  # noqa: E402
    QWEN8_DIM,
    QWEN8_NO_CAPTIONS,
    VOCAB_QWEN8,
    with_osm_labels,
)

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """labels_finetune_clean.py's model on the Qwen8 vocabulary with the OSM names."""
    config = clean_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.label_vocab_dir = VOCAB_QWEN8
    config.text_head_config.embeddings_dir = QWEN8_NO_CAPTIONS
    config.text_head_config.text_dim = QWEN8_DIM
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """labels_bank_finetune_clean.py's datasets with the OSM label store."""
    return with_osm_labels(bank.build_dataset_config(common), VOCAB_QWEN8)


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
