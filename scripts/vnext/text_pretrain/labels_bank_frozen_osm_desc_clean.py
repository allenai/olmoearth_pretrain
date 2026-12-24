r"""labels_bank_frozen_osm_clean.py with description-augmented label targets (vocab_qwen8_desc).

Same names and ids as VOCAB_QWEN8; each target vector mixes the name's embedding with the mean embedding of its Gemini
visual descriptions (0.5/0.5, Qwen3-Embedding-8B "query"). Both the model's and the datasets' label_vocab_dir use it.

labels_bank_frozen_osm_clean.py's docstring follows.

labels_bank_frozen_clean.py on the Qwen8 vocabulary, with ClipEarth's OSM categories in the label channel.

Family B: the frozen published v1.3 and only the text head trains (20k steps), on the clean split and the open-set bank.
Differs from labels_bank_frozen_qwen8_clean (launched with the Qwen8 vocabulary as overrides) only by the OSM label
store on the pretraining windows and the 330 OSM names added to the vocabulary (osm_labels.py).

python scripts/vnext/text_pretrain/labels_bank_frozen_osm_desc_clean.py launch labels_bank_frozen_qwen8_osm_desc_clean ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_bank_frozen_clean as bank  # noqa: E402
import labels_frozen_clean as base  # noqa: E402
import text_mix_frozen  # noqa: E402
from osm_labels import (  # noqa: E402
    QWEN8_DIM,
    QWEN8_NO_CAPTIONS,
    VOCAB_QWEN8_DESC,
    with_osm_labels,
)

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """labels_frozen_clean.py's model on the description-augmented Qwen8 vocabulary with the OSM names."""
    config = base.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.label_vocab_dir = VOCAB_QWEN8_DESC
    config.text_head_config.embeddings_dir = QWEN8_NO_CAPTIONS
    config.text_head_config.text_dim = QWEN8_DIM
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """labels_bank_frozen_clean.py's datasets with the OSM label store, on the description-augmented vocabulary."""
    return with_osm_labels(bank.build_dataset_config(common), VOCAB_QWEN8_DESC)


if __name__ == "__main__":
    main(
        common_components_builder=text_mix_frozen.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=text_mix_frozen.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=text_mix_frozen.build_dataloader_config,
        trainer_config_builder=text_mix_frozen.build_trainer_config,
        visualize_config_builder=text_mix_frozen.build_visualize_config,
    )
