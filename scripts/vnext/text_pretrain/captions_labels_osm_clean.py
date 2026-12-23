r"""captions_labels_clean.py with ClipEarth's OSM categories in the label channel (full pretraining, 667,200 steps).

Differs from captions_labels_v1_3_gemma_clean_nobench only by the OSM label store on the pretraining windows and the
330 OSM names added to its EmbeddingGemma vocabulary (osm_labels.py); old label ids and vectors are unchanged.

python scripts/vnext/text_pretrain/captions_labels_osm_clean.py launch captions_labels_v1_3_gemma_osm_clean_nobench \
        ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent --trainer.callbacks.checkpointer.save_interval=25000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import captions_labels_clean as base  # noqa: E402
import text_mix  # noqa: E402
from osm_labels import VOCAB_GEMMA, with_osm_labels  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """captions_labels_clean.py's model on the vocabulary with the OSM names."""
    config = base.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.label_vocab_dir = VOCAB_GEMMA
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """captions_labels_clean.py's datasets with the OSM label store."""
    return with_osm_labels(base.build_dataset_config(common), VOCAB_GEMMA)


if __name__ == "__main__":
    main(
        common_components_builder=text_mix.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=text_mix.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=text_mix.build_dataloader_config,
        trainer_config_builder=text_mix.build_trainer_config,
        visualize_config_builder=text_mix.build_visualize_config,
    )
