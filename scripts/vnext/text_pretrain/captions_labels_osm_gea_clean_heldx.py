r"""Round-2 from-scratch family-B arm: captions + labels (EmbeddingGemma) + OSM label store + GEA-17 point labels,
without the held-out-datasets eval's data, with the bank month-shift fix.

captions_labels_osm_clean.py on the Gemma vocabulary with the GEA names, plus gea_labels.with_gea_labels, every dataset
filtered by heldout_exclusion.py. Controls: captions_labels_v1_3_gemma_osm_clean_nobench (2 seeds, no GEA, no
exclusion, no month fix) and the published no-text v1.3 for downstream.

python scripts/vnext/text_pretrain/captions_labels_osm_gea_clean_heldx.py launch \
        captions_labels_v1_3_gemma_osm_gea_clean_heldx ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import captions_labels_osm_clean as arm  # noqa: E402
import text_mix  # noqa: E402
from gea_labels import VOCAB_GEMMA_GEA, with_gea_labels  # noqa: E402
from heldout_exclusion import with_heldout_exclusion  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The OSM arm's model on the Gemma vocabulary with the GEA names."""
    config = arm.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.label_vocab_dir = VOCAB_GEMMA_GEA
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """The OSM arm's datasets plus the GEA point windows, on the GEA vocabulary, without the held-out datasets."""
    config = with_gea_labels(arm.build_dataset_config(common), VOCAB_GEMMA_GEA)
    return with_heldout_exclusion(config)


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
