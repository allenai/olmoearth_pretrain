r"""labels_bank_frozen_osm_clean.py plus joer's GEA-17 point labels (family A's category names) as a third dataset.

Family B: the frozen published v1.3 and only the text head trains (20k steps), on the clean split, the open-set bank
and the pretraining windows with the OSM label store. Differs from labels_bank_frozen_qwen8_osm_clean (control, 2
seeds) only by the GEA point windows (gea_labels.py: 614,633 samples with a label that survives the holdout) and the
719 GEA names added to the vocabulary (old ids and vectors unchanged).

python scripts/vnext/text_pretrain/labels_bank_frozen_osm_gea_clean.py launch labels_bank_frozen_qwen8_osm_gea_clean \
        ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent '--launch.clusters=[ai2/jupiter,ai2/ceres]'
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_bank_frozen_clean as bank  # noqa: E402
import labels_bank_frozen_osm_clean as osm_arm  # noqa: E402
import text_mix_frozen  # noqa: E402
from gea_labels import VOCAB_QWEN8_GEA, with_gea_labels  # noqa: E402
from osm_labels import with_osm_labels  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The OSM arm's model on the Qwen8 vocabulary with the GEA names."""
    config = osm_arm.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.label_vocab_dir = VOCAB_QWEN8_GEA
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """The OSM arm's datasets plus the GEA point windows, all on the GEA vocabulary."""
    config = with_osm_labels(bank.build_dataset_config(common), VOCAB_QWEN8_GEA)
    return with_gea_labels(config, VOCAB_QWEN8_GEA)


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
