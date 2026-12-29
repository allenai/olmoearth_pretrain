r"""FEH with the E8 head: the same fresh text head, with the E6 data and the dataset-conditioned label set loss, trained on
top of different frozen encoders.

frozen_head_compare_clean_heldxf.py (FEH) with the E8 arm's head and data instead of the GEA arm's:
lora_captions_labels_osm_gea_newlabels_setloss_clean_heldx.py's model config (vocab_gemma_gea_new, label set loss
sigmoid at weight 0.03, label weight 0.03) and the E6 datasets (captions, bank, OSM store, GEA-17, the 4 E6 products,
held-out + final-set exclusion), frozen at ``model.frozen_backbone_weights`` with frozen.py's head-only schedule
(20k steps, lr 1e-3, 1k warmup). Asks whether the E8 head's gain holds without LoRA (published v1.3 stays unchanged,
so no downstream regression is possible) and whether it stacks with a caption-pretrained encoder.

python scripts/vnext/text_pretrain/frozen_head_setloss_clean_heldxf.py launch frozenhead_setloss_a_v13pub ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent '--launch.clusters=[ai2/jupiter,ai2/ceres]' \
        --model.frozen_backbone_weights=/weka/dfive-default/agent/piperbots/2026-11-10-piperw-terramesh-eval/hf_v1_3_base
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import lora_captions_labels_osm_gea_newlabels_clean_heldx as e6_arm  # noqa: E402
import lora_captions_labels_osm_gea_newlabels_setloss_clean_heldx as e8_arm  # noqa: E402
import text_mix  # noqa: E402
from frozen import build_train_module_config, freeze, shorten  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

LABEL_WEIGHT = 0.03


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The E8 arm's model and head, label weight 0.03, frozen at frozen_backbone_weights but for the head."""
    config = freeze(e8_arm.build_model_config(common))
    assert config.text_head_config is not None
    config.text_head_config.label_weight = LABEL_WEIGHT
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """The E6 arm's datasets (already clean of the held-out datasets and the frozen final test set)."""
    return e6_arm.build_dataset_config(common)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """text_mix.py's trainer, run for the head-only schedule."""
    return shorten(text_mix.build_trainer_config(common))


if __name__ == "__main__":
    main(
        common_components_builder=text_mix.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=text_mix.build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=text_mix.build_visualize_config,
    )
