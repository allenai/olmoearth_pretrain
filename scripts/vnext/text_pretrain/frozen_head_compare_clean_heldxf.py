r"""Frozen-encoder head comparison (FEH): the same fresh text head trained on top of different frozen encoders.

Asks whether text in pretraining makes the ENCODER better for text: every encoder is frozen and gets the same new
head, data and schedule, so the head's scores differ only through the encoder. The arm is the frozen twin of the
GEA fine-tune arm (ft_captions_labels_osm_gea_clean_heldx.py: captions + labels + OSM + GEA-17, EmbeddingGemma
vocabulary with the GEA names) with

* every dataset filtered clean of the held-out datasets AND the frozen final test set (heldout_exclusion final=True);
* label_weight LABEL_WEIGHT (0.03, the best so far);
* frozen.py's head-only schedule (20k steps, lr 1e-3, 1k warmup) and frozen backbone (only text_head.* trains).

The encoder is ``model.frozen_backbone_weights``, a released-layout directory (weights.pth). It defaults to the
published v1.3 (frozen.PUBLISHED_WEIGHTS); pass another with ``--model.frozen_backbone_weights=<dir>``. Trainer
checkpoints (distcp) do not load there: convert them with convert_frozen_encoder.py (text head dropped, LoRA merged).
Encoders and launch commands: familyb/frozen_head_compare/NOTES.md in the session folder.

python scripts/vnext/text_pretrain/frozen_head_compare_clean_heldxf.py launch frozenhead_a_v13pub ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent '--launch.clusters=[ai2/jupiter,ai2/ceres]' \
        --model.frozen_backbone_weights=/weka/dfive-default/agent/piperbots/2026-11-10-piperw-terramesh-eval/hf_v1_3_base
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import text_mix  # noqa: E402
from frozen import build_train_module_config, freeze, shorten  # noqa: E402
from ft_captions_labels_osm_gea_clean_heldx import (  # noqa: E402
    build_dataset_config as gea_dataset_config,
)
from ft_captions_labels_osm_gea_clean_heldx import (  # noqa: E402
    build_model_config as gea_model_config,
)
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

LABEL_WEIGHT = 0.03


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The GEA arm's model and head, label weight 0.03, frozen at frozen_backbone_weights but for the head."""
    config = freeze(gea_model_config(common))
    assert config.text_head_config is not None
    config.text_head_config.label_weight = LABEL_WEIGHT
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """The GEA arm's datasets, clean of the held-out datasets and the frozen final test set."""
    return gea_dataset_config(common, final=True)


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
