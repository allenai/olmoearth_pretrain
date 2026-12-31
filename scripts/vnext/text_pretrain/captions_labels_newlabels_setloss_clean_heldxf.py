r"""E18: from-scratch v1.3 pretraining with captions + labels + the E6 label products and the E8 label set loss.

Asks whether the dataset-conditioned label set loss (E8, nn/text_alignment.py label_set_alignment_loss), put inside
from-scratch pretraining, gives a better encoder for a text head. Design and pre-declared decision rule:
familyb/e18_setloss_pretrain/DESIGN.md in the piper-text-work session folder.

Recipe = captions_labels_clean.py (text_mix.py's v1.3 model, 667,200-step schedule and trainer; GPT-6.1 clean captions;
per-pixel WorldCover / CDL / WorldCereal / OSM-raster labels on the pretraining windows; the benchmark-free open-set
bank), plus:

* the four E6 dense label products (new_labels.py: LANDFIRE EVT, NALCMS CA+MX, NMD2023, DEA LC level 4) as one more
  dataset, and every dataset and the head on vocab_gemma_gea_new (old ids unchanged);
* heldout_exclusion final=True: every dataset reads only samples clean of the held-out datasets AND the frozen final
  test set (the E6 filter file already is);
* the S* head weights (the best frozen-head recipe, familyb/frozen_head_compare/NOTES.md): label_weight 0.01,
  label_set_weight 1.0, label_set_loss "sigmoid", label_set_init_bias 0 (legends.json next to the vocabulary).

No ClipEarth OSM label store and no GEA-17 points: round 2 (captions + labels + OSM store + GEA from scratch) gave a
worse encoder for a text head (FEH f - b: -0.020 macro-F1, -0.080 AP).

build_common_components and build_train_module_config are module-level, so checkpoint_sweep_evals.py (downstream evals)
can use this script directly without an eval wrapper.

python scripts/vnext/text_pretrain/captions_labels_newlabels_setloss_clean_heldxf.py launch \
        captions_labels_newlabels_setloss_v1_3_gemma_clean_heldxf_lw0.01_sw1 ai2/jupiter --launch.num_gpus=8 \
        --launch.priority=urgent '--launch.clusters=[ai2/jupiter,ai2/ceres]' --launch.follow=false \
        --trainer.callbacks.checkpointer.save_interval=25000 --trainer.callbacks.wandb.project=2026_12_23_text_work
(seed 2: name suffix _seed2 and --init_seed=2 --data_loader.seed=2)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import captions_labels_clean as base  # noqa: E402
from heldout_exclusion import with_heldout_exclusion  # noqa: E402
from new_labels import VOCAB_GEMMA_GEA_NEW, with_new_labels  # noqa: E402
from text_mix import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

LABEL_WEIGHT = 0.01
LABEL_SET_WEIGHT = 1.0

__all__ = [
    "build_common_components",
    "build_dataloader_config",
    "build_dataset_config",
    "build_model_config",
    "build_train_module_config",
    "build_trainer_config",
    "build_visualize_config",
]


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """captions_labels_clean.py's model on vocab_gemma_gea_new with the S* label and set-loss weights."""
    config = base.build_model_config(common)
    head = config.text_head_config
    assert head is not None
    head.label_vocab_dir = VOCAB_GEMMA_GEA_NEW
    head.label_weight = LABEL_WEIGHT
    head.label_set_weight = LABEL_SET_WEIGHT
    head.label_set_loss = "sigmoid"
    head.label_set_init_bias = 0.0
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """Captions + pretraining labels + nobench bank, held-out and final-set excluded, plus the E6 products."""
    config = with_heldout_exclusion(base.build_dataset_config(common), final=True)
    return with_new_labels(config)


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
