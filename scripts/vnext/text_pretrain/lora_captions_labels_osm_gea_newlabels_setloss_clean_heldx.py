r"""lora_captions_labels_osm_gea_newlabels_clean_heldx.py (E6) plus the dataset-conditioned label set loss (E8).

Same LoRA recipe, data (captions, bank, OSM store, GEA-17, E6 products), vocabulary (vocab_gemma_gea_new) and
held-out + final-set exclusion as the E6 arm. The text head adds the label set loss (nn/text_alignment.py,
label_set_alignment_loss): every (sample, channel, label) group is also scored, with a per-pair sigmoid and a learned
bias, against the other names of its own source legend only (vocab_gemma_gea_new/legends.json: 228 legends = the
pretraining label layers WorldCover / CDL / WorldCereal / OSM, 175 open-set bank slugs, 45 GEA datasets and the 4 E6
products, each from the samples the run's filter files keep; clean-split held names removed; built by
familyb/setloss/scripts/build_legends.py). Positive and mean-negative terms weigh equally per group; groups whose
legend has no other name add nothing. familyb/setloss/NOTES.md in the piper-text-work session has the design.

Declared before any result (2026-12-28): label_set_weight = 0.03 = the label weight of the recipe it extends, passed
at launch as --model.text_head_config.label_weight=0.03 (the E6 + lw0.03 runs). Reasoning: the per-logit gradients of
the balanced sigmoid are of the same size as the softmax label loss's, and its value is ~1.4 at the start against ~7
for the softmax over ~1k candidates, so equal weights make the set term a sizeable but secondary label signal and
leave the caption:label balance that lw0.03 picked close to where it was. label_set_loss = "sigmoid",
label_set_init_bias = 0. Control: the E6 + lw0.03 runs (captions_labels_osm_gea_newlabels_lora_v1_3pub_gemma_clean_heldxf
_lw0.03, seeds 0 and 2), same filters and seeds.

python scripts/vnext/text_pretrain/lora_captions_labels_osm_gea_newlabels_setloss_clean_heldx.py launch \
        captions_labels_osm_gea_newlabels_setloss_lora_v1_3pub_gemma_clean_heldxf_lw0.03 ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent --launch.clusters=[ai2/jupiter,ai2/ceres] --launch.follow=false \
        --model.text_head_config.label_weight=0.03 --trainer.callbacks.wandb.project=2026_12_23_text_work
(seed 2: name suffix _seed2 and --init_seed=2 --data_loader.seed=2)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import heldbench_finetune  # noqa: E402
import lora_captions_labels_osm_gea_newlabels_clean_heldx as e6_arm  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

LABEL_SET_WEIGHT = 0.03


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The E6 arm's model with the label set loss (legends.json next to its vocabulary)."""
    config = e6_arm.build_model_config(common)
    head = config.text_head_config
    assert head is not None and head.label_vocab_dir == e6_arm.VOCAB_GEMMA_GEA_NEW
    head.label_set_weight = LABEL_SET_WEIGHT
    head.label_set_loss = "sigmoid"
    head.label_set_init_bias = 0.0
    return config


if __name__ == "__main__":
    heldbench_finetune.run(
        build_model_config, e6_arm.build_dataset_config, use_lora=True
    )
