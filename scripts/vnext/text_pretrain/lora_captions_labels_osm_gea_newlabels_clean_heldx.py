r"""lora_captions_labels_osm_gea_clean_heldx.py plus the E6 dense label products (new_labels.py), on their vocabulary.

Same LoRA recipe, captions, bank, OSM store, GEA-17 points and held-out-dataset exclusion, including the frozen final
test set (heldout_exclusion final=True, as in the control); adds the E6 windows
(LANDFIRE EVT, NALCMS CA+MX, NMD2023, DEA LC level 4; familyb/new_labels) and moves every dataset and the text head to
vocab_gemma_gea_new (vocab_gemma_gea + 941 E6 legend names, old ids unchanged). Control:
lora_captions_labels_osm_gea_clean_heldxf.py (captions_labels_osm_gea_lora_v1_3pub_gemma_clean_heldxf; for a
label_weight 0.03 comparison pass the same --model.text_head_config.label_weight=0.03 override to both).

python scripts/vnext/text_pretrain/lora_captions_labels_osm_gea_newlabels_clean_heldx.py launch \
        captions_labels_osm_gea_newlabels_lora_v1_3pub_gemma_clean_heldx ai2/jupiter --launch.num_gpus=8 \
        --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import ft_captions_labels_osm_gea_clean_heldx as gea_arm  # noqa: E402
import heldbench_finetune  # noqa: E402
from new_labels import VOCAB_GEMMA_GEA_NEW, with_new_labels  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The GEA arm's model on the vocabulary with the E6 names."""
    config = gea_arm.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.label_vocab_dir = VOCAB_GEMMA_GEA_NEW
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """The GEA arm's held-out- and final-set-excluded datasets plus the (already excluded) E6 windows, on the E6 vocab."""
    return with_new_labels(gea_arm.build_dataset_config(common, final=True))


if __name__ == "__main__":
    heldbench_finetune.run(build_model_config, build_dataset_config, use_lora=True)
