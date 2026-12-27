r"""ft_captions_labels_osm_clean_heldx.py plus the GEA-17 point windows (EmbeddingGemma vocabulary with the GEA names).

captions_labels_osm_clean.py's data and head + gea_labels.with_gea_labels, fine-tuned from the published v1.3, with every
dataset filtered by heldout_exclusion.py (and the loader's bank month-shift fix). Control:
captions_labels_osm_finetune_v1_3pub_gemma_clean_heldx (same without GEA).

python scripts/vnext/text_pretrain/ft_captions_labels_osm_gea_clean_heldx.py launch \
        captions_labels_osm_gea_finetune_v1_3pub_gemma_clean_heldx ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import captions_labels_osm_clean as arm  # noqa: E402
import heldbench_finetune  # noqa: E402
from gea_labels import VOCAB_GEMMA_GEA, with_gea_labels  # noqa: E402
from heldout_exclusion import with_heldout_exclusion  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The OSM arm's model on the Gemma vocabulary with the GEA names."""
    config = arm.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.label_vocab_dir = VOCAB_GEMMA_GEA
    return config


def build_dataset_config(
    common: CommonComponents, final: bool = False
) -> OlmoEarthConcatDatasetConfig:
    """The OSM arm's datasets plus the GEA point windows, on the GEA vocabulary, without the held-out datasets.

    With ``final``, also without the frozen final test set.
    """
    config = with_gea_labels(arm.build_dataset_config(common), VOCAB_GEMMA_GEA)
    return with_heldout_exclusion(config, final=final)


if __name__ == "__main__":
    heldbench_finetune.run(build_model_config, build_dataset_config)
