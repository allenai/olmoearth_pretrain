r"""text.py with the GPT-6.1 captions (images + labels + metadata), clean split.

Captions: piperbots/2026-12-16-piperw-captions (store.py builds store/ and store_clean/;
emb_gemma/ is embeddinggemma-300m over store/). Held-out classes are blanked in store_clean,
held-out locations masked by the dataset (clean.py). Schedule: v1.3's 667,200 steps.

python scripts/vnext/text_pretrain/captions_clean.py launch captions_v1_3_gemma_clean ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import text as base  # noqa: E402
from clean import clean_dataset, clean_model  # noqa: E402

from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

_CAPTIONS = "/weka/dfive-default/agent/piperbots/2026-12-16-piperw-captions"
CLEAN_CAPTION_DIR = f"{_CAPTIONS}/store_clean"
CAPTION_EMBEDDINGS_DIR = f"{_CAPTIONS}/emb_gemma"


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """text.py's model on the new caption embeddings."""
    config = clean_model(base.build_model_config(common))
    assert config.text_head_config is not None
    config.text_head_config.embeddings_dir = CAPTION_EMBEDDINGS_DIR
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """text.py's dataset, held-out targets masked, captions from the new clean store."""
    config = clean_dataset(base.build_dataset_config(common))
    config.caption_dir = CLEAN_CAPTION_DIR
    return config


if __name__ == "__main__":
    main(
        common_components_builder=base.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=base.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=base.build_dataloader_config,
        trainer_config_builder=base.build_trainer_config,
        visualize_config_builder=base.build_visualize_config,
    )
