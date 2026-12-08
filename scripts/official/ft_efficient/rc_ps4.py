"""FT-first efficient model, arm R4: the RELEASED OlmoEarth-v1_3-Base recipe at a fixed patch size 4.

Arm R8 (``rc_ps8.py``: the released run's recipe, offset loss off, arm A's trainer) at a
native, fixed patch size 4 (``max_patch_size`` 4, so the encoder never resizes its patch
kernels), as arm D (``ps4.py``) does for the regbtl recipe. Same 3072-token budget and
512 location queries per sample. This is the control for the token-reallocation arms
(temporal grouping / modality fusion at patch size 4).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps8 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps8 import build_dataloader_config as _r8_build_dataloader_config  # noqa: E402
from rc_ps8 import build_model_config as _r8_build_model_config  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

PATCH_SIZE = 4


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm R8's model with a native, fixed patch size 4."""
    config = _r8_build_model_config(common)
    config.encoder_config.min_patch_size = PATCH_SIZE
    config.encoder_config.max_patch_size = PATCH_SIZE
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Arm R8's dataloader at a fixed patch size 4."""
    config = _r8_build_dataloader_config(common)
    config.min_patch_size = PATCH_SIZE
    config.max_patch_size = PATCH_SIZE
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        dataloader_config_builder=build_dataloader_config,
    )
