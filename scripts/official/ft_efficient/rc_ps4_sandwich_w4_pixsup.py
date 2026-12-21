"""FT-first efficient model, round 4 run Splus: arm S_w4 with arm M's per-pixel supervision.

``rc_ps4_sandwich_w4.py`` (released recipe at a fixed patch size 4, sandwich ps4/ps8 encoder
with 4 x 4-token windows in the ps4 blocks) with ``max_location_queries`` 4096 instead of 512,
as in arm M (``rc_pixsup.py``): at a fixed patch size 4 the location-query patch size is drawn
among 1/2/4, and 10 m (per-pixel) queries are allowed on crops up to 64 px instead of 22 px, so
the pooler and supervision heads train at the per-pixel resolution fine-tuning uses. Arm M's
memory settings (expandable CUDA segments, chunked forward above 64 x 2048 location queries)
are kept. No mixed EMA target (arm P1 showed it does not help the sandwich). The branch carries
the FlexiPatchEmbed leak fix, which is a no-op at the native patch size.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4_sandwich_w4 import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_model_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4_sandwich_w4 import (
    build_dataloader_config as _s_build_dataloader_config,
)
from rc_ps4_sandwich_w4 import (
    build_train_module_config as _s_build_train_module_config,
)

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig
from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

MAX_LOCATION_QUERIES = 4096
MAX_FORWARD_LOCATION_QUERIES = 64 * 2048


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Arm S's dataloader with 4096 location queries."""
    config = _s_build_dataloader_config(common)
    assert config.min_patch_size == 4 and config.max_patch_size == 4
    config.max_location_queries = MAX_LOCATION_QUERIES
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm S's train module with the chunked forward for the largest batches."""
    config = _s_build_train_module_config(common)
    config.max_forward_location_queries = MAX_FORWARD_LOCATION_QUERIES
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
