"""FT-first efficient model, arm M: the RELEASED v1.3 recipe with a 4096 location-query budget.

The released OlmoEarth-v1_3-Base recipe (see ``rc_ps8.py``: pooler depth 1, pixel
targets, RoPE-mixed base 1e4, no sub-patch offset loss) at its original random patch
size 1-8, with arm A's trainer, but with ``max_location_queries`` 4096 instead of 512.

Each rank batch draws its location-query patch size uniformly among the divisors s of
its patch size with ``(crop_px / s)^2 <= budget`` (or s = patch size). With 512, 10 m
(s = 1) location queries only occur on crops up to 22 px; with 4096 they are allowed on
crops up to 64 px, and ~41% of rank batches draw s = 1. At s = 1 every location query
is one pixel and the supervision heads score each pixel from its own query, so the
pooler and heads train at the per-pixel resolution fine-tuning uses. No extra pass and
no sampler reweighting; the supervision heads and losses are as released.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_dataloader_config as _rc_build_dataloader_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_model_config,
)
from rc_ps8 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402

MAX_LOCATION_QUERIES = 4096


def build_dataloader_config(common) -> OlmoEarthDataLoaderConfig:
    """Released-recipe dataloader (random patch size 1-8) with 4096 location queries."""
    config = _rc_build_dataloader_config(common)
    assert config.min_patch_size == 1 and config.max_patch_size == 8
    config.max_location_queries = MAX_LOCATION_QUERIES
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        dataloader_config_builder=build_dataloader_config,
    )
