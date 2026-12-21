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

Memory (2026-12-09): the first full run OOMed in backward at steps ~970, ~1715 and
~3190 (68.5 GiB allocated + ~8 GiB reserved-but-unallocated, asking for 768 MiB = one
fp32 [64, 4096, 768] location-token tensor). Two fixes, neither changing the math:
expandable CUDA segments (no fragmentation), and a chunked model forward for rank
batches with more than ``MAX_FORWARD_LOCATION_QUERIES`` location queries
(``LatentMIMTrainModuleConfig.max_forward_location_queries``): the losses still see
the whole 64-sample batch, only the forward/backward activations are chunked.
"""

import os
import sys
from pathlib import Path

# Set before CUDA initializes (as distill_ps2.py and rc_pixsup_openset.py).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps8 import (  # noqa: E402
    build_train_module_config as _rc_build_train_module_config,
)

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

MAX_LOCATION_QUERIES = 4096
# Rank batches above this many location queries (64 samples x queries per sample) run
# the model forward in chunks. 1-GPU worst cases (every modality at every timestep):
# 69-70 GiB at 3600-4096 queries/sample, 50 GiB at 3136, 41 GiB at 2304. At 2048/sample
# ~4.9% of rank batches are chunked (2 chunks).
MAX_FORWARD_LOCATION_QUERIES = 64 * 2048


def build_dataloader_config(common) -> OlmoEarthDataLoaderConfig:
    """Released-recipe dataloader (random patch size 1-8) with 4096 location queries."""
    config = _rc_build_dataloader_config(common)
    assert config.min_patch_size == 1 and config.max_patch_size == 8
    config.max_location_queries = MAX_LOCATION_QUERIES
    return config


def build_train_module_config(common) -> LatentMIMTrainModuleConfig:
    """Released-recipe train module with the chunked forward for the largest batches."""
    config = _rc_build_train_module_config(common)
    config.max_forward_location_queries = MAX_FORWARD_LOCATION_QUERIES
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
