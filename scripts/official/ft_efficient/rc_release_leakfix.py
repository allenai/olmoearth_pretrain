"""FT-first efficient model, arm RLF: the RELEASED OlmoEarth-v1_3-Base recipe, with the patch-embed leak fixed.

Same recipe as the released run ``gabrielt/v1_3_rc_ld1_pixtgt_pix512`` (see ``rc_ps8.py``
for how it is derived from ``v1_3/rc_ld1_pixtgt_offset_pix512.py``): random patch size
1-8, per-pixel location queries under a 512-per-sample budget, AttentionPooler depth 1,
pixel targets, RoPE-mixed base 1e4 and no sub-patch offset loss. Unlike R8/R4 the patch
size is NOT fixed.

The one change is in the code, not the config: on this branch ``FlexiPatchEmbed`` resizes
each patch to the base patch size on its own. The released run resized the whole image
below patch size 8, so masked neighbours' pixels leaked into visible tokens. With arm A's
trainer (no in-loop evals, permanent checkpoints every 20,000 steps, all kept).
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
from rc_ps8 import _rc_build_dataloader_config, _rc_build_model_config  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Released-recipe model (pooler depth 1, RoPE-mixed base 1e4), random patch size 1-8."""
    config = _rc_build_model_config(common)
    assert config.encoder_config.min_patch_size == 1
    assert config.encoder_config.max_patch_size == 8
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Released-recipe dataloader: random patch size 1-8, 512 location queries per sample."""
    config = _rc_build_dataloader_config(common)
    assert config.min_patch_size == 1 and config.max_patch_size == 8
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        dataloader_config_builder=build_dataloader_config,
    )
