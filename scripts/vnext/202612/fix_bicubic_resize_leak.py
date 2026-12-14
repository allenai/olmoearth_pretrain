"""Released v1.3 recipe with the bicubic-resize leak in the patch embedding fixed.

**The leak.** v1.3 trains at random patch sizes 1..8 with a base patch size of 8. Below
8, ``FlexiPatchEmbed`` resizes the WHOLE image (bicubic, antialiased) and then cuts it
into 8x8 patches. The interpolation kernel reads across patch borders, so the embedding
of a visible token contains border pixels of its neighbours, including neighbours that
are masked and are being predicted.

**The fix.** ``EncoderConfig.per_patch_resize=True``: cut the image into p x p patches
first and resize each patch to 8x8 on its own, so no pixel outside a patch reaches its
embedding. The option is off by default because the released weights were trained with
the whole-image resize; a model trained with it on must be run with it on.

**The recipe.** Everything else is the released v1.3 Base run
(``v1_3_rc_ld1_pixtgt_pix512``). ``scripts/official/v1_3/base.py`` is the earlier
``regbtl`` recipe, so the release settings are applied here on top of it:

* attention pooler depth 1 (base: 4);
* mixed RoPE base 10000 on the encoder and decoder (the v1.2 config moved to 10);
* per-pixel location queries with a 512-query budget per sample;
* pixel MIM targets;
* every permanent checkpoint kept (the 80k in-loop eval jobs read 5k-step saves).

Run ``ft_eff_RLF_rc_release_leakfix`` (W&B project ``2026_12_05_ft_efficient``, 667,200
steps) trained this model. Against the released checkpoint:

* fine-tuning, mean of 8 tasks: .638 +- .005 at patch size 4 and .590 +- .001 at patch
  size 8 (mean and standard deviation over 3 fine-tuning seeds), vs .630 and .578 for
  the release (1 fine-tuning seed). With seed 42 on both sides it is .642 / .591 vs
  .630 / .578. The release's seed spread was not measured, so the gain (+.008 / +.012)
  is likely but not proven;
* kNN / linear probes, mean of 32 tasks: level (.655 vs .655), one evaluation each.

Both sides are a single pretraining run.
"""

import importlib
import sys
from pathlib import Path

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig
from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_base = importlib.import_module("scripts.official.v1_3.base")

build_common_components = _base.build_common_components
build_dataset_config = _base.build_dataset_config
build_visualize_config = _base.build_visualize_config

# In-loop eval jobs rebuild the model from this module.
MODULE_PATH = "scripts/vnext/202612/fix_bicubic_resize_leak.py"

# --- released v1.3 settings that differ from scripts/official/v1_3/base.py ---------------
POOLER_DEPTH = 1
ROPE_MIXED_BASE = 10000.0
# Per-sample location-query budget: the dataloader draws a location-query patch size
# per batch whose query count fits it.
MAX_LOCATION_QUERIES = 512


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The released v1.3 model with the per-patch resize in the patch embedding."""
    config = _base.build_model_config(common)
    encoder_config = config.encoder_config
    decoder_config = config.decoder_config

    pooler_config = encoder_config.attention_pooler_config
    assert pooler_config is not None
    pooler_config.pooler_depth = POOLER_DEPTH
    encoder_config.rope_mixed_base = ROPE_MIXED_BASE
    decoder_config.rope_mixed_base = ROPE_MIXED_BASE

    # The leak fix.
    encoder_config.per_patch_resize = True
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """v1.3 dataloader with per-pixel location queries."""
    config = _base.build_dataloader_config(common)
    config.max_location_queries = MAX_LOCATION_QUERIES
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """v1.3 train module with pixel MIM targets."""
    config = _base.build_train_module_config(common)
    config.pixel_targets = True
    return config


def build_trainer_config(common: CommonComponents):
    """v1.3 trainer; in-loop evals rebuild this module; all checkpoints kept."""
    config = _base.build_trainer_config(common)
    config.callbacks["checkpointer"].max_checkpoints = None
    return _base.set_student_loop_evals(config, MODULE_PATH)


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
