"""FT-first efficient model, arm R8: the RELEASED OlmoEarth-v1_3-Base recipe at a fixed patch size 8.

The Hugging Face OlmoEarth-v1_3-Base weights were converted from
``gabrielt/v1_3_rc_ld1_pixtgt_pix512`` (script ``v1_3/ablations/rc_ld1_pixtgt_pix512.py``),
not from the ``regbtl`` run that ``v1_3/base.py`` (and arms A-H) reproduce. Relative to
``base.py`` the released run has:

* AttentionPooler depth 1 instead of 4;
* pixel-resolution MIM targets (``pixel_targets``, shared draw);
* per-pixel location queries in training: each rank batch draws a location-query patch
  size dividing its patch size, under a budget of 512 location queries per sample;
* ``rope_mixed_base`` 10000.0;
* NO sub-patch offset loss. ``v1_3/rc_ld1_pixtgt_offset_pix512.py`` is the later
  ``phase1`` variant (offset loss weight 1.0); its built config otherwise matches the
  released run field by field (checked 2026-12-09 against the run's
  ``step667200/config.json``: only pooler/perceiver renames, speed settings and eval /
  checkpoint callbacks differ), so this arm builds on it with the offset loss off.

This arm is that recipe at a fixed patch size 8 (the released-recipe analog of arm A,
``ps8.py``), with arm A's trainer: no in-loop evals, permanent checkpoints every
20,000 steps, all kept (``max_checkpoints=None``). Speed-only settings (cast-once bf16
Linear weights, reserved CPU cores, pinned main thread) come from the rc script; the
launch adds the NVMe H5 cache and rank-shared batch shapes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from ps8 import build_trainer_config as _ps8_build_trainer_config  # noqa: E402
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components,
    build_dataset_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_dataloader_config as _rc_build_dataloader_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_model_config as _rc_build_model_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_train_module_config as _rc_build_train_module_config,
)

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

PATCH_SIZE = 8
# The released run (v1_3_rc_ld1_pixtgt_pix512) had no sub-patch offset loss.
SUBPATCH_OFFSET_LOSS_WEIGHT = 0.0


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Released-recipe model (pooler depth 1, RoPE-mixed base 1e4) at a fixed patch size 8."""
    config = _rc_build_model_config(common)
    assert config.encoder_config.max_patch_size == 8
    # The train module requires the dataloader and model patch-size ranges to match.
    config.encoder_config.min_patch_size = PATCH_SIZE
    config.encoder_config.max_patch_size = PATCH_SIZE
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Released-recipe dataloader (512 location queries per sample) at a fixed patch size."""
    config = _rc_build_dataloader_config(common)
    config.min_patch_size = PATCH_SIZE
    config.max_patch_size = PATCH_SIZE
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Released-recipe train module (pixel targets), offset loss off."""
    config = _rc_build_train_module_config(common)
    config.subpatch_offset_loss_weight = SUBPATCH_OFFSET_LOSS_WEIGHT
    return config


def build_trainer_config(common: CommonComponents):
    """Arm A's trainer (no in-loop evals, 20k permanent checkpoints), all checkpoints kept."""
    trainer_config = _ps8_build_trainer_config(common)
    trainer_config.callbacks["checkpointer"].max_checkpoints = None
    return trainer_config


def run(
    model_config_builder=build_model_config,
    train_module_config_builder=build_train_module_config,
    dataloader_config_builder=build_dataloader_config,
) -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=model_config_builder,
        train_module_config_builder=train_module_config_builder,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=dataloader_config_builder,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
