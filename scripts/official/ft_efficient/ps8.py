"""FT-first efficient model, arm A: the OlmoEarth v1.3 recipe at a fixed patch size 8.

v1.3 draws a patch size uniformly from 1..8 per batch; downstream we usually
fine-tune at patch size 4 (and v1.2/v1.3 often do better at 2). This arm puts all
pretraining capacity at patch size 8 (80 m tokens): 4x fewer spatial tokens than
patch size 4, so fine-tuning and inference run much faster. Arms B
(``conv_skip.py``) and C (``conv_skip_mae.py``) add a pixel-resolution conv skip
path (and a pixel-reconstruction auxiliary loss) on top of this one.

Everything else is ``scripts/official/v1_3/base.py`` (objective, masking,
supervision heads, AttentionPooler, student, data, optimizer, batch 512, 300 epochs
= 667,200 steps), except:

* ``rope_mixed_base`` 10000.0 for encoder and decoder: the value the shipped v1.3
  run trained with (``base.py`` inherits 10.0 from ``v1_2/base.py``).
* Speed-only settings from ``josiah/v1_3-speedups`` (same losses and gradients):
  cast-once bf16 Linear weights, reserved CPU cores per rank with the main thread
  pinned. The launch adds the NVMe H5 cache and rank-shared batch shapes.
* No in-loop evals: the v1.3 student evals run at patch size 1, which a fixed
  patch-size-8 model never trains on. Checkpoints are scored by separate
  fine-tuning jobs instead.
* Permanent checkpoints every 20,000 steps (kept: the checkpointer only prunes
  ephemeral ones), so steps 200k, 400k and the final step all persist.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from v1_2.base import build_trainer_config as _v1_2_build_trainer_config  # noqa: E402
from v1_3.base import (  # noqa: E402
    build_common_components,
    build_dataset_config,
    build_visualize_config,
)
from v1_3.base import (
    build_dataloader_config as _v1_3_build_dataloader_config,  # noqa: E402
)
from v1_3.base import build_model_config as _v1_3_build_model_config  # noqa: E402
from v1_3.base import (  # noqa: E402
    build_train_module_config as _v1_3_build_train_module_config,
)

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

PATCH_SIZE = 8
ROPE_MIXED_BASE = 10000.0
WANDB_PROJECT = "2026_12_05_ft_efficient"
PERMANENT_SAVE_INTERVAL = 20000


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """v1.3 model with the shipped RoPE-mixed base."""
    config = _v1_3_build_model_config(common)
    config.encoder_config.rope_mixed_base = ROPE_MIXED_BASE
    config.decoder_config.rope_mixed_base = ROPE_MIXED_BASE
    assert config.encoder_config.max_patch_size == PATCH_SIZE
    # The train module requires the dataloader and model patch-size ranges to match.
    config.encoder_config.min_patch_size = PATCH_SIZE
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """v1.3 dataloader at a fixed patch size 8."""
    config = _v1_3_build_dataloader_config(common)
    config.min_patch_size = PATCH_SIZE
    config.max_patch_size = PATCH_SIZE
    # Speed only (same batches): keep dataloader workers off 3 cores per rank and pin
    # the training process's main thread there (josiah/v1_3-speedups).
    config.reserved_cores_per_rank = 3
    config.pin_main_thread = True
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """v1.3 train module with cast-once bf16 Linear weights (speed only)."""
    config = _v1_3_build_train_module_config(common)
    config.cast_linear_weights_once = True
    return config


def build_trainer_config(common: CommonComponents):
    """v1.2/v1.3 trainer without in-loop evals, 20k permanent checkpoints."""
    trainer_config = _v1_2_build_trainer_config(common)
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.callbacks["checkpointer"].save_interval = PERMANENT_SAVE_INTERVAL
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
