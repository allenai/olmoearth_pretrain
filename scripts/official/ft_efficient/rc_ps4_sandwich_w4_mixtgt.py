"""FT-first efficient model, arm P1: arm S (sandwich, windowed ps4 blocks) with arm E's mixed target.

``rc_ps4_sandwich_w4.py`` (the launched arm S) plus arm E's second latent target
(``mixed_target.py``):

* the released recipe's frozen-projection target (pixel targets: one drawn pixel per
  token cell), predicted by the decoder's ``to_output_embed``;
* the full-depth tokens of an EMA copy of the sandwich encoder (``ema_target_encoder``;
  decay ramped linearly from 0.999 to 1.0), run on the unmasked sample restricted to the
  encoder input modalities and without its AttentionPooler, predicted per token cell by a
  second decoder output projection (``to_aux_output_embed``) with weight 1.0.

Everything else is arm S. The EMA encoder is training-only; FT and inference load
``encoder`` as for arm S.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rc_ps4_sandwich_w4 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4_sandwich_w4 import build_model_config as _s_build_model_config  # noqa: E402
from rc_ps4_sandwich_w4 import (  # noqa: E402
    build_train_module_config as _s_build_train_module_config,
)
from v1_2.base import ONLY_DECODE_MODALITIES  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

EMA_TARGET_DECAY = (0.999, 1.0)
EMA_TARGET_LOSS_WEIGHT = 1.0


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm S's model plus the EMA target encoder and the decoder aux head."""
    config = _s_build_model_config(common)
    config.ema_target_encoder = True
    config.decoder_config.aux_output_head = True
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm S's train module plus the EMA-target loss."""
    config = _s_build_train_module_config(common)
    config.ema_target_decay = EMA_TARGET_DECAY
    config.ema_target_loss_weight = EMA_TARGET_LOSS_WEIGHT
    config.ema_target_modalities = [
        m for m in common.training_modalities if m not in ONLY_DECODE_MODALITIES
    ]
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
