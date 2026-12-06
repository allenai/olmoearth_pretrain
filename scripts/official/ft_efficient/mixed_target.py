"""FT-first efficient model, arm E: v1.3 with a mixed latent target.

v1.3 predicts a single latent target: the frozen initial projection of the masked
tokens (``projection_only_target``). That target is stable but shallow. This arm
adds a second, deeper target and weights the two equally:

* the v1.3 frozen-projection target, predicted by the decoder's ``to_output_embed``;
* the full-depth tokens of an EMA copy of the encoder (``ema_target_encoder``; decay
  ramped linearly from 0.999 to 1.0 over training), run on the unmasked sample
  restricted to the encoder input modalities (the decode-only maps are never encoder
  inputs), predicted by a second decoder output projection (``to_aux_output_embed``,
  sharing the decoder trunk).

Both use the v1.3 loss (``modality_patch_discrimination_masked_negatives_vec``);
the EMA term has weight 1.0. The projection term keeps the representation anchored,
so the EMA target cannot collapse it.

Everything else is the v1.3 recipe at its uniform 1..8 patch sizes, with arm A's
other changes (``ps8.py``: shipped RoPE-mixed base, josiah's speed settings, no
in-loop evals, 20k permanent checkpoints). The EMA encoder is training-only; FT and
inference load ``encoder`` as for v1.3.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ps8 import (  # noqa: E402
    ROPE_MIXED_BASE,
    _v1_3_build_dataloader_config,
    _v1_3_build_model_config,
    run,
)
from ps8 import (
    build_train_module_config as _ps8_build_train_module_config,  # noqa: E402
)
from v1_2.base import ONLY_DECODE_MODALITIES  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

EMA_TARGET_DECAY = (0.999, 1.0)
EMA_TARGET_LOSS_WEIGHT = 1.0


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """v1.3 model (shipped RoPE base) plus the EMA target encoder and aux head."""
    config = _v1_3_build_model_config(common)
    config.encoder_config.rope_mixed_base = ROPE_MIXED_BASE
    config.decoder_config.rope_mixed_base = ROPE_MIXED_BASE
    config.ema_target_encoder = True
    config.decoder_config.aux_output_head = True
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """v1.3 dataloader (patch sizes 1..8) with arm A's speed settings."""
    config = _v1_3_build_dataloader_config(common)
    config.reserved_cores_per_rank = 3
    config.pin_main_thread = True
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm A's train module plus the EMA-target loss."""
    config = _ps8_build_train_module_config(common)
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
