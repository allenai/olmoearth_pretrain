"""FT-first efficient model, arm B: arm A (``ps8.py``) plus a conv skip path.

A patch-size-8 ViT sees the scene at 80 m. To keep fine detail, the encoder gets a
small pixel-resolution conv stem (``olmoearth_pretrain/nn/conv_skip.py``):

* per modality (Sentinel-2, Sentinel-1, Landsat), the masked mean and standard
  deviation of every band over the timesteps where its token is encoder-VISIBLE
  (masked and missing inputs never enter), plus the visible-time fraction; a 2-layer
  3x3 conv on that summary, averaged over the modalities visible at each pixel, gives
  a 10 m feature map. One conv pass per modality instead of one per timestep keeps
  the stem cheap at inference (per-timestep information still flows through the
  tokens);
* pixel-resolution MIM targets (``pixel_targets``, as in Josiah's RC recipe): each
  token cell is scored on one uniformly drawn pixel, and the decoder query of every
  masked token in that cell is placed at that pixel (RoPE shift) and gets a
  projection of the conv features read at that pixel added to it. The decoder's
  prediction for that pixel thus fuses token context (cross-attention to the
  location tokens) with local pixel features, and the conv stem trains through it.

Fine-tuning reuses ``encoder.conv_skip`` for per-pixel features in a U-Net-style head
(see the INTERFACE.md in the agent session folder).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ps8 import build_model_config as _ps8_build_model_config  # noqa: E402
from ps8 import (
    build_train_module_config as _ps8_build_train_module_config,  # noqa: E402
)
from ps8 import run  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.conv_skip import ConvSkipConfig  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

CONV_SKIP_HIDDEN_DIM = 64
CONV_SKIP_OUT_DIM = 64


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm A's model plus the encoder conv skip path and decoder conv queries."""
    config = _ps8_build_model_config(common)
    config.encoder_config.conv_skip_config = ConvSkipConfig(
        hidden_dim=CONV_SKIP_HIDDEN_DIM, out_dim=CONV_SKIP_OUT_DIM
    )
    config.decoder_config.conv_skip_dim = CONV_SKIP_OUT_DIM
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm A's train module with pixel-resolution targets."""
    config = _ps8_build_train_module_config(common)
    config.pixel_targets = True
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
    )
