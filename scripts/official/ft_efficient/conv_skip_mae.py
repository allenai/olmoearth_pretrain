"""FT-first efficient model, arm C: arm B (``conv_skip.py``) plus pixel reconstruction.

Latent / contrastive objectives tend to favor linear probing, while pixel
reconstruction (MAE-style) tends to favor fine-tuning. This arm adds an auxiliary
reconstruction target on top of arm B: a per (modality, band set) linear head on the
decoder output of every masked Sentinel-2 / Sentinel-1 / Landsat token predicts the
normalized band values of the pixel that token is scored on (the pixel-target pixel,
so it goes through the same conv-skip-fused decoder query). Loss: SmoothL1 (beta 0.1,
as in the v1 MAE ablation) on decoder-masked tokens only, weighted MAE_LOSS_WEIGHT
against the latent loss.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conv_skip import build_model_config as _b_build_model_config  # noqa: E402
from conv_skip import (  # noqa: E402
    build_train_module_config as _b_build_train_module_config,
)
from ps8 import run  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.loss import LossConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

PIXEL_RECON_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
# 400-step smoke (weight 1): raw mae_loss 0.08 vs latent loss ~6, so weight 8 puts
# the weighted reconstruction loss at ~0.1x the latent loss.
MAE_LOSS_WEIGHT = 8.0
MAE_SMOOTH_L1_BETA = 0.1


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm B's model plus the pixel reconstruction head."""
    config = _b_build_model_config(common)
    config.pixel_recon_modalities = list(PIXEL_RECON_MODALITIES)
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm B's train module plus the pixel reconstruction loss."""
    config = _b_build_train_module_config(common)
    config.mae_loss_config = LossConfig(
        loss_config={
            "type": "mae",
            "loss_function": "SmoothL1Loss",
            "beta": MAE_SMOOTH_L1_BETA,
            "weight": MAE_LOSS_WEIGHT,
            "only_decode": True,
            "tokenization_config": common.tokenization_config,
        }
    )
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
    )
