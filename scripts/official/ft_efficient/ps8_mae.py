"""FT-first efficient model, arm H: arm A (``ps8.py``) plus MAE patch reconstruction.

Arm C (``conv_skip_mae.py``) added a pixel reconstruction loss on top of the conv
skip path and pixel-resolution targets, and fine-tuned worse than arm A. This arm
isolates the reconstruction loss: arm A unchanged (patch size 8, no pixel targets,
no conv skip) plus the v1 MAE pieces.

* ``LatentMIMConfig.reconstructor_config``: a separate v1.2-style decoder (the base
  model's 4-block, 768-wide Predictor with 3D mixed RoPE, cross-attending the
  encoder's visible patch tokens; no AttentionPooler) reads the encoder latent, and a
  per (modality, band set) ``FlexiPatchReconstruction`` maps every decoder-masked
  Sentinel-2 / Sentinel-1 / Landsat token to its full 8x8 patch of normalized band
  values. The latent decoder (location tokens, projection target) is untouched.
* Loss: SmoothL1 (beta 0.1, as in arm C) on the decoder-masked pixels only, weighted
  ``MAE_LOSS_WEIGHT`` (6) against the latent loss (calibrated in a weight-1 smoke to put
  the weighted reconstruction loss at ~0.1x the latent loss, arm C's ratio).
* Checkpoints: permanent every 20,000 steps with ``max_checkpoints=None``.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ps8 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_visualize_config,
)
from ps8 import build_model_config as _ps8_build_model_config  # noqa: E402
from ps8 import (
    build_train_module_config as _ps8_build_train_module_config,  # noqa: E402
)
from ps8 import build_trainer_config as _ps8_build_trainer_config  # noqa: E402
from v1_2.base import SPATIAL_POS_ENCODING  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.flexi_vit import ReconstructorConfig  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.loss import LossConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

RECON_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
# Weight-1 smoke (ft_eff_smoke_H_w1, steps 300-400): raw mae_loss ~0.10 vs latent loss ~6,
# so weight 6 puts the weighted reconstruction loss at ~0.1x the latent loss (arm C's ratio).
MAE_LOSS_WEIGHT = 6.0
MAE_SMOOTH_L1_BETA = 0.1


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm A's model plus a v1-style reconstructor (own decoder + patch heads)."""
    config = _ps8_build_model_config(common)
    recon_decoder = copy.deepcopy(config.decoder_config)
    recon_decoder.supported_modality_names = list(RECON_MODALITIES)
    recon_decoder.use_attention_pooler = False
    recon_decoder.pooler_dim = None
    recon_decoder.position_encoding = SPATIAL_POS_ENCODING
    recon_decoder.aux_output_head = False
    recon_decoder.conv_skip_dim = None
    config.reconstructor_config = ReconstructorConfig(
        decoder_config=recon_decoder,
        supported_modality_names=list(RECON_MODALITIES),
        max_patch_size=config.encoder_config.max_patch_size,
        tokenization_config=common.tokenization_config,
    )
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm A's train module plus the MAE reconstruction loss."""
    config = _ps8_build_train_module_config(common)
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


def build_trainer_config(common: CommonComponents):
    """Arm A's trainer, keeping every permanent checkpoint."""
    trainer_config = _ps8_build_trainer_config(common)
    trainer_config.callbacks["checkpointer"].max_checkpoints = None
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
