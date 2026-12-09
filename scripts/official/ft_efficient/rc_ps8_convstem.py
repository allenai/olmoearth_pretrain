"""FT-first efficient model, arm N: arm R8 plus an overlapping strided conv stem.

Arm R8 (``rc_ps8.py``: the released v1.3 recipe at a fixed patch size 8) with a small
conv stem added to the Sentinel-2, Sentinel-1 and Landsat patch embeddings
(``EncoderConfig.conv_stem_channels``, see ``FlexiPatchEmbed``): three 3x3 stride-2
convs (64, 128, 256 channels, ReLU) and a 1x1 conv to the embedding width, added to the
existing patch projection. Each token then also sees a 15 px receptive field that
overlaps its neighbours, instead of only its own 8x8 pixels.

* The stem's last conv starts at zero, so the model starts exactly as arm R8 and the
  frozen projection target (a copy of the patch embeddings taken at init) is
  unchanged: its stem stays zero.
* Pixels of tokens the online encoder does not see are zeroed before the stem, so the
  overlapping receptive field cannot leak masked (decoder target) or missing tokens.
* Cost: about 0.57M parameters per modality (1.7M total, vs ~90M for the encoder) and
  ~14k MACs per pixel per timestep, vs ~49k for the existing per-pixel-MLP patch
  embedding.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps8 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps8 import build_model_config as _r8_build_model_config  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

CONV_STEM_CHANNELS = [64, 128, 256]
CONV_STEM_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm R8's model with the conv stem on the S2 / S1 / Landsat patch embeddings."""
    config = _r8_build_model_config(common)
    config.encoder_config.conv_stem_channels = CONV_STEM_CHANNELS
    config.encoder_config.conv_stem_modalities = CONV_STEM_MODALITIES
    return config


if __name__ == "__main__":
    run(model_config_builder=build_model_config)
