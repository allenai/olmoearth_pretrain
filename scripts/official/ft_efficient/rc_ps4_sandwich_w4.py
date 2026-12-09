"""FT-first efficient model, arm S (launched variant): sandwich encoder with windowed ps4 blocks.

``rc_ps4_sandwich.py`` with the three ps4 blocks attending within 4 x 4 token windows
(16 px; all timesteps and modalities of those cells), ``SandwichConfig.fine_window`` = 4.
The nine ps8 blocks stay global. FT inference speed vs the released v1.3 at ps4 (1 GPU,
bf16, per-pixel location tokens): 1.85x (S2+S1 32 px T12), 1.97x (S2+S1+Landsat 32 px
T12), 2.43x (S2+S1 64 px T12); global ps4 blocks give 1.82x / 1.91x / 2.06x.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4_sandwich import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4_sandwich import build_model_config as _s_build_model_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

FINE_WINDOW = 4


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm S's model with 4 x 4-token windows in the ps4 blocks."""
    config = _s_build_model_config(common)
    config.encoder_config.sandwich_config.fine_window = FINE_WINDOW
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
