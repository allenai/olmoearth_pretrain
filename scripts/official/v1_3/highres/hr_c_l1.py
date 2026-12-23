"""Highres pretraining hr_c_l1 (card t-yqqszk, 2026-12-15).

hr_c plus an auxiliary L1 pixel reconstruction: a linear head on the decoder output of
every predicted token regresses the raw normalized pixels of the drawn 10 m cell that
the token's latent target is the projection of (``pixel_reconstruction_head``): the
pixel's band values for sentinel2_l2a / sentinel1 / landsat (per band set and
timestep), and the cell's 16 x 16 block of 0.625 m pixels for highres / highres_nir.
The decode-only maps keep their location-token supervision and get no L1. The
patch-discrimination loss, the map supervision and the student distillation are hr_c's.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claude_findings"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import highres_common as hc  # noqa: E402
from common import build_model_config as _build_model_config  # noqa: E402
from common import build_visualize_config  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import main  # noqa: E402
from olmoearth_pretrain.nn.pixel_reconstruction_head import (  # noqa: E402
    PixelReconstructionHeadConfig,
)

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_l1.py"
HIGHRES, HIGHRES_NIR = hc.HIGHRES, hc.HIGHRES_NIR
# Weight of the (unweighted, per-token mean) L1 in the total loss. 200-step smoke
# (2026-12-15): chosen so the weighted L1 starts about as large as the
# patch-discrimination loss; override with
# --model.pixel_reconstruction_head_config.weight=...
PIXEL_L1_WEIGHT = 8.0
# highres' native 0.625 m pixels across one 10 m cell. The v1_3_hr_c_l1 run stored 32 px
# per token (native at patch size 2); with 8 px tokens this upsamples the stored pixels.
HIGHRES_BLOCK_PIXELS = 16
build_common_components = hc.build_common_components_fn([HIGHRES, HIGHRES_NIR])


def build_model_config(common):
    """hr_c's model + linear pixel heads for the encode-decode image modalities."""
    config = _build_model_config(common)
    masking = hc.build_train_module_config(common).masking_config.strategy_config
    decode_only = set(masking["only_decode_modalities"])
    config.pixel_reconstruction_head_config = PixelReconstructionHeadConfig(
        modalities=[
            name
            for name in common.training_modalities
            if Modality.get(name).is_spatial and name not in decode_only
        ],
        weight=PIXEL_L1_WEIGHT,
        block_pixels=HIGHRES_BLOCK_PIXELS,
    )
    return config


def build_dataset_config(common):
    """Set A + highres sets."""
    return hc.build_dataset_config(common)


def build_train_module_config(common):
    """Run C's train module."""
    return hc.build_train_module_config(common)


def build_dataloader_config(common):
    """Run C's loader, one sub-dataset per global batch."""
    return hc.build_dataloader_config(common)


def build_trainer_config(common):
    """Run C's trainer re-importing this module."""
    return hc.build_trainer_config(common, MODULE_PATH)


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
