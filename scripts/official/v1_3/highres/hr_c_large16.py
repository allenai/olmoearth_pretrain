"""Highres pretraining hr_c_large16 (card t-yqqszk, 2026-12-29).

hr_c_fine_distill (DINOv3 ViT-L/16 SAT-493M distilled into the ``highres`` tokens) with
a ViT-Large student at 16 px highres tokens, for an inference cost close to the
teacher's (one token per 16 x 16 input pixels, like DINOv3 at patch 16):

* encoder / decoder ``large_shallow_decoder`` (1024 wide, 24 encoder blocks, 16 heads,
  4 decoder blocks), the v1.2 Large sizes; everything else is the v1.3 model;
* ``Modality.HIGHRES.token_pixels`` = 16 on this branch (8 on hr_c_fine*), so a highres
  token is embedded from 16 x 16 pixels;
* fine factor m = 1 only: one highres token per base token (native 0.625 m pixels at
  patch size 1), matching 16 px inference;
* the teacher reads the window at native resolution (one teacher patch = one token,
  ``k = 1``, no upsampling), window at most 20 x 20 tokens (320 x 320 pixels);
* rank microbatch 16 (hr_c_fine_distill: 32) for memory; the global batch is unchanged.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claude_findings"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as v13_common  # noqa: E402
import highres_common as hc  # noqa: E402
from common import build_visualize_config  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import main  # noqa: E402
from olmoearth_pretrain.nn.highres_distillation import (  # noqa: E402
    HighresDistillationHeadConfig,
)

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_large16.py"
HIGHRES, HIGHRES_NIR = hc.HIGHRES, hc.HIGHRES_NIR
TEACHER_CHECKPOINT = (
    "/weka/dfive-default/favyen/highres_pretrain/dinov3/"
    "vit_large_patch16_dinov3.sat493m.pth"
)
ENCODER_SIZE_NAME = "large_shallow_decoder"
ENCODER_WEIGHT = 1.0
DECODER_WEIGHT = 1.0
MAX_WINDOW_TOKENS = 20
FINE_FACTOR_CHOICES = [1]
FINE_FACTOR_PROBS = [1.0]
RANK_MICROBATCH_SIZE = 16
build_common_components = hc.build_common_components_fn([HIGHRES, HIGHRES_NIR])

assert Modality.HIGHRES.token_pixels == 16, "hr_c_large16 needs 16 px highres tokens"


def build_model_config(common):
    """The v1.3 model at the Large size + the linear heads to the teacher's features."""
    base_size = v13_common.ENCODER_SIZE_NAME
    v13_common.ENCODER_SIZE_NAME = ENCODER_SIZE_NAME
    try:
        config = v13_common.build_model_config(common)
    finally:
        v13_common.ENCODER_SIZE_NAME = base_size
    assert config.encoder_config.embedding_size == 1024
    assert config.encoder_config.depth == 24
    config.highres_distillation_head_config = HighresDistillationHeadConfig(
        modality=HIGHRES,
        teacher_checkpoint_path=TEACHER_CHECKPOINT,
        encoder_weight=ENCODER_WEIGHT,
        decoder_weight=DECODER_WEIGHT,
        max_window_tokens=MAX_WINDOW_TOKENS,
    )
    return config


def build_dataset_config(common):
    """Set A + highres sets."""
    return hc.build_dataset_config(common)


def build_train_module_config(common):
    """Run C's train module with the fine-token masking caps, smaller microbatch."""
    config = hc.build_train_module_config(common, fine_tokens=True)
    config.rank_microbatch_size = RANK_MICROBATCH_SIZE
    return config


def build_dataloader_config(common):
    """Run C's loader, one sub-dataset per global batch, one highres token per base token."""
    config = hc.build_dataloader_config(common, fine_tokens=True)
    config.fine_factor_choices = list(FINE_FACTOR_CHOICES)
    config.fine_factor_probs = list(FINE_FACTOR_PROBS)
    return config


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
