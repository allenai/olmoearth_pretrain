"""Highres pretraining hr_c_up2head16 (card t-yqqszk, 2026-12-29).

Run R3 of the accuracy / inference-cost tradeoff set.

hr_c_fine_distill with 16 px highres tokens and a 2x feature head: on this branch every
``highres`` / ``highres_nir`` token is embedded from a 16 x 16 input
(``Modality.HIGHRES.token_pixels``, native 0.625 m at patch size 1) and the fine factor
is always 1 (one highres token per base token). The frozen DINOv3 ViT-L/16 (SAT-493M)
teacher reads the window upsampled 2 x, so each highres token covers 2 x 2 teacher
patches (8 native pixels each): the encoder output of every visible highres token
predicts its 2 x 2 teacher patch features through one Linear(768, 4 * 1024)
(pixel-shuffle) head, and the decoder output of every predicted highres token the
teacher feature at its query position (cosine, weights 1 / 1). Downstream, the encoder
head gives a feature map at twice the token resolution
(``HighresDistillationHead.feature_map``), at the 16 px token cost. The teacher window
is at most 16 x 16 tokens (512 x 512 teacher pixels).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claude_findings"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import highres_common as hc  # noqa: E402
from common import build_model_config as _build_model_config  # noqa: E402
from common import build_visualize_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import main  # noqa: E402
from olmoearth_pretrain.nn.highres_distillation import (  # noqa: E402
    HighresDistillationHeadConfig,
)

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_up2head16.py"
HIGHRES, HIGHRES_NIR = hc.HIGHRES, hc.HIGHRES_NIR
# State dict of timm's vit_large_patch16_dinov3.sat493m (DINOv3 licence).
TEACHER_CHECKPOINT = (
    "/weka/dfive-default/favyen/highres_pretrain/dinov3/"
    "vit_large_patch16_dinov3.sat493m.pth"
)
# Weights of the (unweighted, per-token mean) cosine terms in the total loss; override
# with --model.highres_distillation_head_config.encoder_weight=... / decoder_weight=...
ENCODER_WEIGHT = 1.0
DECODER_WEIGHT = 1.0
# Teacher window side in highres tokens (2 x 2 teacher patches each).
MAX_WINDOW_TOKENS = 16
# The teacher reads the window upsampled 2 x: one teacher patch = 8 native pixels.
TEACHER_UPSAMPLE = 2
# One highres token per base token.
FINE_FACTOR_CHOICES = [1]
FINE_FACTOR_PROBS = [1.0]
build_common_components = hc.build_common_components_fn([HIGHRES, HIGHRES_NIR])


def build_model_config(common):
    """hr_c's model + the (2 x 2 pixel-shuffle) heads to the teacher's features."""
    config = _build_model_config(common)
    config.highres_distillation_head_config = HighresDistillationHeadConfig(
        modality=HIGHRES,
        teacher_checkpoint_path=TEACHER_CHECKPOINT,
        encoder_weight=ENCODER_WEIGHT,
        decoder_weight=DECODER_WEIGHT,
        max_window_tokens=MAX_WINDOW_TOKENS,
        teacher_upsample=TEACHER_UPSAMPLE,
    )
    return config


def build_dataset_config(common):
    """Set A + highres sets."""
    return hc.build_dataset_config(common)


def build_train_module_config(common):
    """Run C's train module with the fine-token masking caps."""
    return hc.build_train_module_config(common, fine_tokens=True)


def build_dataloader_config(common):
    """Run C's loader, one sub-dataset per global batch, fine factor always 1."""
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
