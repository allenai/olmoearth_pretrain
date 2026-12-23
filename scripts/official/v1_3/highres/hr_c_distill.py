"""Highres pretraining hr_c_distill (card t-yqqszk, 2026-12-23).

hr_c plus distillation of a frozen DINOv3 ViT-L/16 (SAT-493M) into the ``highres``
tokens (``olmoearth_pretrain.nn.highres_distillation``): the teacher reads the RGB
pixels of one present highres timestep per sample (the 32 x 32 token input = 2 x 2
teacher patches; a window of at most 10 x 10 tokens); the encoder output of every
visible highres token predicts its 2 x 2 teacher patch features and the decoder output
of every predicted highres token the teacher feature at its query position (cosine).
Nothing else changes: the patch-discrimination loss, the map supervision, the student
distillation, the data and the 32 x 32 highres token input are hr_c's.

The run was launched from favyen/20261223-highres-distill (81dd1de06). On later commits
highres tokens are 8 x 8 (``Modality.HIGHRES.token_pixels``; see hr_c_fine.py), which
changes what this script trains.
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

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_distill.py"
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
build_common_components = hc.build_common_components_fn([HIGHRES, HIGHRES_NIR])


def build_model_config(common):
    """hr_c's model + the linear heads to the teacher's features."""
    config = _build_model_config(common)
    config.highres_distillation_head_config = HighresDistillationHeadConfig(
        modality=HIGHRES,
        teacher_checkpoint_path=TEACHER_CHECKPOINT,
        encoder_weight=ENCODER_WEIGHT,
        decoder_weight=DECODER_WEIGHT,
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
