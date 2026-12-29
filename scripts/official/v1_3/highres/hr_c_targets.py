"""Highres pretraining hr_c_targets (card t-yqqszk, 2026-12-29): hr_c_fine_distill with better targets.

Same architecture and data as hr_c_fine_distill (inference cost unchanged), three target
changes: a global term (mean of the visible highres tokens in the teacher window ->
the teacher's CLS token of that window, weight ``GLOBAL_WEIGHT``), the dense encoder
term weighted ``ENCODER_WEIGHT`` = 2 (was 1), and no latent-MIM (patch discrimination)
target on ``highres`` tokens (``highres_nir`` keeps it); the decoder still predicts
highres tokens, which the distillation decoder term scores.

hr_c_fine_distill:

hr_c_fine (8 x 8 highres tokens on a fine grid nested in the base grid, see
``hr_c_fine.py``) plus hr_c_distill's distillation of a frozen DINOv3 ViT-L/16
(SAT-493M) into the ``highres`` tokens: the teacher reads the RGB pixels of one present
highres timestep per sample upsampled 2 x (so one teacher patch = one highres token), in
a window of at most 20 x 20 highres tokens (320 x 320 teacher pixels); the encoder
output of every visible highres token predicts its teacher patch feature and the decoder
output of every predicted highres token the teacher feature at its query position
(cosine).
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

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_targets.py"
HIGHRES, HIGHRES_NIR = hc.HIGHRES, hc.HIGHRES_NIR
# State dict of timm's vit_large_patch16_dinov3.sat493m (DINOv3 licence).
TEACHER_CHECKPOINT = (
    "/weka/dfive-default/favyen/highres_pretrain/dinov3/"
    "vit_large_patch16_dinov3.sat493m.pth"
)
# Weights of the (unweighted, per-token mean) cosine terms in the total loss; override
# with --model.highres_distillation_head_config.encoder_weight=... / decoder_weight=...
ENCODER_WEIGHT = 2.0
DECODER_WEIGHT = 1.0
GLOBAL_WEIGHT = 1.0
# Modalities that are not targets of the base (patch discrimination) loss.
NO_BASE_TARGET = [HIGHRES]
# Teacher window side in highres tokens (one teacher patch each).
MAX_WINDOW_TOKENS = 20
build_common_components = hc.build_common_components_fn([HIGHRES, HIGHRES_NIR])


def build_model_config(common):
    """hr_c's model + the linear heads to the teacher's features."""
    config = _build_model_config(common)
    config.highres_distillation_head_config = HighresDistillationHeadConfig(
        modality=HIGHRES,
        teacher_checkpoint_path=TEACHER_CHECKPOINT,
        encoder_weight=ENCODER_WEIGHT,
        decoder_weight=DECODER_WEIGHT,
        global_weight=GLOBAL_WEIGHT,
        max_window_tokens=MAX_WINDOW_TOKENS,
    )
    return config


def build_dataset_config(common):
    """Set A + highres sets."""
    return hc.build_dataset_config(common)


def build_train_module_config(common):
    """Run C's train module with the fine-token masking caps; no highres base target."""
    config = hc.build_train_module_config(common, fine_tokens=True)
    loss = config.loss_config.loss_config
    weights = dict(loss.get("modality_weights") or {})
    weights.update(dict.fromkeys(NO_BASE_TARGET, 0.0))
    loss["modality_weights"] = weights
    return config


def build_dataloader_config(common):
    """Run C's loader, one sub-dataset per global batch, fine highres grids."""
    return hc.build_dataloader_config(common, fine_tokens=True)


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
