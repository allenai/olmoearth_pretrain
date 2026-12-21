"""FT-first efficient model, round 4 run Sdistill: arm S_w4 distilled from a frozen arm-E teacher.

``rc_ps4_sandwich_w4.py`` unchanged (512 location queries, no per-pixel supervision budget)
plus arm F's fine-patch distillation loss as used for arm P5 (``rc_ps8_distill_e.py``): the
final arm-E encoder (``ft_eff_E_mixtgt`` step 667200), frozen, runs at patch size 2 with
per-pixel location queries on one random 32 x 32 window of unmasked Sentinel-2/Sentinel-1/
Landsat input per distilled sample; the student's ``AttentionPooler.forward_at_pixels`` gives
per-pixel queries over the same window from its final ps4 tokens; smooth-L1 (beta 1) between
LayerNorm'd 768-d tokens, weight 1.0; teacher cost budget ``DISTILL_TEACHER_COST_BUDGET``
linear-equivalent tokens per microbatch. The teacher is not part of the model or its
checkpoints, so the saved model is exactly arm S_w4's architecture.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rc_ps4_sandwich_w4 import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4_sandwich_w4 import (
    build_train_module_config as _s_build_train_module_config,
)
from v1_2.base import ONLY_DECODE_MODALITIES

from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

DISTILL_TEACHER_CHECKPOINT = "/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/ft_eff_E_mixtgt/step667200"
DISTILL_TEACHER_PATCH_SIZE = 2
DISTILL_WINDOW_PX = 32
# 150k smoked at 0.41 s/step model time (S 0.25), i.e. 4.4-5.1 d projected; 120k keeps it under 5 d.
DISTILL_TEACHER_COST_BUDGET = 120_000.0
DISTILL_LOSS_WEIGHT = 1.0


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm S's train module plus the frozen arm-E fine-patch distillation loss."""
    config = _s_build_train_module_config(common)
    config.distill_teacher_checkpoint = DISTILL_TEACHER_CHECKPOINT
    config.distill_teacher_patch_size = DISTILL_TEACHER_PATCH_SIZE
    config.distill_window_px = DISTILL_WINDOW_PX
    config.distill_teacher_cost_budget = DISTILL_TEACHER_COST_BUDGET
    config.distill_loss_weight = DISTILL_LOSS_WEIGHT
    config.distill_modalities = [
        m for m in common.training_modalities if m not in ONLY_DECODE_MODALITIES
    ]
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
