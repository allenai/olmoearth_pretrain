"""FT-first efficient model, round 5 run 3 (XscaleFeat): Xscale + token-feature distillation.

``r4_xscale.py`` (ps8 student, AttentionPooler depth 2, cross-scale ps4 EMA target, on
``r4_best``) plus round 4 W384feat's token-feature distillation from the frozen E-final
Base (ft_eff_E_mixtgt step 667200, d768):

* the teacher runs on the unmasked S2/S1/Landsat sample at patch size 4
  (``feature_distill_teacher_patch_size``) and its 2 x 2 tokens per student cell are
  average-pooled onto the ps8 grid (``token_feature_distill.pool_to_coarse_grid``);
* a training-only Linear(768 -> 768) projector maps the student's encoder output tokens
  at visible positions to the teacher's width; smooth-L1 against the LayerNorm'd (no
  affine) pooled teacher tokens, weight 1.0
  (``olmoearth_pretrain.train.token_feature_distill``);
* ``FEATURE_DISTILL_COST_BUDGET`` (100k, as the cross-scale EMA target) limits the
  teacher to the first samples of each microbatch: all 64 samples would take 6.8 days.

Fine-tune and deploy at patch size 8.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r4_best  # noqa: E402
import r4_xscale  # noqa: E402
from r4_best import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

TEACHER_DIM = 768
TEACHER_PATCH_SIZE = 4
FEATURE_DISTILL_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
# Teacher cost per rank microbatch in linear-equivalent tokens (counted at the
# teacher's ps4); None = every sample. 8-GPU smokes (model / wall s/step): None
# 0.783 / 0.881 (6.8 d, over the 5.5 d cap), 100k 0.504 / 0.665 (21.7 of 64 samples
# per microbatch), 60k 0.479. 100k = the cross-scale EMA target's budget.
FEATURE_DISTILL_COST_BUDGET: float | None = 100_000
FEATURE_DISTILL_LOSS_WEIGHT = 1.0

build_dataloader_config = r4_xscale.build_dataloader_config


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """r4_xscale with the training-only feature-distillation projector."""
    config = r4_xscale.build_model_config(common)
    config.feature_distill_dim = TEACHER_DIM
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """r4_xscale's train module plus the ps4 E-final token-feature teacher."""
    config = r4_xscale.build_train_module_config(common)
    config.feature_distill_teacher_checkpoint = r4_best.E_FINAL_CHECKPOINT
    config.feature_distill_teacher_patch_size = TEACHER_PATCH_SIZE
    config.feature_distill_cost_budget = FEATURE_DISTILL_COST_BUDGET
    config.feature_distill_loss_weight = FEATURE_DISTILL_LOSS_WEIGHT
    config.feature_distill_modalities = [
        m for m in FEATURE_DISTILL_MODALITIES if m in common.training_modalities
    ]
    return config


if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
