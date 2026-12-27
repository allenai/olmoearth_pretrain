"""FT-first efficient model, round 5 run SplusFeat: Splus + token-feature distillation from E.

``rc_ps4_sandwich_w4_pixsup.py`` (round-4 Splus: sandwich S_w4 encoder at a fixed patch
size 4, per-pixel supervision, leak fix, no mixed EMA target) plus the round-4 W384feat
token-feature distillation (``olmoearth_pretrain.train.token_feature_distill``): the frozen
arm-E final Base encoder (``ft_eff_E_mixtgt`` step 667200, d768) runs on the unmasked
S2/S1/Landsat sample at the same fixed patch size 4 with its pooler skipped, and a
training-only linear projector (768 -> 768) maps the student's encoder output tokens at the
positions the student encoder saw onto the LayerNorm'd teacher tokens (smooth-L1, fp32,
weight 1.0, every sample).

The sandwich encoder returns its tokens on the fine ps4 grid (its ps8 runs are merged and
unmerged inside the encoder), so student and teacher tokens line up one to one and no
pooling is needed.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4_sandwich_w4_pixsup import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4_sandwich_w4_pixsup import (
    build_model_config as _splus_build_model_config,
)
from rc_ps4_sandwich_w4_pixsup import (
    build_train_module_config as _splus_build_train_module_config,
)

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

FEATURE_DISTILL_TEACHER_CHECKPOINT = (
    "/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/"
    "ft_eff_E_mixtgt/step667200"
)
TEACHER_DIM = 768
FEATURE_DISTILL_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
# Teacher cost per rank microbatch in linear-equivalent tokens; None = every sample.
FEATURE_DISTILL_COST_BUDGET: float | None = None
FEATURE_DISTILL_LOSS_WEIGHT = 1.0


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Splus's model with the training-only distillation projector."""
    config = _splus_build_model_config(common)
    config.feature_distill_dim = TEACHER_DIM
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Splus's train module with the token-feature distillation from E."""
    config = _splus_build_train_module_config(common)
    config.feature_distill_teacher_checkpoint = FEATURE_DISTILL_TEACHER_CHECKPOINT
    config.feature_distill_cost_budget = FEATURE_DISTILL_COST_BUDGET
    config.feature_distill_loss_weight = FEATURE_DISTILL_LOSS_WEIGHT
    config.feature_distill_modalities = [
        m for m in FEATURE_DISTILL_MODALITIES if m in common.training_modalities
    ]
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
