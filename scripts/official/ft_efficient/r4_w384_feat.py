"""Round 4 W384feat: r4_w384 + token-feature distillation from the frozen E-final Base.

The teacher (ft_eff_E_mixtgt step 667200, d768) runs on the unmasked S2/S1/Landsat
sample at the same fixed patch size 4; a training-only linear projector maps the
student's encoder output tokens (visible positions) to the teacher's width for a
smooth-L1 against the LayerNorm'd teacher tokens
(``olmoearth_pretrain.train.token_feature_distill``). ``make_feat_builders`` is shared
with r4_w512_feat.py.
"""

from collections.abc import Callable
from typing import Any

import r4_best
import r4_w384
from r4_best import (  # noqa: F401
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.internal.experiment import CommonComponents

TEACHER_DIM = 768
FEATURE_DISTILL_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
# Teacher cost per rank microbatch in linear-equivalent tokens; None = every sample.
FEATURE_DISTILL_COST_BUDGET: float | None = None
FEATURE_DISTILL_LOSS_WEIGHT = 1.0

Builder = Callable[[CommonComponents], Any]


def make_feat_builders(
    build_model_config: Builder,
    build_train_module_config: Builder,
    teacher_checkpoint: str = r4_best.E_FINAL_CHECKPOINT,
    cost_budget: float | None = FEATURE_DISTILL_COST_BUDGET,
    loss_weight: float = FEATURE_DISTILL_LOSS_WEIGHT,
) -> tuple[Builder, Builder]:
    """Wrap a recipe's model / train-module builders with the feature distillation."""

    def model_config(common: CommonComponents) -> Any:
        config = build_model_config(common)
        config.feature_distill_dim = TEACHER_DIM
        return config

    def train_module_config(common: CommonComponents) -> Any:
        config = build_train_module_config(common)
        config.feature_distill_teacher_checkpoint = teacher_checkpoint
        config.feature_distill_cost_budget = cost_budget
        config.feature_distill_loss_weight = loss_weight
        config.feature_distill_modalities = [
            m for m in FEATURE_DISTILL_MODALITIES if m in common.training_modalities
        ]
        return config

    return model_config, train_module_config


build_model_config, build_train_module_config = make_feat_builders(
    r4_w384.build_model_config, r4_w384.build_train_module_config
)
build_dataloader_config = r4_w384.build_dataloader_config

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
