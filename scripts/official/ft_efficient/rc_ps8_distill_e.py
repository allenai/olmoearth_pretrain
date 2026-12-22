"""FT-first efficient model, arm P5: arm R8 (``rc_ps8.py``) distilled from a frozen arm-E teacher.

The student is arm R8 unchanged: the released OlmoEarth-v1_3-Base recipe at a fixed patch size 8
(pooler depth 1, pixel targets, 512 location queries per sample, no sub-patch offset loss), with
arm A's trainer (permanent checkpoints every 20,000 steps, all kept).

The only addition is arm F's fine-patch distillation loss (``distill_ps2.py``), with the final
arm-E checkpoint (``ft_eff_E_mixtgt`` step 667200, A-family/regbtl architecture trained with the
mixed EMA target) as the frozen teacher instead of the v1.3 regbtl release:

* the teacher encoder runs at patch size 2 with per-pixel location queries on one random 32x32
  window of unmasked Sentinel-2/Sentinel-1/Landsat input per distilled sample;
* the student's ``AttentionPooler.forward_at_pixels`` gives per-pixel queries over the same window;
* smooth-L1 (beta 1) between LayerNorm'd 768-d tokens, weight 1.0;
* only the first n samples of each microbatch are distilled, n = floor(budget / (N (1 + N/4608)))
  with a teacher cost budget of 150,000 linear-equivalent tokens (as in arm F).

Only E's online encoder (incl. its AttentionPooler) is used; its EMA target encoder, decoder and
heads are loaded with the checkpoint and dropped. The teacher is not part of the model or its
checkpoints, so the saved model is exactly R8's architecture.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

import rc_ps8  # noqa: E402
from rc_ps8 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_trainer_config,
    build_visualize_config,
)
from rc_ps8 import (  # noqa: E402
    build_train_module_config as _r8_build_train_module_config,
)

from v1_2.base import ONLY_DECODE_MODALITIES  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

DISTILL_TEACHER_CHECKPOINT = (
    "/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/ft_eff_E_mixtgt/step667200"
)
DISTILL_TEACHER_PATCH_SIZE = 2
DISTILL_WINDOW_PX = 32
DISTILL_TEACHER_COST_BUDGET = 150_000.0
DISTILL_LOSS_WEIGHT = 1.0

__all__ = [
    "build_common_components",
    "build_dataloader_config",
    "build_dataset_config",
    "build_model_config",
    "build_trainer_config",
    "build_visualize_config",
]


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm R8's train module plus the frozen arm-E fine-patch distillation loss."""
    config = _r8_build_train_module_config(common)
    config.distill_teacher_checkpoint = DISTILL_TEACHER_CHECKPOINT
    config.distill_teacher_patch_size = DISTILL_TEACHER_PATCH_SIZE
    config.distill_window_px = DISTILL_WINDOW_PX
    config.distill_teacher_cost_budget = DISTILL_TEACHER_COST_BUDGET
    config.distill_loss_weight = DISTILL_LOSS_WEIGHT
    # The teacher sees the encoded inputs only (Sentinel-2, Sentinel-1, Landsat), as in arm F.
    config.distill_modalities = [
        m for m in common.training_modalities if m not in ONLY_DECODE_MODALITIES
    ]
    return config


if __name__ == "__main__":
    rc_ps8.run(train_module_config_builder=build_train_module_config)
