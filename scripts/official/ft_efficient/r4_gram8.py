"""Round 4 run Gram8: ps8 student with Gram anchoring to a frozen ps4 teacher.

DINOv3's Gram anchoring with a higher-resolution teacher (arXiv 2508.10104), on the
round-4 base recipe (``r4_best.py``: released v1.3 recipe + leak fix + arm M's pixel
supervision; no mixed EMA target) at a fixed patch size 8 with a depth-2
AttentionPooler:

* teacher: the frozen arm-E final encoder at patch size 4, on one random 32-px window
  of the unmasked sample (arm F's fine-patch distillation code, which ran its teacher
  at patch size 2), giving per-pixel location tokens;
* student: per-pixel location tokens on the same window
  (``AttentionPooler.forward_at_pixels``), reading all of its masked ps8 tokens;
* loss: the mean squared difference between the student's and the teacher's
  ``W*W x W*W`` cosine-similarity (Gram) matrices of each sample's window, after
  removing each window's mean token (``fine_patch_distill.gram_distill_loss``), plus
  arm F's smooth-L1 value term at a small weight.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r4_best  # noqa: E402
from r4_best import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

PATCH_SIZE = 8
POOLER_DEPTH = 2
TEACHER_PATCH_SIZE = 4
# Smooth-L1 value term (arm F used 1.0 as its only distillation loss).
VALUE_LOSS_WEIGHT = 0.25
# Calibrated in the smokes so the Gram term (~0.07-0.1 unweighted at the start) is
# comparable to one supervision head (0.1 x worldcover ~ 0.22).
GRAM_LOSS_WEIGHT = 3.0
# Linear-equivalent teacher tokens per microbatch. At arm F's 150k a ps4 teacher covers
# every sample (64 per rank) and the model step takes 0.52 s; 100k keeps the run under 5 d.
TEACHER_COST_BUDGET = 100_000.0

(
    build_model_config,
    _build_train_module_config,
    build_dataloader_config,
) = r4_best.make_builders(
    min_patch_size=PATCH_SIZE,
    max_patch_size=PATCH_SIZE,
    pooler_depth=POOLER_DEPTH,
    mixed_target=False,
    distill_teacher_checkpoint=r4_best.E_FINAL_CHECKPOINT,
    distill_teacher_patch_size=TEACHER_PATCH_SIZE,
    distill_teacher_cost_budget=TEACHER_COST_BUDGET,
    distill_loss_weight=VALUE_LOSS_WEIGHT,
)


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The base train module plus the Gram-anchoring term."""
    config = _build_train_module_config(common)
    config.distill_gram_loss_weight = GRAM_LOSS_WEIGHT
    return config


if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
