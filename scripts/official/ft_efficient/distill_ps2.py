"""FT-first efficient model, arm F: arm A + distillation from a frozen v1.3 teacher at patch size 2.

Arm A (``ps8.py``) unchanged, plus one loss: the student's per-pixel location tokens
regress the per-pixel location tokens (``location_query_patch_size=1``) of the frozen
released OlmoEarth v1.3 Base encoder run at patch size 2 on the same, unmasked input
(``olmoearth_pretrain.train.fine_patch_distill``). The aim is to carry the
fine-patch model's pixel-level detail into the fast patch-size-8 student.

* Teacher: the released v1.3 Base (the regbtl run at step 667,200) at patch size 2,
  in bf16 autocast under no_grad, on Sentinel-2 / Sentinel-1 / Landsat (the encoder
  inputs; the decode-only maps are never teacher inputs). It is held by the train
  module, outside the model, so it is never trained or checkpointed (reloaded on
  resume).
* Cost: patch size 2 on the whole crop is 16x the student's tokens, so the teacher
  runs on one random 32x32-pixel window per sample (all timesteps), on the first
  ``n`` samples of each microbatch, ``n`` set by ``DISTILL_TEACHER_COST_BUDGET``
  (calibrated in the Beaker smoke to keep the run within 6 days on 8 GPUs).
* Student: an extra pass of its AttentionPooler with per-pixel location queries over
  the same window, reading all of its (masked) encoder tokens.
* Loss: smooth-L1 (beta 1) between the LayerNorm'd (no affine) 768-d student and
  teacher tokens, weight 1.0.
* ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` (memory fragmentation).
* Checkpoints: permanent every 20,000 steps with ``max_checkpoints=None``
  (olmo_core otherwise keeps only the last 3 permanent checkpoints per job).
"""

import os
import sys
from pathlib import Path

# The heaviest batches peak near 80 GiB with ~7.5 GiB reserved-but-unallocated
# (fragmentation from the variable-size teacher/window passes) -> OOM in the smoke.
# Set before CUDA initializes in each rank.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ps8 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_visualize_config,
)
from ps8 import (
    build_train_module_config as _ps8_build_train_module_config,  # noqa: E402
)
from ps8 import build_trainer_config as _ps8_build_trainer_config  # noqa: E402
from v1_2.base import ONLY_DECODE_MODALITIES  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

DISTILL_TEACHER_CHECKPOINT = "/weka/dfive-default/favyen/strata/ckpts/oe_v1_3_base"
DISTILL_TEACHER_PATCH_SIZE = 2
DISTILL_WINDOW_PX = 32
DISTILL_TEACHER_COST_BUDGET = 150_000.0
DISTILL_LOSS_WEIGHT = 1.0


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm A's train module plus the frozen patch-size-2 teacher distillation."""
    config = _ps8_build_train_module_config(common)
    config.distill_teacher_checkpoint = DISTILL_TEACHER_CHECKPOINT
    config.distill_teacher_patch_size = DISTILL_TEACHER_PATCH_SIZE
    config.distill_window_px = DISTILL_WINDOW_PX
    config.distill_teacher_cost_budget = DISTILL_TEACHER_COST_BUDGET
    config.distill_loss_weight = DISTILL_LOSS_WEIGHT
    config.distill_modalities = [
        m for m in common.training_modalities if m not in ONLY_DECODE_MODALITIES
    ]
    return config


def build_trainer_config(common: CommonComponents):
    """Arm A's trainer, keeping every permanent checkpoint."""
    trainer_config = _ps8_build_trainer_config(common)
    trainer_config.callbacks["checkpointer"].max_checkpoints = None
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
