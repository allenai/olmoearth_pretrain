"""FT-first efficient model, arm HC-D2: arm HC + fine-patch distillation through a training-only head.

favyen 2026-12-15 (session PLAN_hc_distill.md). Arm HC (``rc_hcls.py``) unchanged, plus
arm F's fine-patch distillation loss (``distill_ps2.py``,
``olmoearth_pretrain.train.fine_patch_distill``):

* Teacher: the leak-fixed released-recipe final checkpoint (run
  ``ft_eff_RLF_rc_release_leakfix``, step 667,200), frozen, at patch size 2 with
  per-pixel location queries, on the unmasked Sentinel-2 / Sentinel-1 / Landsat of one
  random 32x32-pixel window per sample, on the first ``n`` samples of each microbatch
  (cost budget 150k), before the student forward.
* Student: HC has no per-pixel location queries, so a training-only head
  (``olmoearth_pretrain.nn.pixel_distill_head``) predicts each window pixel from its
  cell's token after stage B and the mean pooler's norm:
  ``MLP(Linear(cell token) + Linear(fourier(offset in cell, patch size)))``. The head
  is on ``LatentMIM``, outside the encoder: FT uses HC's encoder as is.
* Loss: smooth-L1 (beta 1) on LayerNorm'd (no affine) 768-d tokens, weight 1.0.
* ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` as arm F.

``rc_hcd2t.py`` (HC-D2T) and ``rc_hc12d2t.py`` (HC12-D2T) add a second head regressing
TESSERA v2 (``olmoearth_pretrain.train.tessera_distill``).
"""

import os
import sys
from pathlib import Path

# Set before CUDA initializes in each rank (variable-size teacher / window passes).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rc_hcls import build_model_config as _hc_build_model_config
from rc_mp8 import (
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
)
from rc_mp8 import (
    build_train_module_config as _mp_build_train_module_config,
)
from v1_2.base import ONLY_DECODE_MODALITIES

from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.nn.pixel_distill_head import (
    PixelDistillHeadConfig,
)
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

DISTILL_TEACHER_CHECKPOINT = (
    "/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/"
    "ft_eff_RLF_rc_release_leakfix/step667200"
)
DISTILL_TEACHER_PATCH_SIZE = 2
DISTILL_WINDOW_PX = 32
DISTILL_TEACHER_COST_BUDGET = 150_000.0
DISTILL_LOSS_WEIGHT = 1.0
TESSERA_CHECKPOINT = (
    "/weka/dfive-default/helios/models/tessera_v2/ckpt/student_large.pt"
)
TESSERA_DIM = 128
# Calibrated in the 400-step smoke so the weighted TESSERA term is ~1x the
# fine-patch term at ~300 steps (session pretrain/README.md).
TESSERA_LOSS_WEIGHT = 2.4  # smoke (400 steps): fine-patch 0.39-0.41 vs TESSERA 0.17 at steps 280-320 -> 1x


def add_distill_heads(config: LatentMIMConfig, tessera: bool) -> LatentMIMConfig:
    """Add the training-only pixel distill head(s) to a mean-pooler model config."""
    dim = config.encoder_config.embedding_size
    out_dims = {"location": dim}
    if tessera:
        out_dims["tessera"] = TESSERA_DIM
    config.pixel_distill_head_config = PixelDistillHeadConfig(
        in_dim=dim, hidden_dim=dim, out_dims=out_dims
    )
    return config


def add_distill_losses(
    config: LatentMIMTrainModuleConfig, common: CommonComponents, tessera: bool
) -> LatentMIMTrainModuleConfig:
    """Add arm F's fine-patch teacher (and optionally TESSERA v2) to a train module config."""
    config.distill_teacher_checkpoint = DISTILL_TEACHER_CHECKPOINT
    config.distill_teacher_patch_size = DISTILL_TEACHER_PATCH_SIZE
    config.distill_window_px = DISTILL_WINDOW_PX
    config.distill_teacher_cost_budget = DISTILL_TEACHER_COST_BUDGET
    config.distill_loss_weight = DISTILL_LOSS_WEIGHT
    config.distill_modalities = [
        m for m in common.training_modalities if m not in ONLY_DECODE_MODALITIES
    ]
    if tessera:
        config.distill_tessera_checkpoint = TESSERA_CHECKPOINT
        config.distill_tessera_loss_weight = TESSERA_LOSS_WEIGHT
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """MP train module plus the fine-patch distillation."""
    return add_distill_losses(_mp_build_train_module_config(common), common, False)


def build_tessera_train_module_config(
    common: CommonComponents,
) -> LatentMIMTrainModuleConfig:
    """MP train module plus the fine-patch and TESSERA distillation."""
    return add_distill_losses(_mp_build_train_module_config(common), common, True)


def run(model_config_builder, train_module_config_builder) -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=model_config_builder,
        train_module_config_builder=train_module_config_builder,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """HC's model config plus the fine-patch distill head."""
    return add_distill_heads(_hc_build_model_config(common), tessera=False)


if __name__ == "__main__":
    run(build_model_config, build_train_module_config)
