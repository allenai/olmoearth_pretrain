"""FT-first efficient model, round 4 run W384rel: W384 + relation distillation.

``r4_w384.py`` (the best recipe on a d384 x 12 encoder, fixed patch size 4) plus
TinyMIM-style relation distillation (arXiv 2301.01296; see
``olmoearth_pretrain/train/relation_distill.py``) from the frozen final checkpoint of
arm E (``ft_eff_E_mixtgt``, d768 x 12, 12 heads):

- on a budgeted part of each rank batch, the student encoder also runs on the UNMASKED
  sample (Sentinel-2, Sentinel-1 and Landsat of one random 32 px window, patch size 4),
  and the teacher's first 9 blocks run on the same tokens;
- the Q-K and V-V relations of the student's last block are matched to those of
  teacher block 9 with a KL loss. Relations are head-agnostic: q / k / v are re-split
  into 6 relation heads (student 6 x 64, teacher 6 x 128);
- each sample's relations are computed for 512 random row tokens against all of its
  tokens.

The model (and so the checkpoint) is exactly W384's: the teacher lives outside it.
"""

import r4_w384
from r4_best import (  # noqa: F401  (re-exported for tools that build the config)
    E_FINAL_CHECKPOINT,
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from r4_w384 import build_dataloader_config, build_model_config  # noqa: F401

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig

RELATION_MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
TEACHER_BLOCK = 9
WINDOW_PX = 32
# Tokens per rank batch for the extra unmasked student forward (and the teacher).
TOKEN_BUDGET = 36864
MAX_ROWS = 512
RELATION_HEADS = 6
LOSS_WEIGHT = 1.0


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """W384's train module with the relation distillation on."""
    config = r4_w384.build_train_module_config(common)
    config.relation_distill_teacher_checkpoint = E_FINAL_CHECKPOINT
    config.relation_distill_teacher_block = TEACHER_BLOCK
    config.relation_distill_window_px = WINDOW_PX
    config.relation_distill_token_budget = TOKEN_BUDGET
    config.relation_distill_max_rows = MAX_ROWS
    config.relation_distill_num_heads = RELATION_HEADS
    config.relation_distill_loss_weight = LOSS_WEIGHT
    config.relation_distill_modalities = [
        m for m in RELATION_MODALITIES if m in common.training_modalities
    ]
    return config


if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
