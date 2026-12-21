"""FT-first efficient model, round 4 run 8 (Xscale): a ps8 student, a ps4 EMA teacher.

``r4_best.py`` (released recipe + leak fix + arm E's mixed EMA target + arm M's pixel
supervision) at a fixed patch size 8 with AttentionPooler depth 2, and arm E's EMA
target made cross-scale:

* the EMA copy of the encoder tokenises the same unmasked sample at patch size 4
  (``ema_target_patch_size``): ``FlexiPatchEmbed`` resizes each 4 px patch to the
  student's 8 px kernel, so the teacher needs no weights of its own and returns
  2 x 2 tokens per student patch (per timestep and band set);
* the decoder's aux head is a Linear to 4 x 768 (``aux_output_factor``) that predicts
  those four tokens from the cell's decoder token; the loss is arm E's EMA-target
  loss (the recipe's latent loss on the teacher's grid, weight 1.0), added to the
  frozen-projection loss;
* the teacher pass has 4x the student's tokens, so it runs on the first samples of
  each microbatch within ``ema_target_cost_budget`` (linear-equivalent tokens, as
  arm F's teacher budget).

Fine-tune and deploy at patch size 8.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r4_best  # noqa: E402
from r4_best import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

PATCH_SIZE = 8
POOLER_DEPTH = 2
TEACHER_PATCH_SIZE = 4
# Teacher tokens per student token: (PATCH_SIZE / TEACHER_PATCH_SIZE) ** 2.
AUX_OUTPUT_FACTOR = 4
# Cross-scale teacher cost per microbatch (tokens * (1 + tokens / 4608) per sample):
# 28 of 64 samples at 32 px x 12 timesteps, 3 of 64 at 64 px x 12, all below 24 px.
# Smoke model time 0.315 / 0.433 / 0.724 s/step at budgets 1 / 100k / 300k.
EMA_TARGET_COST_BUDGET = 100_000.0

_build_model_config, _build_train_module_config, build_dataloader_config = (  # noqa: F811
    r4_best.make_builders(
        min_patch_size=PATCH_SIZE, max_patch_size=PATCH_SIZE, pooler_depth=POOLER_DEPTH
    )
)


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """r4_best at ps8 / pooler depth 2, with a 4-token aux head."""
    config = _build_model_config(common)
    config.decoder_config.aux_output_factor = AUX_OUTPUT_FACTOR
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """r4_best's train module with the EMA teacher at patch size 4."""
    config = _build_train_module_config(common)
    config.ema_target_patch_size = TEACHER_PATCH_SIZE
    config.ema_target_cost_budget = EMA_TARGET_COST_BUDGET
    return config


if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
