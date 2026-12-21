"""FT-first efficient model, round 4 arm F2: arm F on the released recipe.

Arm F (``distill_ps2.py``: a fixed-ps8 student with a depth-4 AttentionPooler that
regresses a frozen ps2 teacher's per-pixel location tokens on a random 32 px window)
rebuilt on the round-4 base (``r4_best.py``): the released v1.3 recipe with the
leak-fixed patch embedding and arm M's pixel supervision (4096 location-query
budget), without the mixed EMA target. The teacher is the frozen arm-E final encoder
at patch size 2, with arm F's cost budget (150,000 linear-equivalent tokens per
microbatch) and loss weight 1.0.
"""

import r4_best
from r4_best import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

PATCH_SIZE = 8
POOLER_DEPTH = 4

build_model_config, build_train_module_config, build_dataloader_config = (
    r4_best.make_builders(
        min_patch_size=PATCH_SIZE,
        max_patch_size=PATCH_SIZE,
        pooler_depth=POOLER_DEPTH,
        mixed_target=False,
        distill_teacher_checkpoint=r4_best.E_FINAL_CHECKPOINT,
    )
)

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
