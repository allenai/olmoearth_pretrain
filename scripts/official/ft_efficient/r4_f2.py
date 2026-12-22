"""FT-first efficient model, round 4 arm F2: arm F on the released recipe.

Arm F (``distill_ps2.py``: a fixed-ps8 student with a depth-4 AttentionPooler that
regresses a frozen ps2 teacher's per-pixel location tokens on a random 32 px window)
rebuilt on the round-4 base (``r4_best.py``): the released v1.3 recipe with the
leak-fixed patch embedding and arm M's pixel supervision (4096 location-query
budget), without the mixed EMA target. The teacher is the frozen arm-E final encoder
at patch size 2, with arm F's cost budget (150,000 linear-equivalent tokens per
microbatch) and loss weight 1.0.

The depth-4 pooler makes the location-query forward the memory peak. At the base
chunk limit (64 * 2048 sample-queries per forward) the smokes ran out of memory, and
at half of it still did: on large crops with few timesteps the teacher budget covers
every sample, so the distillation window adds up to 64 * 1024 per-pixel queries that
the limit did not count (128 px / 2 timesteps / 1,024 queries per sample: 77 GiB,
``r4_mem_probe.py`` all-shapes run). The train module now counts the window queries
and ``MAX_FORWARD_LOCATION_QUERIES`` is a quarter of the base limit; the loss is
unchanged by chunking.

With 4,096 location queries per sample through the depth-4 pooler the 300-step smoke
ran at 0.61 s/step of model time (r4_best at ps6: 0.35), a projected 5.8-6.8 days.
``MAX_LOCATION_QUERIES`` halves the pixel-supervision query budget to 2,048 (arm F and
P5 ran the depth-4 pooler with 512) to bring the run under the 5.5-day limit.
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
MAX_FORWARD_LOCATION_QUERIES = 64 * 512
MAX_LOCATION_QUERIES = 2048

build_model_config, build_train_module_config, build_dataloader_config = (
    r4_best.make_builders(
        min_patch_size=PATCH_SIZE,
        max_patch_size=PATCH_SIZE,
        pooler_depth=POOLER_DEPTH,
        mixed_target=False,
        max_location_queries=MAX_LOCATION_QUERIES,
        max_forward_location_queries=MAX_FORWARD_LOCATION_QUERIES,
        distill_teacher_checkpoint=r4_best.E_FINAL_CHECKPOINT,
    )
)

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
