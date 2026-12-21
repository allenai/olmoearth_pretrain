"""FT-first efficient model, round 4 arm PS6: the round-4 best recipe at patch size 6.

``r4_best.py`` with a fixed patch size 6 (native 6x6 patch kernels). The 128 px tile
caps the token grid at 128 // 6 = 21 cells a side, so the crops are ``hw_p * 6`` pixels
for ``hw_p`` in 1..16, 18 and 20 (6 to 120 px). The location-query patch size is drawn
among the divisors of 6 (1, 2, 3, 6) that fit the 4096 location-query budget: per-pixel
queries up to 60 px crops, 2 px queries up to 120 px.
"""

import r4_best
from r4_best import (  # noqa: F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)

PATCH_SIZE = 6

build_model_config, build_train_module_config, build_dataloader_config = (
    r4_best.make_builders(min_patch_size=PATCH_SIZE, max_patch_size=PATCH_SIZE)
)

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
