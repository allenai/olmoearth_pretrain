"""FT-first efficient model, round 5 run BB: the round-4 best recipe at FLEXIBLE patch sizes.

``r4_best.py`` (released v1.3 recipe + leak-fixed ``FlexiPatchEmbed`` + arm E's mixed
EMA target + arm M's pixel supervision, d768 x 12) with the released patch-size range
1..8 (as the release, arm E and arm RLF) instead of a fixed patch size 4. The encoder's
native kernel stays 8 (the released one), so ps 8 never resizes and smaller patch
sizes take the per-patch resize.

Nothing in ``r4_best`` is tied to ps 4: the pixel-target draw, the location-query
patch-size draw, the chunked forward (it counts location queries from the drawn patch
size) and the EMA-target forward all take the batch's patch size, and arm M
(pixel supervision) and arm E (mixed target) each ran at patch sizes 1..8 before.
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

MIN_PATCH_SIZE = 1
MAX_PATCH_SIZE = 8

build_model_config, build_train_module_config, build_dataloader_config = (
    r4_best.make_builders(min_patch_size=MIN_PATCH_SIZE, max_patch_size=MAX_PATCH_SIZE)
)

if __name__ == "__main__":
    run(build_model_config, build_train_module_config, build_dataloader_config)
