"""Floor ``vit_random``: the v13_base model (v1.3 ViT-B stack) with untrained weights.

The architecture is ``scripts/fast_recipe/v13_base.py``'s (``V13Recipe`` defaults: ViT-B
``base_shallow_decoder``, d768 AttentionPooler, [128, 64] student with output LayerNorm).
The weights are its random init under ``seed_all(0)``, saved by ``write_floor_ckpt.py``;
the eval job loads that file, so the floor does not depend on the job's own init. Like
the other floors there is no train module (eager forward under bf16 autocast).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from floor_common import (  # noqa: E402, F401
    build_common_components,
    floor_trainer_config_builder,
)
from recipe_common import V13Recipe  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/floors/vit_random.py"
build_model_config = V13Recipe(MODULE_PATH).build_model_config
build_trainer_config = floor_trainer_config_builder(MODULE_PATH)
