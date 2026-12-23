"""Floor ``stats``: per-band temporal statistics and harmonics per pixel, randomly projected.

Per band over its observed months: mean, std, min, max and the first two annual
harmonics (cos/sin) = 8 x 25 = 200 features per pixel, then fixed seeded Gaussian
projections to the 128-d student and the 768-d teacher. No training. See
``floor_encoders.py``; the checkpoint is written by ``write_floor_ckpt.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from floor_common import (  # noqa: E402, F401
    build_common_components,
    floor_trainer_config_builder,
)
from floor_encoders import FloorModelConfig  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/floors/stats.py"


def build_model_config(common: CommonComponents) -> FloorModelConfig:
    """The temporal-statistics floor."""
    return FloorModelConfig(kind="stats", seed=0)


build_trainer_config = floor_trainer_config_builder(MODULE_PATH)
