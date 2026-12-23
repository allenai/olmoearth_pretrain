"""Floor ``raw``: every month's normalized band values per pixel, randomly projected.

12 calendar months x 25 bands (S2 12, S1 2, Landsat 11) = 300 features per pixel, centred,
then fixed seeded Gaussian projections to the 128-d student (proj64 reads its first 64
dims) and the 768-d teacher. No training. See ``floor_encoders.py``; the checkpoint is
written by ``write_floor_ckpt.py``.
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

MODULE_PATH = "scripts/fast_recipe/floors/raw.py"


def build_model_config(common: CommonComponents) -> FloorModelConfig:
    """The raw-pixel floor."""
    return FloorModelConfig(kind="raw", seed=0)


build_trainer_config = floor_trainer_config_builder(MODULE_PATH)
