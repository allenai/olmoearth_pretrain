"""v1.3 recipe with S2 through the R1 front-end, ``expand`` mode (see r1_front_common.py); run v1_3_r1front_expand."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from r1_front_common import (  # noqa: E402
    build_common_components,
    build_train_module_config,
    model_config_builder,
    run,
    trainer_config_builder,
)

MODULE_PATH = "scripts/official/v1_3/r1_front/r1_expand.py"

# Module-level builders for checkpoint_sweep_evals.py (the in-loop eval jobs import this script as TRAIN_SCRIPT_PATH).
build_model_config = model_config_builder("expand")
build_trainer_config = trainer_config_builder(MODULE_PATH)
__all__ = ["build_common_components", "build_model_config", "build_train_module_config", "build_trainer_config"]

if __name__ == "__main__":
    run("expand", MODULE_PATH)
