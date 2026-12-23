"""``v1_3/base.py`` with the reference's 32-config final eval set (eval module only).

For ``checkpoint_sweep_evals.py`` (TRAIN_SCRIPT_PATH): the model, train module and data
are base.py's, the eval tasks are the 32 of :mod:`fast_recipe_evals`. Use it to score any
checkpoint with base.py's architecture (the reference ``v13_speedup_full_stack10_b``, the
#705 A/B arms, ...) on the same 32 configs, and as the template for a recipe that keeps
its in-loop evals elsewhere: re-export the recipe's builders, wrap its trainer config.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fast_recipe_evals import set_final_eval_tasks  # noqa: E402
from v1_3.base import (  # noqa: E402, F401
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from v1_3.base import build_trainer_config as _base_build_trainer_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/base_final_evals.py"


def build_trainer_config(common: CommonComponents):
    """base.py's trainer with the 32 final-eval tasks."""
    return set_final_eval_tasks(_base_build_trainer_config(common), MODULE_PATH)
