"""What every floor module shares: v1.3's common components and the 32 final-eval tasks.

A floor module is an eval-only recipe module (``TRAIN_SCRIPT_PATH`` of a final-eval job):
``build_model_config`` returns the untrained model, ``build_trainer_config`` carries the
32 tasks (:func:`fast_recipe_evals.set_final_eval_tasks`), and ``build_common_components``
is v1.3's, as in ``base_final_evals.py``. Floors define no ``build_train_module_config``:
the eval job then wraps the bare model in a mock train module (no DDP, no compile, no
cast-once) and loads the floor's ``weights.pth`` into it with ``load_state_dict``.
"""

import sys
from pathlib import Path

_FAST_RECIPE = Path(__file__).resolve().parent.parent
for _p in (Path(__file__).resolve().parent, _FAST_RECIPE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# fast_recipe_evals puts scripts/official (v1_3.base) on sys.path.
from fast_recipe_evals import set_final_eval_tasks  # noqa: E402
from v1_3.base import build_common_components  # noqa: E402, F401
from v1_3.base import build_trainer_config as _v13_build_trainer_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402


def floor_trainer_config_builder(module_path: str):
    """``build_trainer_config`` for a floor module at ``module_path``: the 32 tasks."""

    def build_trainer_config(common: CommonComponents):
        """v1.3's trainer with the 32 final-eval tasks (only the tasks are read)."""
        return set_final_eval_tasks(_v13_build_trainer_config(common), module_path)

    return build_trainer_config
