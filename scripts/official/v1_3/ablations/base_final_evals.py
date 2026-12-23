"""``base.py`` with the PR #695 reference's 32-task final eval set.

For checkpoint_sweep_evals only (TRAIN_SCRIPT_PATH): the model, train module and
normalization are ``base.py``'s, and the eval tasks are its 18 student tasks plus the
14 in ``final_eval_tasks.py``, so step-667200 scores of runs trained with ``base.py``
(and of earlier runs with the same model, such as PR #707's
``v13_speedup_full_stack10_worldcover``) are scored on the same 32 configs by the
same eval code.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402, F401
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from base import build_trainer_config as _base_build_trainer_config  # noqa: E402
from final_eval_tasks import add_final_eval_tasks  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/base_final_evals.py"


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """base.py's trainer with the 32-task final eval set."""
    return add_final_eval_tasks(_base_build_trainer_config(common), common, MODULE_PATH)
