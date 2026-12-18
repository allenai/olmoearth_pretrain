"""``s1_meanstd_floor.py`` with the reference run's 32-task final eval set.

For checkpoint_sweep_evals only (TRAIN_SCRIPT_PATH): the model, train module and S1
normalization are ``s1_meanstd_floor.py``'s, and the eval tasks are its 18 plus the 14 in
``final_eval_tasks.py``, so step-667200 scores line up with the PR #695 reference's.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final_eval_tasks import add_final_eval_tasks  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402
from s1_meanstd_floor import (  # noqa: E402, F401
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from s1_meanstd_floor import (  # noqa: E402
    build_trainer_config as _recipe_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/s1_meanstd_floor_final_evals.py"


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """s1_meanstd_floor.py's trainer with the 32-task final eval set."""
    return add_final_eval_tasks(
        _recipe_build_trainer_config(common), common, MODULE_PATH
    )
