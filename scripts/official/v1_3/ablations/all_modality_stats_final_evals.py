"""``all_modality_stats.py`` with the PR #695 reference's 32-task final eval set.

For checkpoint_sweep_evals only (TRAIN_SCRIPT_PATH): the model, train module and
normalization are ``all_modality_stats.py``'s, and the eval tasks are its 18 plus the
14 in ``final_eval_tasks.py``, so step-667200 scores line up with PR #707's run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from all_modality_stats import (  # noqa: E402, F401
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from all_modality_stats import (  # noqa: E402
    build_trainer_config as _recipe_build_trainer_config,
)
from final_eval_tasks import add_final_eval_tasks  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/all_modality_stats_final_evals.py"


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """all_modality_stats.py's trainer with the 32-task final eval set."""
    return add_final_eval_tasks(
        _recipe_build_trainer_config(common), common, MODULE_PATH
    )
