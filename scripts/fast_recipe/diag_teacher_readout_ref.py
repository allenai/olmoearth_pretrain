"""The student-vs-teacher readout diagnostic on ``base_final_evals.py`` (v1.3 ViT-B).

For ``checkpoint_sweep_evals.py`` only (TRAIN_SCRIPT_PATH), e.g. on the reference
``v13_speedup_full_stack10_b`` step 667200. Model, train module, data and the 32
official tasks are ``base_final_evals.py``'s; the diagnostic tasks and readouts are
``diag_teacher_readout.py``'s (same task names, ``--bins diag_teacher``). The teacher
location tokens are the pooler width, 768 at ViT-B.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import base_final_evals as _recipe  # noqa: E402
from base_final_evals import (  # noqa: E402, F401
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from diag_teacher_readout import add_diag_tasks  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/diag_teacher_readout_ref.py"


def build_trainer_config(common: CommonComponents):
    """base_final_evals' trainer (base.py's plus the 32 final tasks) and the diagnostics."""
    return add_diag_tasks(_recipe.build_trainer_config(common), MODULE_PATH)
