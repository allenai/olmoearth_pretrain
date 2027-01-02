"""The student-vs-teacher readout diagnostic on ``lean_v13_large.py`` (ViT-L, 1024-d teacher).

For ``checkpoint_sweep_evals.py`` only (TRAIN_SCRIPT_PATH), e.g. on a scale22h run's final
checkpoint. Model, train module, data and the 32 official tasks are ``lean_v13_large.py``'s;
the diagnostic tasks and readouts are ``diag_teacher_readout.py``'s (same task names,
``--bins diag_teacher``). The teacher location tokens are the pooler width.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import lean_v13_large as _recipe  # noqa: E402
from diag_teacher_readout import add_diag_tasks  # noqa: E402
from lean_v13_large import (  # noqa: E402, F401
    build_common_components,
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/diag_teacher_readout_large.py"
build_dataset_config = lc.build_dataset_config


def build_trainer_config(common: CommonComponents):
    """lean_v13_large's trainer (32 official tasks, evals off) plus the diagnostic tasks."""
    return add_diag_tasks(_recipe.build_trainer_config(common), MODULE_PATH)
