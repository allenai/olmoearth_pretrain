"""``base.py`` scored on the pretrain-subset map probes (WorldCereal, CDL, canopy height).

For checkpoint_sweep_evals only (TRAIN_SCRIPT_PATH): the model, train module and
normalization are ``base.py``'s; the eval tasks are the catalog's pretrain-subset probes
that read ``PRETRAIN_SUBSET_H5PY_DIR`` (the #705 snapshot), with a random and a
geographic-holdout split each. They probe the 128-dim student at patch size 4, one
location token per patch, so a v1.3 checkpoint is scored on its shipped embedding.
(One query per pixel would give a 128x128 embedding grid, which the linear probe's
pixels-per-token rule, image size over grid size, rounds down to 0.) Used to compare
the #705 data A/B runs on the WorldCereal labels the rebuild fixed.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402, F401
    STUDENT_LOOP_EVAL_INTERVAL_STEPS,
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from base import build_trainer_config as _base_build_trainer_config  # noqa: E402
from olmo_core.train.common import Duration  # noqa: E402
from olmo_core.train.config import TrainerConfig  # noqa: E402

from olmoearth_pretrain.internal.all_evals import (  # noqa: E402
    EVAL_TASKS,
    MAP_MODALITY_PROBE_INPUT_SUFFIX,
)
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/base_pretrain_probe_evals.py"

#: Catalog probes on the pretrain-subset snapshot (PRETRAIN_SUBSET_H5PY_DIR).
PROBE_TASKS = tuple(
    f"pretrain_{target}{split}_{MAP_MODALITY_PROBE_INPUT_SUFFIX}"
    for target in ("worldcereal_probe", "cdl_probe", "canopy_regression")
    for split in ("", "_geo")
)
STUDENT_PATCH_SIZE = 4
STUDENT_DIM = 128


def pretrain_probe_tasks() -> dict:
    """The pretrain-subset probes on the 128-dim student, one location token per patch."""
    interval = Duration.steps(STUDENT_LOOP_EVAL_INTERVAL_STEPS)
    return {
        f"{name}_proj{STUDENT_DIM}": replace(
            EVAL_TASKS[name],
            patch_size=STUDENT_PATCH_SIZE,
            eval_on_student_location_tokens=True,
            eval_student_dim=STUDENT_DIM,
            eval_interval=interval,
        )
        for name in PROBE_TASKS
    }


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """base.py's trainer with only the pretrain-subset probes as its eval tasks."""
    trainer_config = _base_build_trainer_config(common)
    evaluator = trainer_config.callbacks["downstream_evaluator"]
    evaluator.tasks = pretrain_probe_tasks()
    evaluator.beaker_eval_module_path = MODULE_PATH
    return trainer_config
