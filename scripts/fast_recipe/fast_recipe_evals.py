"""The reference's 32-config final eval set, for fast-recipe modules.

Final-eval jobs (``checkpoint_sweep_evals.py`` with ``OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1``)
rebuild the recipe module named by ``TRAIN_SCRIPT_PATH`` and evaluate the tasks of its
``build_trainer_config(common).callbacks["downstream_evaluator"]`` -- whether or not
that callback is enabled -- restricted to ``OE_EVAL_TASK_SUBSET``. So a recipe is
scoreable on the 32 configs iff its trainer config carries them: call
:func:`set_final_eval_tasks` where a v1.3 recipe calls ``set_student_loop_evals``.

The tasks are built exactly as the reference-era modules built them (``v1_3/base.py``'s
18 student tasks, then the 14 of ``v1_3/ablations/final_eval_tasks.py``), and
``check_final_eval_tasks.py`` compares every field with the reference's W&B config.
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_OFFICIAL = _HERE.parent / "official"
# Search order: this folder, then v1_3/ablations, v1_3 (final_eval_tasks.py does
# ``from base import``), then scripts/official (for ``v1_2.base`` / ``v1_3.base``).
for _p in (_OFFICIAL, _OFFICIAL / "v1_3", _OFFICIAL / "v1_3" / "ablations", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_bins import FINAL_TASKS, SCREEN_TASKS  # noqa: E402
from final_eval_tasks import extra_final_eval_tasks  # noqa: E402
from v1_2.base import build_trainer_config as _v1_2_build_trainer_config  # noqa: E402
from v1_3 import base as v13  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.train.callbacks.evaluator_callback import (  # noqa: E402
    DownstreamTaskConfig,
)


def _catalog_trainer_config():
    """A v1.2 trainer config, only to read its task catalog (m-eurosat, PASTIS)."""
    stub = CommonComponents(
        run_name="final_eval_catalog",
        save_folder="/tmp/final_eval_catalog",
        training_modalities=[Modality.SENTINEL2_L2A.name],
    )
    return _v1_2_build_trainer_config(stub)


def final_eval_tasks() -> dict[str, DownstreamTaskConfig]:
    """The 32 tasks, in the order the reference-era eval modules ran them.

    Order matters slightly: evaluators run in dict order and the linear-probe tasks
    (the five PASTIS configs) draw their shuffles from the global RNG, which every
    embedding DataLoader advances.
    """
    trainer = _catalog_trainer_config()
    catalog = dict(trainer.callbacks["downstream_evaluator"].tasks)
    trainer = v13.set_student_loop_evals(trainer, v13.MODULE_PATH)
    tasks = {
        **trainer.callbacks["downstream_evaluator"].tasks,
        **extra_final_eval_tasks(catalog),
    }
    if sorted(tasks) != sorted(FINAL_TASKS):
        raise RuntimeError(
            "final eval tasks drifted from eval_bins.FINAL_TASKS: "
            f"extra {sorted(set(tasks) - set(FINAL_TASKS))}, "
            f"missing {sorted(set(FINAL_TASKS) - set(tasks))}"
        )
    return tasks


def screen_eval_tasks() -> dict[str, DownstreamTaskConfig]:
    """The screening subset (eval_bins.SCREEN_TASKS), same configs as in the 32."""
    tasks = final_eval_tasks()
    return {name: task for name, task in tasks.items() if name in SCREEN_TASKS}


def set_final_eval_tasks(trainer_config, module_path: str):
    """Give a v1.3-style trainer config the 32 final-eval tasks.

    Drop-in for ``v13.set_student_loop_evals(trainer_config, module_path)``: the evals
    run as Beaker jobs that rebuild ``module_path`` (if the recipe leaves the callback
    enabled), and final-eval jobs can pick any of the 32 by name. Leaves
    ``enabled`` alone; fast recipes turn in-loop evals off.
    """
    return v13.route_loop_evals_through_beaker(
        trainer_config, module_path, final_eval_tasks()
    )
