"""Eval-only module: the NISAR s1nisar LP suite on a one-slot (nisar_naip_c_one_slot) checkpoint.

Same common components / model / train module as ``nisar_naip_c_one_slot.py`` so the checkpoint
loads; ``build_trainer_config`` carries only ``nisar_lp_tasks.suite_tasks(ONE_SLOT, "s1nisar")``.
Run by checkpoint_sweep_evals.py with OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1 (see
nisar_lp_tasks.py and ../README.md).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nisar_naip_c_one_slot as train_script  # noqa: E402
from nisar_lp_tasks import ONE_SLOT, suite_tasks, with_eval_tasks  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

build_common_components = train_script.build_common_components
build_model_config = train_script.build_model_config
build_train_module_config = train_script.build_train_module_config


def build_trainer_config(common: CommonComponents):  # type: ignore[no-untyped-def]
    """The training script's trainer config with only this suite's tasks."""
    trainer_config = train_script.build_trainer_config(common)
    return with_eval_tasks(trainer_config, suite_tasks(ONE_SLOT, "s1nisar"))
