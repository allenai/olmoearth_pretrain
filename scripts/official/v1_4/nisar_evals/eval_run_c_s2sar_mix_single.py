"""Eval-only module: the S2 / S1 / NISAR LP suite ``s2sar_mix_single`` on a run C (nisar_naip_c) checkpoint.

Same common components / model / train module as ``nisar_naip_c.py`` so the checkpoint
loads; ``build_trainer_config`` carries only ``nisar_lp_tasks.suite_tasks(RUN_C, "s2sar_mix_single")``.
Run by checkpoint_sweep_evals.py with OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1 (see
nisar_lp_tasks.py and ../README.md).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nisar_naip_c as train_script  # noqa: E402
from nisar_lp_tasks import RUN_C, suite_tasks, with_eval_tasks  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402

build_common_components = train_script.build_common_components
build_model_config = train_script.build_model_config
build_train_module_config = train_script.build_train_module_config


def build_trainer_config(common: CommonComponents):  # type: ignore[no-untyped-def]
    """The training script's trainer config with only this suite's tasks."""
    trainer_config = train_script.build_trainer_config(common)
    return with_eval_tasks(trainer_config, suite_tasks(RUN_C, "s2sar_mix_single"))
