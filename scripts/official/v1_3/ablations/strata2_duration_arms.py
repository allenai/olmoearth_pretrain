"""Pretraining-duration sweep on the v1.3 Base recipe (Strata batch-2 ``ctrl_s1`` arm).

Each arm is ``ctrl_s1`` (the release recipe + its never-trained slow EMA copy, data seed 1; launch
with ``--init_seed=1``) with the schedule scaled from the release's 667,200 steps (300 epochs of the
full pool). The cosine LR schedule reads ``trainer.max_steps``, so it stretches with the run; warmup
stays 8,000 steps. Nothing else in the recipe depends on the step count (``ema_decay`` is
(1.0, 1.0) and the Strata teachers are off). Reference at 1x: ``ctrl_s1`` (same seeds), with the
release and ``ctrl_s2`` for the seed-noise floor.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

from olmo_core.train.common import Duration

sys.path.insert(0, str(Path(__file__).resolve().parent))

import strata2_arms  # noqa: E402


def make_duration_arm(scale: float, module_path: str) -> SimpleNamespace:
    """Builders for ``ctrl_s1`` trained for ``scale`` x the release's steps."""
    base = strata2_arms.make_arm("ctrl_s1", module_path)
    steps = round(strata2_arms.RELEASE_STEPS * scale)

    def build_trainer_config(common):
        config = base.build_trainer_config(common)
        config.max_duration = Duration.steps(steps)
        return config

    def run() -> None:
        strata2_arms.main(
            common_components_builder=base.build_common_components,
            model_config_builder=base.build_model_config,
            train_module_config_builder=base.build_train_module_config,
            dataset_config_builder=base.build_dataset_config,
            dataloader_config_builder=base.build_dataloader_config,
            trainer_config_builder=build_trainer_config,
            visualize_config_builder=strata2_arms.build_visualize_config,
        )

    return SimpleNamespace(
        build_common_components=base.build_common_components,
        build_model_config=base.build_model_config,
        build_train_module_config=base.build_train_module_config,
        build_dataset_config=base.build_dataset_config,
        build_dataloader_config=base.build_dataloader_config,
        build_trainer_config=build_trainer_config,
        run=run,
    )
