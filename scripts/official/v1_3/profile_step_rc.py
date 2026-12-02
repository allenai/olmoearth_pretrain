"""``profile_step.py`` for the RC recipe with the sub-patch offset loss.

Same instrumentation and profiler as ``profile_step.py`` (importing it applies the
``record_function`` ranges and the per-rank all-reduce timing), but the model, data and
train module come from ``rc_ld1_pixtgt_offset_pix512.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from olmo_core.train.common import Duration, LoadStrategy  # noqa: E402
from profile_step import (  # noqa: E402
    PROFILE_ACTIVE,
    PROFILE_STEPS,
    WANDB_PROJECT,
    AnnotatedProfilerCallback,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_trainer_config as _rc_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402


def build_trainer_config(common: CommonComponents):
    """The RC trainer minus evals/checkpointing, plus annotated profiling."""
    trainer_config = _rc_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(PROFILE_STEPS)
    trainer_config.load_strategy = LoadStrategy.never
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.add_callback(
        "profiler",
        AnnotatedProfilerCallback(
            skip_first=50,
            warmup=5,
            active=PROFILE_ACTIVE,
            enable_cuda_sync_events=True,
        ),
    )
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
