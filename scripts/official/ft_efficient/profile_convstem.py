"""Profiled short run of arm R8 or arm N (conv stem), to attribute N's extra step time.

``v1_3/profile_step.py``'s instrumentation (``prof/*`` record_function ranges, per-rank
all-reduce wait timing, annotated profiler tables in the rank-0 log) on the arm R8 /
arm N recipe, plus ranges around the patch embeddings and the conv stem. A run name
containing ``R8`` profiles arm R8, otherwise arm N (the launched job sees the run name,
not the launcher's environment). Nothing is saved or loaded.

    python scripts/official/ft_efficient/profile_convstem.py launch profile_convstem_N \
        ai2/jupiter --trainer.hard_stop='{"unit":"steps","value":100}' ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from olmo_core.train.common import Duration, LoadStrategy  # noqa: E402
from profile_step import (  # noqa: E402
    PROFILE_ACTIVE,
    PROFILE_STEPS,
    AnnotatedProfilerCallback,
    _annotate,
)
from rc_ps8 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_train_module_config,
    build_visualize_config,
)
from rc_ps8 import build_model_config as _r8_build_model_config  # noqa: E402
from rc_ps8 import build_trainer_config as _r8_build_trainer_config  # noqa: E402
from rc_ps8_convstem import build_model_config as _n_build_model_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchEmbed  # noqa: E402
from olmoearth_pretrain.nn.flexi_vit import MultiModalPatchEmbeddings  # noqa: E402

ARM = "R8" if len(sys.argv) > 2 and "R8" in sys.argv[2] else "N"
build_model_config = _n_build_model_config if ARM == "N" else _r8_build_model_config
MultiModalPatchEmbeddings.forward = _annotate(
    MultiModalPatchEmbeddings.forward, "prof/patch_embeddings"
)
FlexiPatchEmbed._apply_conv_stem = _annotate(
    FlexiPatchEmbed._apply_conv_stem, "prof/conv_stem"
)


def build_trainer_config(common: CommonComponents):
    """Arm R8's trainer minus checkpointing, plus annotated profiling."""
    trainer_config = _r8_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(PROFILE_STEPS)
    trainer_config.load_strategy = LoadStrategy.never
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks["wandb"].project = "2026_12_05_ft_efficient_smoke"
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
