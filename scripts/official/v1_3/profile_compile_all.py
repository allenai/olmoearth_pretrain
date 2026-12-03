"""``profile_interleave_compile.py`` compiled on every step (no eager blocks).

The interleaved run measured compiled steps 11% faster than eager, but compiled
steps drifted from ~0.21 s (all-compiled warmup) to ~0.28-0.30 s once the two
alternated. This run stays compiled throughout to measure its steady speed, and
keeps the gradient checks against eager (drop-path off in the check passes only).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_interleave_compile as base  # noqa: E402

from olmoearth_pretrain.internal.experiment import main  # noqa: E402

base.ALTERNATE = False

if __name__ == "__main__":
    main(
        common_components_builder=base.build_common_components,
        model_config_builder=base.build_model_config,
        train_module_config_builder=base.build_train_module_config,
        dataset_config_builder=base.build_dataset_config,
        dataloader_config_builder=base.build_dataloader_config,
        trainer_config_builder=base.build_trainer_config,
        visualize_config_builder=base.build_visualize_config,
    )
