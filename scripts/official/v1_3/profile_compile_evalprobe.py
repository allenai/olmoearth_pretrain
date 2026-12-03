"""``profile_interleave_compile.py`` compiled every step, no gradient checks, one eval-mode pass at step 500.

Diagnoses the compiled-step slowdown seen after the first gradient check (step 250)
in profile_compile_all.py: does it come from the extra compiled variants the check
adds, and would an in-loop eval (blocks in eval mode) trigger it too?
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_interleave_compile as base  # noqa: E402

from olmoearth_pretrain.internal.experiment import main  # noqa: E402

base.ALTERNATE = False
base.CHECKS = False
base.EVAL_PROBE_STEP = 500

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
