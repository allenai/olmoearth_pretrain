"""Fast recipe: the v1.3 model and objective at ViT-L (24 layers, width 1024) on the lean path.

The v1.3 model at ``large_shallow_decoder`` (encoder width 1024, depth 24, pooler 1024,
decoder depth 4; the [128, 64] student as at every size), 64 samples per step, peak LR
1e-4, 2,000 warmup steps, wall-clock cosine, trained by the lean path (``lean_common``).
For the multi-GPU scale-up runs, which set the batch and LR with ``FR_ARGS``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import recipe_common as rc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_v13_large.py"
# Final-eval jobs (checkpoint_sweep_evals) rebuild the model with this; without it they
# fall back to default components (another tokenization) and the checkpoint will not load.
build_common_components = v13.build_common_components
SIZE_NAME = "large_shallow_decoder"
POOLER_DIM = 1024
BATCH = 64
LR = 0.0001
WARMUP = 2000


def build_model_config(common: CommonComponents):
    """v1.3 at the large size."""
    return rc.build_v13_sized_model_config(common, SIZE_NAME, POOLER_DIM)


def build_train_module_config(common: CommonComponents):
    """v1.3 losses/optimizer on the lean train module."""
    return lc.build_train_module_config(common, BATCH, LR, WARMUP)


def build_dataloader_config(common: CommonComponents):
    """Lean loader, BATCH samples per step."""
    return lc.build_dataloader_config(common, BATCH)


def build_trainer_config(common: CommonComponents):
    """Wall-clock budget, evals off, evals (when run) rebuild this module."""
    return lc.build_trainer_config(common, MODULE_PATH)


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=v13.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=lc.build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=v13.build_visualize_config,
    )


if __name__ == "__main__":
    run()
