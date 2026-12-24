"""Fast recipe (lean_v13_small with the CDL and WorldCereal heads at 3x weight): the v1.3 model and objective at ViT-S on the lean 1-GPU path, 4 h budget.

``v13_small.py`` (encoder width 384, pooler 384, 128 samples per step, peak LR 2e-4,
2,000 warmup steps, wall-clock cosine) trained by the lean path (``lean_common``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import recipe_common as rc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_v13_small_cropsup.py"
# Crop-map supervision heads (CDL, WorldCereal) at this multiple of their v1.3 weight.
CROP_HEAD_WEIGHT_MULT = 3.0
# Final-eval jobs (checkpoint_sweep_evals) rebuild the model with this; without it they
# fall back to default components (another tokenization) and the checkpoint will not load.
build_common_components = v13.build_common_components
SIZE_NAME = "small_shallow_decoder"
POOLER_DIM = 384
BATCH = 128
LR = 0.0002
WARMUP = 2000


def build_model_config(common: CommonComponents):
    """v1.3 at the small size."""
    config = rc.build_v13_sized_model_config(common, SIZE_NAME, POOLER_DIM)
    sup = config.supervision_head_config
    assert sup is not None
    for name in ("cdl", "worldcereal"):
        sup.modality_configs[name].weight *= CROP_HEAD_WEIGHT_MULT
    return config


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
