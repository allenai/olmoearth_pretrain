"""Fast recipe: lean ViT-S with 576-wide location tokens (between ViT-S 384 and ViT-B 768).

Catalog PASTIS and m-eurosat linear-probe the location tokens; at ViT-S they are 384 wide.
Otherwise as ``lean_v13_small.py``:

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

MODULE_PATH = "scripts/fast_recipe/lean_v13_small_p576.py"
# Final-eval jobs (checkpoint_sweep_evals) rebuild the model with this; without it they
# fall back to default components (another tokenization) and the checkpoint will not load.
build_common_components = v13.build_common_components
SIZE_NAME = "small_shallow_decoder"
POOLER_DIM = 576
BATCH = 128
LR = 0.0002
WARMUP = 2000


def build_model_config(common: CommonComponents):
    """v1.3 at the small size."""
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
