"""Fast recipe: lean_v13_base with two masked views per sample and a contrastive term.

Otherwise identical to lean_v13_base.py (below). Each sample is masked twice
independently (same bucket shape) and both views run as one 2 x BATCH batch in the
same CUDA graph; every v1.3 loss is computed on both views, plus v1.2's instance
InfoNCE between the views' pooled location tokens (weight 0.05, tau 0.1), the setting
that learned faster early in the E5 A/B. ``FR_LEAN_CONTRAST=dense`` switches to the
per-location InfoNCE on the location tokens, ``none`` keeps the two views without a
contrast; the other ``FR_LEAN_*`` two-view knobs are in ``lean_common``.
``FR_LEAN_BATCH`` sets the samples per step (default 64, i.e. 128 encoder rows; lower
it if a bucket runs out of memory). See ``research/two_view.md``.

The v1.3 model and objective at ViT-B on the lean 1-GPU path, 4 h budget.

Same model as ``scripts/official/v1_3/base.py`` (``base_shallow_decoder``, AttentionPooler
768, supervision heads, detached [128, 64] student) and the same losses, optimizer and
clipping, trained by the lean path (``lean_common``): compact 32 px crops, fixed shape
buckets (``FR_LEAN_BUCKETS``, default ``v13_like``), GPU batch assembly and masking, one
CUDA graph per bucket. 64 samples per step, peak LR 1e-4, 2,000 warmup steps, then a
cosine over the wall-clock budget (``recipe_common``).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_v13_base_2view.py"
# Final-eval jobs (checkpoint_sweep_evals) rebuild the model with this; without it they
# fall back to default components (another tokenization) and the checkpoint will not load.
build_common_components = v13.build_common_components
BATCH = int(os.environ.get("FR_LEAN_BATCH", 64))
LR = 0.0001
WARMUP = 2000
NUM_VIEWS = 2
VIEW_CONTRAST = "instance"


def build_model_config(common: CommonComponents):
    """The v1.3 model (ViT-B)."""
    return v13.build_model_config(common)


def build_train_module_config(common: CommonComponents):
    """v1.3 losses/optimizer on the lean train module, two views + contrast."""
    return lc.build_train_module_config(
        common, BATCH, LR, WARMUP, num_views=NUM_VIEWS, view_contrast=VIEW_CONTRAST
    )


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
