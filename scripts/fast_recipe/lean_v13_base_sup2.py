"""Fast recipe: lean_v13_base with the supervision heads at base weight 2.0 (v1.3: 1.0).

Otherwise identical to lean_v13_base.py (below). The v1.3 model and objective at ViT-B on
the lean 1-GPU path, 4 h budget.

Same model as ``scripts/official/v1_3/base.py`` (``base_shallow_decoder``, AttentionPooler
768, supervision heads, detached [128, 64] student) and the same losses, optimizer and
clipping, trained by the lean path (``lean_common``): compact 32 px crops, fixed shape
buckets (``FR_LEAN_BUCKETS``, default ``v13_like``), GPU batch assembly and masking, one
CUDA graph per bucket. 64 samples per step, peak LR 1e-4, 2,000 warmup steps, then a
cosine over the wall-clock budget (``recipe_common``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_v13_base_sup2.py"
# Final-eval jobs (checkpoint_sweep_evals) rebuild the model with this; without it they
# fall back to default components (another tokenization) and the checkpoint will not load.
build_common_components = v13.build_common_components
SUPERVISION_BASE_WEIGHT = 2.0
BATCH = 64
LR = 0.0001
WARMUP = 2000


def build_model_config(common: CommonComponents):
    """The v1.3 model (ViT-B)."""
    config = v13.build_model_config(common)
    config.supervision_head_config = v13.build_supervision_head_config(
        base_weight=SUPERVISION_BASE_WEIGHT
    )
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
