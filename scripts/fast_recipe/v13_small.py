"""Fast recipe: the v1.3 recipe with a ViT-Small encoder (``small_shallow_decoder``), 1 GPU, 4 h budget.

Same model as v1.3 (AttentionPooler, supervision heads, detached [128, 64] student) at
encoder width 384 (pooler width 384), 128 samples per step in one microbatch, peak LR 0.0002,
2,000 warmup steps, then a cosine over the wall-clock budget (recipe_common).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import recipe_common as rc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/v13_small.py"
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
    return rc.build_v13_sized_model_config(common, SIZE_NAME, POOLER_DIM)


def build_train_module_config(common: CommonComponents):
    """v1.3 train module, one microbatch of BATCH, time-budget cosine."""
    config = v13.build_train_module_config(common)
    config.rank_microbatch_size = BATCH
    config.optim_config.lr = LR
    config.scheduler = rc.time_budget_scheduler(WARMUP)
    config.compile_model_forward = True
    return config


def build_dataloader_config(common: CommonComponents):
    """v1.3 sampler, BATCH samples per step."""
    config = v13.build_dataloader_config(common)
    config.global_batch_size = BATCH
    config.num_workers = 18
    config.shared_batch_shapes = True
    return config


def build_trainer_config(common: CommonComponents):
    """Wall-clock budget, evals off, evals (when run) rebuild this module."""
    return rc.apply_fast_trainer(v13.build_trainer_config(common), MODULE_PATH)


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=v13.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=rc.build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=v13.build_visualize_config,
    )


if __name__ == "__main__":
    run()
