"""Fast recipe: the factorized encoder with a ViT-S trunk (d384) on the lean 1-GPU path.

``lean_fact_base.py`` at the ``small_shallow_decoder`` size, the size of
``lean_v13_small.py`` (the best 4-h lean run so far): the cell stage (patches embedded at
256, two blocks within each patch cell) and one read per cell feed a 12-block d384 trunk
(6 heads) over the cells; AttentionPooler 384 with the detached [128, 64] student,
supervision and distillation heads; the preset's decoder (4 x d384, 6 heads); frozen
384-d targets, as v1.3 at this size. 128 samples per step, peak LR 2e-4, 2,000 warmup
steps, cosine over the wall-clock budget (``lean_common``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import lean_fact_base as fact  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_fact_small.py"
# Final-eval jobs rebuild the model with this module's builders (see lean_fact_base).
build_common_components = v13.build_common_components
SIZE_NAME = "small_shallow_decoder"
POOLER_DIM = 384
BATCH = 128
LR = 0.0002
WARMUP = 2000


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The factorized encoder with a ViT-S trunk, pooler 384, the preset's decoder."""
    return fact.build_fact_model_config(
        common,
        size_name=SIZE_NAME,
        pooler_dim=POOLER_DIM,
        decoder_dim=None,
        decoder_heads=None,
        decoder_depth=None,
    )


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
