"""Fast recipe: ``lean_fact_base`` with the v1.3 decoder (4 x d768) instead of 4 x d384.

The control for the decoder width: the factorized encoder of ``lean_fact_base.py`` with
v1.3's ``base_shallow_decoder`` decoder, so a pair of runs separates the encoder change from
the decoder change. About 2.2x fewer training FLOPs per sample than ViT-B v1.3 on the
``v13_like`` buckets (``lean_fact_base``: 3.7x). Everything else is ``lean_fact_base``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import lean_fact_base as fact  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/lean_fact_dec768.py"
# Final-eval jobs rebuild the model with this module's builders (see lean_fact_base).
build_common_components = v13.build_common_components
BATCH = fact.BATCH
LR = fact.LR
WARMUP = fact.WARMUP


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The factorized encoder with the v1.3 decoder (4 x d768, 12 heads)."""
    return fact.build_fact_model_config(
        common, decoder_dim=768, decoder_heads=12, decoder_depth=4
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
