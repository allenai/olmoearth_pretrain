"""Control arm for the full-depth-target ablation: the RC recipe with patch targets.

The v1.3 RC recipe (``../rc_ld1_pixtgt_offset_pix512.py``) with every speedup on, and
one change: ``pixel_targets`` off. The full-depth arm (``rc_full_depth_target.py``)
cannot use pixel targets (a pixel target is a projection of one pixel, and a full
target encoder would need a forward pass per pixel), so this arm drops them too and
the pair differs only in the target encoder.

THE CHANGE, AND ONLY IT: ``pixel_targets = False``. Each masked token is scored
against the projection of its whole patch, as in ``base.py``. Everything else is the
RC recipe: projection-only target, token exit depth 0, no EMA, the 1-layer
AttentionPooler, per-pixel location queries under a 512 budget, the sub-patch offset
loss (which acts on the location queries, not on the targets), cast-once bf16
weights, whole-forward compile, reserved cores, and the same in-loop evals.
"""

import logging
import sys
from pathlib import Path

# The ablations import the recipes from the directory above.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_train_module_config as _rc_build_train_module_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_trainer_config as _rc_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/rc_patch_targets.py"


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The RC train module with patch targets in place of pixel targets."""
    config = _rc_build_train_module_config(common)
    config.pixel_targets = False
    return config


def point_loop_evals_at(trainer_config, module_path: str):
    """Make the in-loop Beaker eval jobs rebuild the model from ``module_path``.

    The RC trainer config points them at the RC recipe, whose model differs from an
    ablation's (e.g. the full-depth arm's target encoder).
    """
    evaluator = trainer_config.callbacks["downstream_evaluator"]
    evaluator.beaker_eval_module_path = module_path
    return trainer_config


def build_trainer_config(common: CommonComponents):
    """The RC recipe's trainer and in-loop evals, pointed at this module."""
    return point_loop_evals_at(_rc_build_trainer_config(common), MODULE_PATH)


def run() -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
