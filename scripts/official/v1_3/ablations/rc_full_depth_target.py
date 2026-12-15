"""Full-depth-target arm: the patch-target RC recipe with an EMA, full-depth teacher.

Compare against ``rc_patch_targets.py``, which is identical except for the target.
The question (from PR #661): with the target encoder now kept in eval mode, so
drop-path no longer randomises its output, does a full-depth EMA target train well?
Before #661 every full-depth target was a randomly thinned network (``drop_path=0.1``
on all 12 blocks), so earlier full-depth results do not answer it.

THE CHANGE, AND ONLY IT (relative to ``rc_patch_targets.py``):

* ``projection_only_target = False``: the target encoder is a full copy of the
  encoder, not just its patch embeddings.
* ``token_exit_cfg``: every modality exits after the last encoder block
  (``TARGET_EXIT_DEPTH``, the encoder depth), so each target token is the teacher's
  contextual output over the whole unmasked sample.
* ``ema_decay = EMA_DECAY``: the teacher follows the student by EMA, decay ramped
  linearly over training. A frozen randomly initialised 12-layer teacher would give
  meaningless targets. The values are the phase-2 ``emafull`` ablation's
  (``scripts/official/v1/ablations/base_launch_ablations.sh``).

Things that follow from the change, not separate choices:

* ``target_decode_only_from_projection = True``: the decode-only map modalities
  (worldcover, srtm, ...) are kept out of the target encoder's attention, and their
  targets are its exit-0 projection, as with the projection-only target. The student
  never embeds them, so their patch embeddings (the EMA teacher's too) stay at random
  init; at full depth they would otherwise mix that noise into every S1/S2/Landsat
  target.
* The target pass now runs the target encoder's AttentionPooler too (its output is
  discarded), and the target encoder is checkpointed: a second copy of the encoder.
* With ``compile_model_forward``, the first batches with a missing token compile new
  graphs mid-run (see ``LatentMIMTrainModuleConfig.compile_model_forward``).
"""

import logging
import sys
from pathlib import Path

# The ablations import the recipes from the directory above, and each other from here.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import ENCODER_SIZE_NAME  # noqa: E402
from rc_patch_targets import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_visualize_config,
    point_loop_evals_at,
)
from rc_patch_targets import (  # noqa: E402
    build_model_config as _patch_targets_build_model_config,
)
from rc_patch_targets import (  # noqa: E402
    build_train_module_config as _patch_targets_build_train_module_config,
)
from rc_patch_targets import (  # noqa: E402
    build_trainer_config as _patch_targets_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.internal.utils import MODEL_SIZE_ARGS  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/rc_full_depth_target.py"

# Exit after the last encoder block: the teacher's full output.
TARGET_EXIT_DEPTH = MODEL_SIZE_ARGS[ENCODER_SIZE_NAME]["encoder_depth"]
# (start, end) EMA decay, ramped linearly over training.
EMA_DECAY = (0.996, 1.0)


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The patch-target RC model with a full copy of the encoder as the target."""
    config = _patch_targets_build_model_config(common)
    assert config.encoder_config.depth == TARGET_EXIT_DEPTH, (
        f"TARGET_EXIT_DEPTH={TARGET_EXIT_DEPTH} is not the encoder depth "
        f"{config.encoder_config.depth}"
    )
    config.projection_only_target = False
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The patch-target RC train module with full-depth exits and an EMA teacher."""
    config = _patch_targets_build_train_module_config(common)
    config.token_exit_cfg = {
        modality: TARGET_EXIT_DEPTH for modality in config.token_exit_cfg
    }
    config.ema_decay = EMA_DECAY
    config.target_decode_only_from_projection = True
    return config


def build_trainer_config(common: CommonComponents):
    """The RC recipe's trainer and in-loop evals, pointed at this module."""
    return point_loop_evals_at(_patch_targets_build_trainer_config(common), MODULE_PATH)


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
