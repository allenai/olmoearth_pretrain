"""Full-depth-target arm of the v1.3 recipe (``base.py``), the reference for the S1 runs.

Relative to ``base.py``, and only this:

* ``pixel_targets = False``: patch targets (the full-depth target cannot use pixel
  targets).
* ``projection_only_target = False``: the target encoder is a full copy of the
  encoder, not just its patch embeddings.
* ``token_exit_cfg``: every modality exits after the last encoder block
  (``TARGET_EXIT_DEPTH``, the encoder depth), so each target token is the teacher's
  contextual output over the whole unmasked sample.
* ``ema_decay = EMA_DECAY``: the teacher follows the student by EMA, decay ramped
  linearly over training. A frozen randomly initialised teacher would give
  meaningless targets.

Normalization is ``base.py``'s (``computed.json``) with no S1 noise mask; the
``full_depth_s1clean_*`` recipes change only that.
"""

import logging
import sys
from pathlib import Path

# The ablations import the recipe from the directory above.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402
    ENCODER_SIZE_NAME,
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_visualize_config,
    set_student_loop_evals,
)
from base import build_model_config as _base_build_model_config  # noqa: E402
from base import (  # noqa: E402
    build_train_module_config as _base_build_train_module_config,
)
from olmo_core.train.config import TrainerConfig  # noqa: E402
from v1_2.base import build_trainer_config as _v1_2_build_trainer_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.internal.utils import MODEL_SIZE_ARGS  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/ablations/full_depth_target.py"

# Exit after the last encoder block: the teacher's full output.
TARGET_EXIT_DEPTH = MODEL_SIZE_ARGS[ENCODER_SIZE_NAME]["encoder_depth"]
# (start, end) EMA decay, ramped linearly over training.
EMA_DECAY = (0.996, 1.0)


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The v1.3 model with a full copy of the encoder as the target."""
    config = _base_build_model_config(common)
    assert config.encoder_config.depth == TARGET_EXIT_DEPTH, (
        f"TARGET_EXIT_DEPTH={TARGET_EXIT_DEPTH} is not the encoder depth "
        f"{config.encoder_config.depth}"
    )
    config.projection_only_target = False
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Patch targets, full-depth exits and an EMA teacher."""
    config = _base_build_train_module_config(common)
    config.pixel_targets = False
    config.token_exit_cfg = {
        modality: TARGET_EXIT_DEPTH for modality in config.token_exit_cfg
    }
    config.ema_decay = EMA_DECAY
    return config


def trainer_config(common: CommonComponents, module_path: str) -> TrainerConfig:
    """base.py's trainer, its in-loop eval jobs rebuilding the model from ``module_path``."""
    return set_student_loop_evals(_v1_2_build_trainer_config(common), module_path)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    """Build the trainer config."""
    return trainer_config(common, MODULE_PATH)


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
