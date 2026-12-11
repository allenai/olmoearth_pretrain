"""FT-first efficient model, arm MP6: arm MP8 (``rc_mp8.py``) with a 6-block encoder.

favyen 2026-12-11 (session PLAN_meanpool.md, Part 1): the released v1.3 recipe with a
MeanPooler, one location token per patch, random patch size, encoder depth 6.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_mp8 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_mp8 import build_model_config as _mp8_build_model_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

ENCODER_DEPTH = 6


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm MP8's model with a 6-block encoder."""
    return _mp8_build_model_config(common, depth=ENCODER_DEPTH)


if __name__ == "__main__":
    run(model_config_builder=build_model_config)
