"""FT-first efficient model, arm MP8: the RELEASED v1.3 recipe with an 8-block encoder and a mean pooler.

favyen 2026-12-11 (session PLAN_meanpool.md, Part 1). Relative to the released recipe
(``v1_3/rc_ld1_pixtgt_offset_pix512.py``, the same base as arms R4/R8):

* encoder depth 8 (``ENCODER_DEPTH``), still d768 / 12 heads / MLP 4x; decoder unchanged;
* the AttentionPooler is replaced by a parameter-free ``MeanPooler``
  (``AttentionPoolerConfig.mean_pool``): each patch cell's location token is the mean of
  the encoder's visible output tokens there (all timesteps, modalities, band sets), then a
  LayerNorm. The decoder, the supervision heads and the detached d128/d64 student with its
  distillation read these tokens as before. Cells with no visible token are dropped from
  the decoder's keys and from the supervision / distillation losses;
* one location token per patch (``max_location_queries`` None, so no per-pixel location
  queries); the sub-patch offset loss stays off, as in R4/R8;
* the release's random patch size (NOT fixed like R4/R8).

Trainer as R8 (arm A's: no in-loop evals, permanent checkpoints every 20k steps, all kept).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components,
    build_dataset_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_dataloader_config as _rc_build_dataloader_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_model_config as _rc_build_model_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_train_module_config as _rc_build_train_module_config,
)
from rc_ps8 import build_trainer_config  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

ENCODER_DEPTH = 8
SUBPATCH_OFFSET_LOSS_WEIGHT = 0.0


def build_model_config(
    common: CommonComponents, depth: int = ENCODER_DEPTH
) -> LatentMIMConfig:
    """Released-recipe model with a ``depth``-block encoder and the MeanPooler."""
    config = _rc_build_model_config(common)
    config.encoder_config.depth = depth
    pooler = config.encoder_config.attention_pooler_config
    assert pooler is not None
    pooler.mean_pool = True
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Released-recipe dataloader (random patch size) with one location query per patch."""
    config = _rc_build_dataloader_config(common)
    config.max_location_queries = None
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Released-recipe train module (pixel targets), offset loss off."""
    config = _rc_build_train_module_config(common)
    config.subpatch_offset_loss_weight = SUBPATCH_OFFSET_LOSS_WEIGHT
    return config


def run(model_config_builder=build_model_config) -> None:
    """Run the experiment."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=model_config_builder,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
