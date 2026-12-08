"""FT-first efficient model, arm G: arm A (``ps8.py``) with mixed-resolution tokens.

Arm A tokenizes everything at patch size 8. Here the encoder input keeps patch size 8
in most of the scene but splits the most heterogeneous 8x8 cells into four
patch-size-4 tokens ("split where complex", ``olmoearth_pretrain/nn/mixres.py``):

* per cell, a deterministic pixel-heterogeneity score (within-cell variance per band
  and timestep over the encoder-visible Sentinel-2 / Sentinel-1 / Landsat pixels,
  normalized per modality and summed); the top fraction ``k`` of the encoder-visible
  cells are split;
* ``k`` is drawn uniformly from ``MIXRES_FRACTION_RANGE`` for every training forward
  (per micro-batch and rank), so the model sees everything from pure ps8 to 40% of
  the cells at ps4; fine-tuning then picks a fixed ``k`` (e.g. 0.25). The range is
  0-0.4 rather than 0-0.5 for the 5-day budget: the 0-0.5 smoke ran 1.8x arm A's
  model time per step (0.448 vs 0.249 s), about 0.64 s/step wall = 4.9 days;
* both token sizes come from the FlexiViT patch embedding and sit at their own
  centres in one RoPE frame; the AttentionPooler reads the mixed set onto the
  patch-size-8 location-query grid, so the decoder, targets and losses are arm A's.

Everything else is arm A, except:

* every permanent checkpoint (20k) is kept (``max_checkpoints=None``; olmo_core
  otherwise prunes to the last 3);
* rank micro-batch 32 instead of 64 (same global batch 512 and gradients): up to
  2.5x the encoder tokens (k = 0.5) ran out of memory at micro-batch 64 (smoke2).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ps8 import build_model_config as _ps8_build_model_config  # noqa: E402
from ps8 import (
    build_train_module_config as _ps8_build_train_module_config,  # noqa: E402
)
from ps8 import build_trainer_config as _ps8_build_trainer_config  # noqa: E402
from ps8 import run  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

MIXRES_FRACTION_RANGE = [0.0, 0.4]
RANK_MICROBATCH_SIZE = 32


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm A model with mixed ps8/ps4 encoder tokens in training."""
    config = _ps8_build_model_config(common)
    config.encoder_config.mixres_fraction_range = list(MIXRES_FRACTION_RANGE)
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm A train module at a smaller rank micro-batch (more encoder tokens)."""
    config = _ps8_build_train_module_config(common)
    config.rank_microbatch_size = RANK_MICROBATCH_SIZE
    return config


def build_trainer_config(common: CommonComponents):
    """Arm A trainer, keeping every permanent checkpoint."""
    trainer_config = _ps8_build_trainer_config(common)
    trainer_config.callbacks["checkpointer"].max_checkpoints = None
    return trainer_config


if __name__ == "__main__":
    import ps8

    ps8.build_trainer_config = build_trainer_config
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
    )
