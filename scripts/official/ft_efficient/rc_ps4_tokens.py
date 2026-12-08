"""FT-first efficient model, arms J / K / L: arm R4 with fewer encoder tokens for time or modality.

Arm R4 (``rc_ps4.py``: the released OlmoEarth-v1_3-Base recipe at a fixed patch size 4)
spends one encoder token per (modality, cell, timestep): a 12-month S2+S1 input at
patch size 4 has 4x the tokens of patch size 8 and 24x those of one timestep. These
arms keep the patch size 4 spatial detail and merge tokens over time or modality before
the transformer blocks (``olmoearth_pretrain/nn/token_grouping.py``):

* J (``rc_ps4_tstack4.py``): temporal stacking, 4 consecutive timesteps per token
  (constant factor; 12 timesteps -> 3 tokens per cell and modality).
* K (``rc_ps4_txattn4.py``): temporal cross-attention, ``min(T, 4)`` learned queries per
  cell and modality (constant count, capped at the number of timesteps).
* L (``rc_ps4_modfuse.py``): early modality fusion, one token per (cell, timestep) for
  Sentinel-2 + Sentinel-1 + Landsat.

Only the encoder sees merged tokens: the projection-only targets (pixel targets, which
skip the encoder's attention), the decoder queries and the losses stay per original
(modality, timestep) token. A merged token is visible to the encoder iff one of its
members is, and only visible members contribute, so masked inputs never reach it. The
pooler, supervision heads and student read the location tokens as in R4.

Everything else is R4: data, masking, the 3072-token budget per instance (counted on
the original tokens, so each step's data equals R4's while the encoder runs on fewer
tokens), 512 location queries per sample, batch 512, 667,200 steps, no in-loop evals,
permanent checkpoints every 20,000 steps, all kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4 import build_dataloader_config, run  # noqa: E402
from rc_ps4 import build_model_config as _r4_build_model_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.token_grouping import TokenGroupingConfig  # noqa: E402

GROUP_SIZE = 4


def model_config_builder(mode: str):
    """``build_model_config`` for R4 plus ``mode`` token grouping."""

    def build_model_config(common: CommonComponents) -> LatentMIMConfig:
        config = _r4_build_model_config(common)
        config.encoder_config.token_grouping_config = TokenGroupingConfig(
            mode=mode,
            group_size=GROUP_SIZE,
            num_heads=config.encoder_config.num_heads,
        )
        return config

    return build_model_config


def run_mode(mode: str) -> None:
    """Run R4 with ``mode`` token grouping."""
    run(
        model_config_builder=model_config_builder(mode),
        dataloader_config_builder=build_dataloader_config,
    )
