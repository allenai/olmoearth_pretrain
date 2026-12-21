"""FT-first efficient model, round 4 arm HClookup: HC12 with persistent fine tokens.

favyen 2026-12-21 (round 4, run #14). ``rc_hc12.py`` (HC with a 12-block stage B, leak
fix, random patch size 1-8) plus the LookupViT-style lookup path (arXiv 2407.12753; see
``HierarchicalClsConfig``): the stage-A sequence persists through stage B as fine
tokens; around every ``LOOKUP_EVERY``-th stage-B block the cell tokens gather from the
fine tokens and the fine tokens are updated from the cell tokens (cross-attention at
``LOOKUP_ATTN_DIM`` + a d192-bottleneck MLP); a final gather builds the encoder output
from the final fine tokens.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hc12 import build_model_config as _hc12_build_model_config  # noqa: E402
from rc_mp8 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

LOOKUP_EVERY = 1
LOOKUP_ATTN_DIM = 192
LOOKUP_NUM_HEADS = 6
LOOKUP_MLP_DIM = 192


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """HC12's model config with the lookup path switched on."""
    config = _hc12_build_model_config(common)
    hc = config.encoder_config.hcls_config
    hc.lookup_every = LOOKUP_EVERY
    hc.lookup_attn_dim = LOOKUP_ATTN_DIM
    hc.lookup_num_heads = LOOKUP_NUM_HEADS
    hc.lookup_mlp_dim = LOOKUP_MLP_DIM
    return config


def run() -> None:
    """Run the experiment (MP train module)."""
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
