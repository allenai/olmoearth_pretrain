"""FT-first efficient model, arm HC12-SPP: arm HC12 with the release's sub-patch AttentionPooler.

favyen 2026-12-14 (session PLAN_hc12_spp.md). ``rc_hc12.py`` (HC encoder: stage A
4 x d384 + 2 CLS per patch, stage B 12 x d768, no reconstructor; random patch size 1-8,
leak-fixed) with the mean pooler replaced by the release's ``AttentionPooler`` (depth 1:
one read + one self-attention, d768), reading the stage-B cell tokens (one per patch) at
their 2D cell positions. Location queries are sub-patch as in the release
(``max_location_queries``: random query stride among the divisors of the patch size that
fit the per-sample budget), with the budget raised from 512 to 1024.

``build_model_config`` also serves the two sibling arms:

* ``local_read`` (arm HC12-SPPL, ``rc_hc12_sppl.py``): each cell's queries read only the
  3x3 neighbourhood of cell tokens and self-attend within their own cell;
* ``pooler_dim`` 384 + ``kv_mlp_hidden`` 3072 (arm HC12-SPP384, ``rc_hc12_spp384.py``):
  the pooler runs entirely at d384 (see that recipe).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hc12 import build_model_config as _hc12_build_model_config  # noqa: E402
from rc_mp8 import (  # noqa: E402
    build_common_components,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)
from rc_mp8 import (  # noqa: E402
    build_dataloader_config as _mp_build_dataloader_config,
)

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

MAX_LOCATION_QUERIES = 1024


def build_model_config(
    common: CommonComponents,
    local_read: bool = False,
    pooler_dim: int | None = None,
    pooler_num_heads: int | None = None,
    kv_mlp_hidden: int | None = None,
) -> LatentMIMConfig:
    """HC12's model with the release AttentionPooler (depth 1) instead of the mean pooler."""
    config = _hc12_build_model_config(common)
    pooler = config.encoder_config.attention_pooler_config
    assert pooler is not None
    pooler.mean_pool = False
    pooler.local_read = local_read
    if pooler_dim is not None:
        # The decoder context projection, the supervision heads, the student and the
        # distillation back-projection all take their input width from pooler_dim.
        pooler.pooler_dim = pooler_dim
        pooler.attn_dim = None
        pooler.num_heads = pooler_num_heads
        pooler.kv_mlp_hidden = kv_mlp_hidden
        config.decoder_config.pooler_dim = pooler_dim
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Released-recipe dataloader with a 1024 location-query budget (release: 512)."""
    config = _mp_build_dataloader_config(common)
    config.max_location_queries = MAX_LOCATION_QUERIES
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
