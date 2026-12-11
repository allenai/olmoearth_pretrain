"""FT-first efficient model, arm HC: a two-stage encoder with per-patch CLS tokens.

favyen 2026-12-11 (session PLAN_leakfix_hcls.md, Run 2). Same recipe as arm MP8
(``rc_mp8.py``: the released v1.3 recipe, random patch size 1-8 with the per-patch-resize
leak fix, mean pooler, one location token per patch, pixel targets, supervision heads,
d128/d64 student, offset loss off, R8's trainer), with the encoder replaced by
``HierarchicalClsConfig``:

* stage A: 4 blocks, d384, 6 heads, MLP 4x, global attention over the visible tokens
  plus 2 CLS tokens per spatial patch (learned init shared across patches, RoPE at the
  patch's (row, col), time = the sample's temporal centre); CLS tokens read only visible
  tokens;
* stage B: the encoder's 8 blocks at d768 / 12 heads on one token per patch,
  ``LayerNorm(concat(CLS1, CLS2))``, spatial-only RoPE; then the final norm and the mean
  pooler (one all-visible token per cell, so it reduces to its LayerNorm).

The patch embeddings stay at d768 (so the frozen projection-only targets are v1.3's), then
a learned Linear(768 -> 384) and composite encodings at d384 feed stage A.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_mp8 import build_model_config as _mp_build_model_config  # noqa: E402
from rc_mp8 import run  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.flexi_vit import HierarchicalClsConfig  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

STAGE_B_DEPTH = 8


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """MP recipe (mean pooler) with the two-stage per-patch CLS encoder."""
    config = _mp_build_model_config(common, depth=STAGE_B_DEPTH)
    config.encoder_config.hcls_config = HierarchicalClsConfig(
        stage_a_dim=384, stage_a_depth=4, stage_a_num_heads=6, num_cls=2
    )
    return config


if __name__ == "__main__":
    run(model_config_builder=build_model_config)
