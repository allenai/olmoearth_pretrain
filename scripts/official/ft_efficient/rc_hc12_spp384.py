"""FT-first efficient model, arm HC12-SPP384: arm HC12-SPP with the pooler at d384.

favyen 2026-12-14 (session PLAN_hc12_spp.md): "from stage B output it goes
768 -> 3072 -> 384 but the location token MLP layers would be 384 -> 1536 -> 384 and
then attention runs at 384-dim". ``rc_hc12_spp.py`` (global pooler) with

* ``pooler_dim`` 384, 6 heads (head dim 64, as the encoder's 12 x 64), no decoupled
  ``attn_dim``: learned query, read cross-attention, self-attention and the blocks'
  MLPs (384 -> 1536 -> 384) all at d384;
* the read's K/V source = ``Mlp(768 -> 3072 -> 384)`` on ``LayerNorm(stage-B output)``
  (``kv_mlp_hidden``), replacing the single Linear.

The location tokens are 384-d. Nothing new is needed downstream: the decoder's context
projection (``Linear(pooler_dim -> 768)``), the supervision heads, the student
(``Linear(pooler_dim -> 128)``) and the distillation back-projections (``-> pooler_dim``)
are all sized from ``pooler_dim``; the pixel targets do not touch the location tokens.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hc12_spp import build_model_config as _spp_build_model_config  # noqa: E402
from rc_hc12_spp import run  # noqa: E402

POOLER_DIM = 384
POOLER_NUM_HEADS = 6
KV_MLP_HIDDEN = 3072

build_model_config = partial(
    _spp_build_model_config,
    pooler_dim=POOLER_DIM,
    pooler_num_heads=POOLER_NUM_HEADS,
    kv_mlp_hidden=KV_MLP_HIDDEN,
)

if __name__ == "__main__":
    run(model_config_builder=build_model_config)
