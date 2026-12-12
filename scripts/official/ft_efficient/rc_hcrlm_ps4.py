"""FT-first efficient model, arm HCRLM4: arm HCRLM at a fixed patch size 4, per-modality recon decoder.

Arm HCRL4 (``rc_hcrl_ps4.py``) with HCRLM's per-type stage-A weights (``rc_hcrlm.py``:
S2 L2A / S1 / Landsat / CLS, MMDiT-style joint attention, per-modality ``hc_in_proj``) and,
favyen 2026-12-12, a recon decoder with per-modality weights too: every decoder block
parameter (both LayerNorms, q / k / v, out-projection, MLP) exists once per modality
(S2 L2A, S1, Landsat); each capture query is normed and projected with its modality's
weights, the attention runs jointly over the patch's queries (same within-patch attention
as HCR's decoder), then per-modality out-projection and MLP (``nn/hc_typed.py``'s
``TypedBlock``, as stage A). Query embeddings and pixel heads were per modality already.
Decoder 8 x d512 (75.7M block params vs 25.2M shared).
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcr_ps4 import build_model_config, run  # noqa: E402

if __name__ == "__main__":
    run(
        model_config_builder=partial(
            build_model_config,
            stage_a_local=True,
            stage_a_per_modality=True,
            recon_per_modality=True,
        )
    )
