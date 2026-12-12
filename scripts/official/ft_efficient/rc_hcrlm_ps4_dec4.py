"""FT-first efficient model, arm HCRLM4d: arm HCRLM4 with a 4 x d384 per-modality recon decoder.

favyen 2026-12-12: HCRLM4 (``rc_hcrlm_ps4.py``) with the recon decoder at 4 blocks x d384
(6 heads, MLP 4x) instead of 8 x d512, still with per-modality block weights. z keeps HCR's
own ``LN(Linear(768 -> 768))``; the existing query projection ``Linear(z)`` maps it to 384
(the simplest change: no new layer, and z is the same 768-d code as in the other arms).
Recon L1 weight 25 unless the smoke's raw recon / latent ratio says otherwise.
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
            recon_dim=384,
            recon_depth=4,
            recon_num_heads=6,
        )
    )
