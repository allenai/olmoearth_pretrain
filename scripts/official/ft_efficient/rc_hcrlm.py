"""FT-first efficient model, arm HCRLM: arm HCRL with separate stage-A weights per modality.

favyen 2026-12-11: "another variant that uses different weights for each modality for the 4
layers at the beginning, based on HCRL". Interpreted (session PLAN_hcr.md, 'Arm HCRLM') as:
every stage-A block parameter (both LayerNorms, q / k / v, attention out-projection, MLP) has
one copy per token type, where the types are Sentinel-2 L2A, Sentinel-1, Landsat and the
per-patch CLS tokens; each token is normed and projected with its own type's weights and the
attention runs jointly over HCRL's per-patch packed sequence with HCRL's mask (MMDiT-style).
RoPE-Mixed frequencies are shared within a block. The 768 -> 384 ``hc_in_proj`` is per modality
too. Stage B, the mean pooler, the MIM decoder, the capture reconstructor (weight 25) and all
losses are HCRL's. Runs on ai2/titan.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcr import build_model_config, run  # noqa: E402

if __name__ == "__main__":
    run(
        model_config_builder=partial(
            build_model_config, stage_a_local=True, stage_a_per_modality=True
        )
    )
