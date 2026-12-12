"""FT-first efficient model, arm HCRw: arm HCR with the recon L1 weight 2.5 (HCR: 25).

favyen 2026-12-12 (option c after the HC / HCR 240k rows). At the weight-1 smokes' ratio
(raw L1 0.194 vs latent loss 4.95 at ~300 steps) 2.5 puts the weighted recon loss at ~0.1x
the latent loss, the level of arm H (MAE pixel recon, neutral). Paired with HCR, it
isolates the recon weight.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rc_hcr  # noqa: E402

rc_hcr.HC_RECON_LOSS_WEIGHT = 2.5
build_model_config = rc_hcr.build_model_config
build_train_module_config = rc_hcr.build_train_module_config

if __name__ == "__main__":
    rc_hcr.run()
