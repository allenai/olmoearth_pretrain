"""FT-first efficient model, arm HCRL: arm HCR with stage-A attention restricted to each patch.

favyen 2026-12-11: "the attention for the initial 4 x 384-dim blocks is only within the
modality / spatial patch". Interpreted (session PLAN_hcr.md) as: a stage-A patch token
attends only to the tokens of its own (spatial patch, modality), i.e. all their timesteps
and band sets, plus its patch's 2 CLS tokens; each CLS token attends to every visible
token of its patch (all modalities) plus the patch's other CLS token. No cross-patch
attention in stage A; stage B (global over the patch grid) and everything else as HCR.
Stage A runs packed (one short sequence per patch), in training and at inference.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcr import build_model_config, run  # noqa: E402

if __name__ == "__main__":
    run(model_config_builder=partial(build_model_config, stage_a_local=True))
