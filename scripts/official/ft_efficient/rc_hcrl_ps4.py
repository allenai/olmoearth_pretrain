"""FT-first efficient model, arm HCRL4: arm HCRL (local stage A) at a fixed patch size 4.

Arm HCR4 (``rc_hcr_ps4.py``) with HCRL's stage A (``rc_hcrl.py``): a stage-A token attends
only to its own (patch, modality) tokens plus the patch's 2 CLS; a CLS attends to every
visible token of its patch plus the other CLS. With ps4 each CLS pair is a per-4x4-patch
compression of the patch's captures, as in the compression encoder. Shared-weight recon
decoder (8 x d512), as HCR4.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcr_ps4 import build_model_config, run  # noqa: E402

if __name__ == "__main__":
    run(model_config_builder=partial(build_model_config, stage_a_local=True))
