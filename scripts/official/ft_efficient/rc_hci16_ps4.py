"""FT-first efficient model, arm HCI16: interleaved blocks A B B B x 4 (16 blocks), fixed ps4.

favyen 2026-12-12 (session PLAN_hci.md). Arm HCI12 (``rc_hci12_ps4.py``) with the schedule
A B B B A B B B A B B B A B B B: 4 per-capture d384 blocks, 12 per-patch d768 blocks.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hci12_ps4 import build_model_config as _hci_build_model_config  # noqa: E402
from rc_hci12_ps4 import run  # noqa: E402

SCHEDULE = "ABBB" * 4
build_model_config = partial(_hci_build_model_config, schedule=SCHEDULE)

if __name__ == "__main__":
    run(build_model_config)
