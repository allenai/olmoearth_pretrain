"""FT-first efficient model, arm L: arm R4 with early modality fusion, one token per (cell, timestep) for S2 + S1 + Landsat.

See ``rc_ps4_tokens.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4_tokens import model_config_builder, run_mode  # noqa: E402

build_model_config = model_config_builder("modfuse")

if __name__ == "__main__":
    run_mode("modfuse")
