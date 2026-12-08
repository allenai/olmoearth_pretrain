"""FT-first efficient model, arm K: arm R4 with temporal cross-attention, min(T, 4) learned queries per cell and modality.

See ``rc_ps4_tokens.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4_tokens import model_config_builder, run_mode  # noqa: E402

build_model_config = model_config_builder("txattn")

if __name__ == "__main__":
    run_mode("txattn")
