"""FT-first efficient model, arm J: arm R4 with temporal stacking, 4 consecutive timesteps per token.

See ``rc_ps4_tokens.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4_tokens import model_config_builder, run_mode  # noqa: E402

build_model_config = model_config_builder("tstack")

if __name__ == "__main__":
    run_mode("tstack")
