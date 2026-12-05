"""v1.3 recipe with S2 through the R1 front-end, ``decode`` mode (see r1_front_common.py); run v1_3_r1front_decode."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from r1_front_common import run  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/r1_front/r1_decode.py"

if __name__ == "__main__":
    run("decode", MODULE_PATH)
