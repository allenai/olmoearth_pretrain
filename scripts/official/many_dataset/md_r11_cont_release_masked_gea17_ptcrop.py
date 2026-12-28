"""Many-dataset wave 1, R11 (wave 3): R10 (R6 + GEA-17) + point-label crops (labelled pixel of point samples always in the crop).

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r11_cont_release_masked_gea17_ptcrop.py launch md_r11_cont_release_masked_gea17_ptcrop ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r11")
