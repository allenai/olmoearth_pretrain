"""Many-dataset wave 1, R8 (wave 2): R6 with masked-view head weight 3.0 (R6: 1.0), no unmasked view.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r8_cont_release_masked_w3.py launch md_r8_cont_release_masked_w3 ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r8")
