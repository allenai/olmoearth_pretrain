"""Many-dataset wave 1, R6: R1 with the head on the masked view only (weight 1.0), no unmasked view.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r6_cont_release_masked.py launch md_r6_cont_release_masked ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r6")
