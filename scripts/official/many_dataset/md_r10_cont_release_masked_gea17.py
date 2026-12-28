"""Many-dataset wave 1, R10 (wave 3): R6 (masked-view head, weight 1.0) + the GEA-17 bank extension.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r10_cont_release_masked_gea17.py launch md_r10_cont_release_masked_gea17 ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r10")
