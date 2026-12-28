"""Many-dataset wave 1, R12 (wave 3): R6 + point-label crops (bank only, no GEA-17).

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r12_cont_release_masked_ptcrop.py launch md_r12_cont_release_masked_ptcrop ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r12")
