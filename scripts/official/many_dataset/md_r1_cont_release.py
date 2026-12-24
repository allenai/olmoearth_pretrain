"""Many-dataset wave 1, R1: continue the released v1.3 Base for 150k steps; unmasked-view head (1.0), masked-view head off, detached 128-d student head, K50.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r1_cont_release.py launch md_r1_cont_release ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r1")
