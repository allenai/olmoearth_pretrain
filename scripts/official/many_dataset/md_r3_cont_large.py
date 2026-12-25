"""Many-dataset wave 1, R3: R1 on the Large (1024 x 24) v1.3 checkpoint, with a new [768, 128] student; rank microbatch 32.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r3_cont_large.py launch md_r3_cont_large ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r3")
