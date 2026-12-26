"""Many-dataset wave 1, R9 (wave 2): head on both views, masked 1.0 (R6) + unmasked 1.0 (R1).

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r9_cont_release_both.py launch md_r9_cont_release_both ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r9")
