"""Many-dataset wave 4, R14: R6 with run O's head (weight 0.1, one canonical softmax, sample balancing).

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r14_cont_release_masked_ohead.py launch md_r14_cont_release_masked_ohead ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r14")
