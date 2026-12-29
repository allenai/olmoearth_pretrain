"""Many-dataset wave 4, R15: R6 with a 2-layer MLP projector before the open-set head.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r15_cont_release_masked_mlpproj.py launch md_r15_cont_release_masked_mlpproj ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r15")
