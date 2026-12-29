"""Many-dataset wave 4, R13: R6 + location-token feature distillation to the frozen release encoder.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r13_cont_release_masked_fdistill.py launch md_r13_cont_release_masked_fdistill ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r13")
