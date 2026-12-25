"""Many-dataset wave 1, R2: from scratch, M/O lineage (4096 location queries), 667,200 steps; masked-view head 0.5 throughout, unmasked-view head 1.0 from step 567,000, K50.

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r2_scratch.py launch md_r2_scratch ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r2")
