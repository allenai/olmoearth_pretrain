"""Many-dataset wave 1, R5: R1 on the KALL keep-list (all slugs minus tier D and MapBiomas).

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r5_cont_release_kall.py launch md_r5_cont_release_kall ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r5")
