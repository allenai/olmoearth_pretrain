"""Many-dataset wave 4, R16: the R6 recipe continued from E (ft_eff_E_mixtgt, mixed target).

Shared recipe and arm table: ``md_common.py``. Launch::

    python scripts/official/many_dataset/md_r16_cont_e_masked.py launch md_r16_cont_e_masked ai2/jupiter ...
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md_common import run  # noqa: E402

if __name__ == "__main__":
    run("r16")
