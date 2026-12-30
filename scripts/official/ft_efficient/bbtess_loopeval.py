"""Offline rerun of the released run's in-loop evals on the round-5 BBtess checkpoint.

As ``bb_loopeval.py``, with run BBtess's model / train module / dataloader (``r5_bbtess.py``:
BB plus the TESSERA ``1 - cos`` supervision head), so every tensor in a BBtess checkpoint
loads. The dataset config is BB's (the evals do not read the TESSERA store).

Not a training recipe: it has no ``run``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from r5_bb import (  # noqa: E402, F401
    build_common_components,
    build_dataset_config,
    build_visualize_config,
)
from r5_bbtess import (  # noqa: E402, F401
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402, F401
    build_trainer_config,
)
