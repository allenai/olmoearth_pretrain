"""Offline rerun of the released run's in-loop evals on a released-recipe checkpoint.

The released run ``gabrielt/v1_3_rc_ld1_pixtgt_pix512`` scored itself every 80,000 steps
with the student kNN / linear-probe tasks that ``v1_3/rc_ld1_pixtgt_offset_pix512.py``
builds (32 tasks). The ft_efficient arms train with arm A's trainer, which has no
in-loop evals. This module pairs the released-recipe model (``rc_ps8.py``'s builders
without the fixed patch size, i.e. arm RLF's config) with that task set, so
``checkpoint_sweep_evals.py`` can run the same evals on any released-recipe checkpoint::

    OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1 TRAIN_SCRIPT_PATH=<this file> CHECKPOINT_DIR=... \
        CHECKPOINT_STEPS=667200 python olmoearth_pretrain/internal/checkpoint_sweep_evals.py \
        launch_evaluate <run> ai2/jupiter

Not a training recipe: it has no ``run``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402, F401
    build_trainer_config,
)
from rc_ps8 import (  # noqa: E402, F401
    _rc_build_dataloader_config as build_dataloader_config,
)
from rc_ps8 import (  # noqa: E402, F401
    _rc_build_model_config as build_model_config,
)
from rc_ps8 import (  # noqa: E402, F401
    build_common_components,
    build_dataset_config,
    build_train_module_config,
    build_visualize_config,
)
