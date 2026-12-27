"""Offline rerun of the released run's in-loop evals on the arm-E (mixed target) checkpoint.

Same 32 student kNN / linear-probe tasks as ``rc_release_loopeval.py`` (the released
run's in-loop task set, from ``v1_3/rc_ld1_pixtgt_offset_pix512.py``), but with arm E's
own model, train module and dataloader (``mixed_target.py``: the ``v1_3/base.py``
recipe at patch sizes 1..8 with the EMA target encoder and aux output head), so every
tensor in an arm-E checkpoint loads. The EMA encoder and aux head are training-only and
unused by the evals::

    OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1 TRAIN_SCRIPT_PATH=<this file> CHECKPOINT_DIR=... \
        CHECKPOINT_STEPS=667200 python olmoearth_pretrain/internal/checkpoint_sweep_evals.py \
        launch_evaluate <run> ai2/jupiter

Not a training recipe: it has no ``run``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from mixed_target import (  # noqa: E402, F401
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
)
from ps8 import (  # noqa: E402, F401
    build_common_components,
    build_dataset_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402, F401
    build_trainer_config,
)
