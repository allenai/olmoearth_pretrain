"""Offline rerun of the released run's in-loop evals on the round-5 BB checkpoint.

Same 32 student kNN / linear-probe tasks as ``e_loopeval.py`` / ``rc_release_loopeval.py``
(the released run's in-loop task set, from ``v1_3/rc_ld1_pixtgt_offset_pix512.py``), with
run BB's own model, train module, dataloader, dataset and common components
(``r5_bb.py``: the round-4 best recipe at patch sizes 1..8, leak-fixed patch embed), so
every tensor in a BB checkpoint loads. The EMA target encoder and aux output head are
training-only and unused by the evals::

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

from r5_bb import (  # noqa: E402, F401
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402, F401
    build_trainer_config,
)
