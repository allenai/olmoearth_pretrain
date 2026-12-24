"""labels_bank_finetune_osm_qwen8_clean.py for checkpoint_sweep_evals.py (exposes build_common_components; see
eval_captions_labels_clean.py for why)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_finetune as base  # noqa: E402
from labels_bank_finetune_osm_qwen8_clean import *  # noqa: E402,F401,F403

build_common_components = base.build_common_components
build_train_module_config = base.build_train_module_config
