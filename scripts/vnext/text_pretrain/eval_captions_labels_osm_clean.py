"""captions_labels_osm_clean.py for checkpoint_sweep_evals.py, which reads build_common_components from the module itself.

Same reason as eval_captions_labels_clean.py: without it the sweep uses the default common components (no single-bandset
S2/Landsat tokenization) and the checkpoint fails to load. Also used for the fine-tune arm ft_captions_labels_osm_clean.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import text_mix  # noqa: E402
from captions_labels_osm_clean import *  # noqa: E402,F401,F403
from captions_labels_osm_clean import base  # noqa: E402

build_common_components = text_mix.build_common_components
build_train_module_config = text_mix.build_train_module_config
