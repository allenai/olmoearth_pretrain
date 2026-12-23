"""captions_labels_clean.py for checkpoint_sweep_evals.py, which reads build_common_components from the module itself.

captions_labels_clean.py only reaches it as base.build_common_components, so the sweep fell back to the default common
components (no single-bandset S2/Landsat tokenization) and the checkpoint failed to load (2026-12-23).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from captions_labels_clean import *  # noqa: E402,F401,F403
from captions_labels_clean import base  # noqa: E402

build_common_components = base.build_common_components
build_train_module_config = base.build_train_module_config
