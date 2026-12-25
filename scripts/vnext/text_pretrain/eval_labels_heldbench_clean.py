"""labels_heldbench_clean.py for checkpoint_sweep_evals.py, which reads build_common_components from the module itself.

labels_heldbench_clean.py only reaches it as base.build_common_components, so without this wrapper the sweep falls back
to the default common components (no single-bandset S2/Landsat tokenization) and the checkpoint fails to load.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from labels_heldbench_clean import *  # noqa: E402,F401,F403
from labels_heldbench_clean import base  # noqa: E402

build_common_components = base.build_common_components
build_train_module_config = base.build_train_module_config
