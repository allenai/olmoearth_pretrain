"""v1.3 Base seasonal embeddings, run R4 ``compat_prefix`` (card t-t643dy); see ``seasonal_arms.py``.

Trained as ``v1_3_seasonal_compat_prefix``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seasonal_arms import make_arm

MODULE_PATH = "scripts/official/v1_3/ablations/seasonal_compat_prefix.py"

_ARM = make_arm("compat_prefix", MODULE_PATH)
# Looked up by name by the in-loop eval jobs.
build_common_components = _ARM.build_common_components
build_model_config = _ARM.build_model_config
build_train_module_config = _ARM.build_train_module_config
build_dataloader_config = _ARM.build_dataloader_config
build_dataset_config = _ARM.build_dataset_config
build_trainer_config = _ARM.build_trainer_config

if __name__ == "__main__":
    _ARM.run()
