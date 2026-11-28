"""v1.3 Base + Strata arm ``multi_distill`` (card t-fb89zv); see ``strata2_arms.py``.

Trained as ``v1_3_s2_multi_distill``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from strata2_arms import make_arm

MODULE_PATH = "scripts/official/v1_3/ablations/rc_ld1_pixtgt_pix512_s2_multi_distill.py"

_ARM = make_arm("multi_distill", MODULE_PATH)
# Looked up by name by the in-loop eval jobs.
build_common_components = _ARM.build_common_components
build_model_config = _ARM.build_model_config
build_train_module_config = _ARM.build_train_module_config
build_dataloader_config = _ARM.build_dataloader_config
build_dataset_config = _ARM.build_dataset_config
build_trainer_config = _ARM.build_trainer_config

if __name__ == "__main__":
    _ARM.run()
