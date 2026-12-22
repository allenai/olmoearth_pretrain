"""v1.3 Base (ctrl_s1 recipe) on the Tessera + OlmoEarth selections at 2x the release steps.

1,334,400 steps, as the duration sweep's 2x arm; see ``geoselect_select_arms.py``.

Trained as ``v1_3_s2_global_tes_oe_2x`` with ``--init_seed=1``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from geoselect_select_arms import make_select_arm  # noqa: E402

MODULE_PATH = (
    "scripts/official/v1_3/ablations/rc_ld1_pixtgt_pix512_s2_global_tes_oe_2x.py"
)

_ARM = make_select_arm("tes_oe", MODULE_PATH, scale=2.0)
# Looked up by name by the in-loop eval jobs.
build_common_components = _ARM.build_common_components
build_model_config = _ARM.build_model_config
build_train_module_config = _ARM.build_train_module_config
build_dataloader_config = _ARM.build_dataloader_config
build_dataset_config = _ARM.build_dataset_config
build_trainer_config = _ARM.build_trainer_config

if __name__ == "__main__":
    _ARM.run()
