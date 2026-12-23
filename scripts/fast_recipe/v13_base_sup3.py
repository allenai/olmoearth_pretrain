"""Fast recipe v13_base_sup3: v13_base with the supervision heads' base weight 3.0 (v1.3: 1.0)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from recipe_common import V13Recipe, v13  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/v13_base_sup3.py"
R = V13Recipe(MODULE_PATH, supervision_base_weight=3.0)
# Module-level builders: final-eval jobs (checkpoint_sweep_evals) rebuild the model and
# read the eval tasks from these, and fall back to default components without them.
build_common_components = v13.build_common_components
build_model_config = R.build_model_config
build_train_module_config = R.build_train_module_config
build_dataset_config = R.build_dataset_config
build_dataloader_config = R.build_dataloader_config
build_trainer_config = R.build_trainer_config

if __name__ == "__main__":
    R.run()
