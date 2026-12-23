"""Fast recipe v13_base_sup3: v13_base with the supervision heads' base weight 3.0 (v1.3: 1.0)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from recipe_common import V13Recipe  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/v13_base_sup3.py"
R = V13Recipe(MODULE_PATH, supervision_base_weight=3.0)
build_model_config = R.build_model_config

if __name__ == "__main__":
    R.run()
