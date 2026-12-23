"""Fast recipe v13_base: v1.3 (ViT-B) on 1 GPU, 4 h wall-clock budget, LR cosine to 0 over the budget."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from recipe_common import V13Recipe  # noqa: E402

MODULE_PATH = "scripts/fast_recipe/v13_base.py"
R = V13Recipe(MODULE_PATH)
build_model_config = R.build_model_config

if __name__ == "__main__":
    R.run()
