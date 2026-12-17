r"""Pair-scorer head on the frozen published v1.3, captions+labels arm: captions_labels_clean.py's data and holdout.

See pair_frozen.py.

python scripts/vnext/text_pretrain/pair_captions_labels_frozen_clean.py launch pair_captions_labels_frozen_v1_3pub_gemma_clean_heldbench ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import captions_labels_clean as arm  # noqa: E402
import pair_frozen  # noqa: E402

if __name__ == "__main__":
    pair_frozen.run(arm.build_model_config, arm.build_dataset_config)
