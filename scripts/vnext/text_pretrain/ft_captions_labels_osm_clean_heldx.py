r"""ft_captions_labels_osm_clean.py without the held-out-datasets eval's data (and with the bank month-shift fix).

captions_labels_osm_clean.py's data and head (OSM label store + OSM names), fine-tuned from the published v1.3, with
every dataset filtered by heldout_exclusion.py. Control: captions_labels_osm_finetune_v1_3pub_gemma_clean_heldbench
(ft_captions_labels_osm_clean.py on favyen/20261223-osm-tag-labels-ft, no exclusion, no month fix).

python scripts/vnext/text_pretrain/ft_captions_labels_osm_clean_heldx.py launch \
        captions_labels_osm_finetune_v1_3pub_gemma_clean_heldx ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import captions_labels_osm_clean as arm  # noqa: E402
import heldbench_finetune  # noqa: E402
from heldout_exclusion import with_heldout_exclusion  # noqa: E402

if __name__ == "__main__":
    heldbench_finetune.run(
        arm.build_model_config,
        lambda common: with_heldout_exclusion(arm.build_dataset_config(common)),
    )
