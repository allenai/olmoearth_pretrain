r"""lora_captions_labels_osm_gea_clean_heldx.py with the cumulative final-set exclusion (heldout_exclusion final=True).

Same LoRA recipe, data, head and vocabulary; every dataset is also filtered clean of the frozen final test set
(heldout_datasets/final in the session folder), so this model can be scored there. Control for the E6 new-labels arm
(lora_captions_labels_osm_gea_newlabels_clean_heldx.py, same filters).

python scripts/vnext/text_pretrain/lora_captions_labels_osm_gea_clean_heldxf.py launch \
        captions_labels_osm_gea_lora_v1_3pub_gemma_clean_heldxf ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import heldbench_finetune  # noqa: E402
from ft_captions_labels_osm_gea_clean_heldx import (  # noqa: E402
    build_dataset_config,
    build_model_config,
)

if __name__ == "__main__":
    heldbench_finetune.run(
        build_model_config,
        lambda common: build_dataset_config(common, final=True),
        use_lora=True,
    )
