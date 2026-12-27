r"""ft_captions_labels_osm_gea_clean_heldx.py with LoRA on the encoder instead of a full fine-tune.

Same data, head, vocabulary and held-out-dataset exclusion; the published v1.3 stays frozen but for LoRA on the
encoder blocks, the decoder and the text head (heldbench_finetune.lora). Control:
captions_labels_osm_gea_finetune_v1_3pub_gemma_clean_heldx (full fine-tune).

python scripts/vnext/text_pretrain/lora_captions_labels_osm_gea_clean_heldx.py launch \
        captions_labels_osm_gea_lora_v1_3pub_gemma_clean_heldx ai2/jupiter --launch.num_gpus=8 --launch.priority=urgent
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
    heldbench_finetune.run(build_model_config, build_dataset_config, use_lora=True)
