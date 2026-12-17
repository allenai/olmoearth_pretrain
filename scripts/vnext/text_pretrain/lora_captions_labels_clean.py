r"""captions_labels_clean.py's data and head on the published v1.3 with LoRA on the encoder.

See heldbench_finetune.py.

python scripts/vnext/text_pretrain/lora_captions_labels_clean.py launch captions_labels_lora_v1_3pub_gemma_clean_heldbench ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import captions_labels_clean as arm  # noqa: E402
import heldbench_finetune  # noqa: E402

if __name__ == "__main__":
    heldbench_finetune.run(
        arm.build_model_config, arm.build_dataset_config, use_lora=True
    )
