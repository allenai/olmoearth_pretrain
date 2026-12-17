r"""text_modality.py on the benchmark-free bank, with the benchmark val/test holdout.

Labels only, as before (text_emb from text_label); the bank and holdout of labels_heldbench_clean.py.

TEXT_MODALITY_ARM=decode python scripts/vnext/text_pretrain/text_modality_heldbench.py launch text_modality_decode_lora_heldbench ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_heldbench_clean as data  # noqa: E402
import text_modality as tm  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """labels_heldbench_clean.py's datasets, each deriving text_emb from text_label."""
    config = data.build_dataset_config(common)
    for dataset in config.dataset_configs:
        dataset.training_modalities = [*dataset.training_modalities, tm.TEXT_EMB]
        dataset.text_emb_dir = tm.TEXT_EMB_DIR
    return config


if __name__ == "__main__":
    main(
        common_components_builder=tm.build_common_components,
        model_config_builder=tm.build_model_config,
        train_module_config_builder=tm.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=tm.build_dataloader_config,
        trainer_config_builder=tm.base.build_trainer_config,
        visualize_config_builder=tm.base.build_visualize_config,
    )
