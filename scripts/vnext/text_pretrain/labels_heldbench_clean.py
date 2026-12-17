r"""labels_bank_nobench.py with text also withheld near downstream benchmark val/test footprints.

The labels-only arm of captions_clean.py / captions_labels_clean.py: same held-out classes,
held-out locations and benchmark holdout (captions_clean.BENCH_HOLDOUT_SPEC), no captions.

python scripts/vnext/text_pretrain/labels_heldbench_clean.py launch labels_bank_v1_3_gemma_clean_heldbench ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import labels_bank_nobench as labels  # noqa: E402
import text_mix as base  # noqa: E402
from captions_clean import BENCH_HOLDOUT_SPEC, bench_holdout  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """labels_bank_nobench.py's model with the benchmark holdout spec."""
    config = labels.build_model_config(common)
    assert config.text_head_config is not None
    config.text_head_config.text_holdout_spec = BENCH_HOLDOUT_SPEC
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """labels_bank_nobench.py's datasets with the benchmark holdout spec."""
    config = bench_holdout(labels.build_dataset_config(common))
    assert isinstance(config, OlmoEarthConcatDatasetConfig)
    return config


if __name__ == "__main__":
    main(
        common_components_builder=base.build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=base.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=base.build_dataloader_config,
        trainer_config_builder=base.build_trainer_config,
        visualize_config_builder=base.build_visualize_config,
    )
