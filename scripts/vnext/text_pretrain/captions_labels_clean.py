r"""labels_bank_nobench.py plus the GPT-6.1 cell captions: captions + labels, clean split.

text_mix.py's model and schedule (667,200 steps) with the benchmark-free open-set bank of
labels_bank_nobench.py and the captions of captions_clean.py. Differs from
labels_bank_nobench only by caption_cell and its embeddings, and from captions_clean only
by the label term and the bank. Text near benchmark val/test footprints is withheld as in
captions_clean.py (labels_bank_nobench does not do this).

python scripts/vnext/text_pretrain/captions_labels_clean.py launch captions_labels_v1_3_gemma_clean_nobench ai2/jupiter \
        --launch.num_gpus=8 --launch.priority=urgent
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import text_mix as base  # noqa: E402
from captions_clean import (  # noqa: E402
    BENCH_HOLDOUT_SPEC,
    CAPTION_EMBEDDINGS_DIR,
    CLEAN_CAPTION_DIR,
    bench_holdout,
)
from clean import clean_dataset, clean_model  # noqa: E402
from labels_bank_nobench import NOBENCH_H5PY_DIR  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """text_mix.py's model on the new caption embeddings."""
    config = clean_model(base.build_model_config(common))
    assert config.text_head_config is not None
    config.text_head_config.embeddings_dir = CAPTION_EMBEDDINGS_DIR
    config.text_head_config.text_holdout_spec = BENCH_HOLDOUT_SPEC
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """text_mix.py's datasets: new clean captions, benchmark-free bank, held-out targets masked."""
    config = bench_holdout(clean_dataset(base.build_dataset_config(common)))
    (open_set,) = [
        d for d in config.dataset_configs if d.h5py_dir == base.OPEN_SET_H5PY_DIR
    ]
    open_set.h5py_dir = NOBENCH_H5PY_DIR
    for dataset in config.dataset_configs:
        if dataset.caption_dir is not None:
            dataset.caption_dir = CLEAN_CAPTION_DIR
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
