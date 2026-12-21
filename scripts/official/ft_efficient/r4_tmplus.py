"""FT-first efficient model, round 4 run TMplus: the best recipe with temporal merging.

``r4_best.py`` (released recipe + leak fix + mixed EMA target + pixel supervision at a
fixed patch size 4) with arm TM's trained-in temporal merging (``rc_ps4_tmerge.py``:
merge after block 0, f ~ U[0.4, 0.6] per training batch, 0.5 in eval and fine-tuning)
and TM's masking (``random_time_with_decode_cells``, 2x2 cells, as arms S / P2 / TM).

The EMA target encoder does not merge (``LatentMIM`` drops ``tmerge`` from the EMA
copy): the mixed target is the full, unmerged ps4 token set at full depth, and the
online encoder's merged tokens are unmerged before the pooler and decoder as in arm TM.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r4_best  # noqa: E402
from r4_best import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4_sandwich import _cell_masking  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.tmerge import TmergeConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

_build_model_config, _build_train_module_config, _build_dataloader_config = (
    r4_best.make_builders()
)


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The best recipe's model with temporal merging after block 0."""
    config = _build_model_config(common)
    assert config.encoder_config.depth == 12
    config.encoder_config.tmerge_config = TmergeConfig(
        merge_after_block=0,
        train_fraction_range=[0.4, 0.6],
        eval_fraction=0.5,
    )
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The best recipe's train module with 2x2-cell masking."""
    config = _build_train_module_config(common)
    _cell_masking(config.masking_config)
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """The best recipe's dataloader with 2x2-cell masking."""
    config = _build_dataloader_config(common)
    _cell_masking(config.masking_config)
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
