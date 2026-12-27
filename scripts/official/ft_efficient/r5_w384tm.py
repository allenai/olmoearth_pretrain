"""FT-first efficient model, round 5 run W384TM: W384feat with temporal merging.

``r4_w384_feat.py`` (the best recipe on a d384 x 12 encoder, 6 heads, fixed patch size
4, plus token-feature distillation from the frozen E-final Base, weight 1.0) with
TMplus's trained-in temporal merging (``r4_tmplus.py``: merge after block 0,
f ~ U[0.4, 0.6] per training batch, 0.5 in eval and fine-tuning) and its masking
(``random_time_with_decode_cells``, 2x2 cells).

The EMA target encoder does not merge (``LatentMIM`` drops ``tmerge`` from the EMA
copy), and neither does the distillation teacher (built from E's config). The online
encoder's merged tokens are unmerged after the final norm, so the feature distillation
compares every visible ps4 token with the teacher's, as in W384feat.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r4_w384_feat  # noqa: E402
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


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """W384feat's model with temporal merging after block 0 (as TMplus)."""
    config = r4_w384_feat.build_model_config(common)
    assert config.encoder_config.depth == 12
    assert config.encoder_config.embedding_size == 384
    config.encoder_config.tmerge_config = TmergeConfig(
        merge_after_block=0,
        train_fraction_range=[0.4, 0.6],
        eval_fraction=0.5,
    )
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """W384feat's train module with 2x2-cell masking."""
    config = r4_w384_feat.build_train_module_config(common)
    _cell_masking(config.masking_config)
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """W384feat's dataloader with 2x2-cell masking."""
    config = r4_w384_feat.build_dataloader_config(common)
    _cell_masking(config.masking_config)
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
