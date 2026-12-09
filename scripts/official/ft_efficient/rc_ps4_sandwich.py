"""FT-first efficient model, arm S: the released v1.3 recipe with a sandwich (ps4/ps8) encoder.

Arm R4 (``rc_ps4.py``: the released recipe at a native, fixed patch size 4) with the
12 encoder blocks in three sections of [1 block at patch size 4, 3 blocks on the
2x2-merged patch size 8 grid] (``nn/sandwich.py``). Before each run of ps8 blocks a
Swin-style patch merge (LayerNorm + Linear over the 4 concatenated children) builds the
ps8 tokens; after it, a Linear of the run's update is split into one vector per child
and added to the ps4 tokens, whose residual stream is the skip path. The final ps4
tokens feed the norm and the depth-1 AttentionPooler, so fine-tuning reads ps4 features
at well under half the encoder cost. ps8 RoPE positions are the cell centres (the mean
of the 4 children's positions).

Masking is ``random_time_with_decode`` made constant over 2x2 token cells
(``random_time_with_decode_cells``), so pretraining sees whole cells as fine-tuning
does. Decoder, targets (pixel targets), location queries, data and trainer are R4's.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4 import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_ps4 import build_dataloader_config as _r4_build_dataloader_config  # noqa: E402
from rc_ps4 import build_model_config as _r4_build_model_config  # noqa: E402
from rc_ps4 import (  # noqa: E402
    build_train_module_config as _r4_build_train_module_config,
)

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.sandwich import SandwichConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

# blocks 1-3, 5-7 and 9-11 run on the 2x2-merged grid; 0, 4 and 8 at patch size 4
COARSE_BLOCK_IDS = [1, 2, 3, 5, 6, 7, 9, 10, 11]
CELL_MASKING = "random_time_with_decode_cells"


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm R4's model with the sandwich block schedule."""
    config = _r4_build_model_config(common)
    assert config.encoder_config.depth == 12
    config.encoder_config.sandwich_config = SandwichConfig(
        coarse_block_ids=list(COARSE_BLOCK_IDS), factor=2
    )
    return config


def _cell_masking(masking_config) -> None:
    sc = masking_config.strategy_config
    assert sc["type"] in ("random_time_with_decode", CELL_MASKING), sc
    sc["type"] = CELL_MASKING
    sc["cell_factor"] = 2


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Arm R4's dataloader with 2x2-cell masking."""
    config = _r4_build_dataloader_config(common)
    _cell_masking(config.masking_config)
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Arm R4's train module with 2x2-cell masking."""
    config = _r4_build_train_module_config(common)
    _cell_masking(config.masking_config)
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataloader_config_builder=build_dataloader_config,
    )
