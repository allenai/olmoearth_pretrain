"""NISAR + NAIP + TESSERA v2 at Large size (1024 wide, 24 encoder layers): a constant quarter learning rate over 1M steps (lr 2.5e-5 after an 8k warmup).

See ``naip_nisar_tessera.py``, which this differs from only in the model size, the
values below, and a permanent checkpoint every 20k steps instead of every 5k.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from naip_nisar_tessera import (  # noqa: E402, F401
    LARGE_SAVE_INTERVAL,
    LARGE_SIZE_NAME,
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config_for,
    build_train_module_config_for,
    build_trainer_config_for,
    run_with,
)
from olmo_core.optim.scheduler import ConstantWithWarmup  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

MODULE_PATH = "scripts/vnext/202612/naip_nisar_tessera_large_const_lr25e6_1m.py"
LR = 2.5e-5
WARMUP_STEPS = 8000
MAX_STEPS = 1_000_000
# Global batch 512 on 8 GPUs = 64 per rank, in microbatches of this size.
RANK_MICROBATCH_SIZE = 16


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The run C model at the Large preset."""
    return build_model_config_for(common, LARGE_SIZE_NAME)


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The shared train module at this run's learning rate and schedule."""
    return build_train_module_config_for(
        common,
        lr=LR,
        scheduler=ConstantWithWarmup(warmup_steps=WARMUP_STEPS),
        rank_microbatch_size=RANK_MICROBATCH_SIZE,
    )


def build_trainer_config(common: CommonComponents):
    """The shared trainer for this run's length, in-loop evals re-importing THIS module."""
    return build_trainer_config_for(
        common, MODULE_PATH, max_steps=MAX_STEPS, save_interval=LARGE_SAVE_INTERVAL
    )


if __name__ == "__main__":
    run_with(build_model_config, build_train_module_config, build_trainer_config)
