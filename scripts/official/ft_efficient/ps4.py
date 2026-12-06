"""FT-first efficient model, arm D: the OlmoEarth v1.3 recipe at a fixed patch size 4.

We usually fine-tune v1.3 at patch size 4, while v1.3 pretrains on patch sizes drawn
uniformly from 1..8. This arm puts all pretraining at the patch size we fine-tune at
(40 m tokens), to test whether specializing pretraining to it beats the mixed range.
Fine-tuning and inference cost is that of v1.3 at patch size 4.

Everything is arm A (``ps8.py``: the v1.3 recipe with the shipped RoPE-mixed base,
josiah's speed settings, no in-loop evals, 20k permanent checkpoints) except the
patch size: the patch embedding is native at 4 (``max_patch_size`` 4), so the
encoder never resizes its patch kernels. Same token budget (3072), so each instance
covers a smaller area than at patch size 8.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ps8 import _v1_3_build_dataloader_config, run  # noqa: E402
from ps8 import build_model_config as _ps8_build_model_config  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

PATCH_SIZE = 4


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Arm A's model with a native, fixed patch size 4."""
    config = _ps8_build_model_config(common)
    config.encoder_config.min_patch_size = PATCH_SIZE
    config.encoder_config.max_patch_size = PATCH_SIZE
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """v1.3 dataloader at a fixed patch size 4 (arm A's speed settings)."""
    config = _v1_3_build_dataloader_config(common)
    config.min_patch_size = PATCH_SIZE
    config.max_patch_size = PATCH_SIZE
    config.reserved_cores_per_rank = 3
    config.pin_main_thread = True
    return config


if __name__ == "__main__":
    run(
        model_config_builder=build_model_config,
        dataloader_config_builder=build_dataloader_config,
    )
