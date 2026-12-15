"""FT-first efficient model, arm HC-D2T: arm HC-D2 + TESSERA v2 distillation.

favyen 2026-12-15 (session PLAN_hc_distill.md). ``rc_hcd2.py`` plus a second
training-only head of the same form regressing the frozen TESSERA v2 student_large
per-pixel embeddings (128-d), computed online on the same unmasked window from the
sample's Sentinel-2 / Sentinel-1 captures (``olmoearth_pretrain.train.tessera_distill``);
smooth-L1 on LayerNorm'd targets, weight ``rc_hcd2.TESSERA_LOSS_WEIGHT``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcd2 import (  # noqa: F401
    add_distill_heads,
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_trainer_config,
    build_visualize_config,
    run,
)
from rc_hcd2 import (
    build_tessera_train_module_config as build_train_module_config,
)
from rc_hcls import build_model_config as _hc_build_model_config

from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """HC's model config plus the fine-patch and TESSERA distill heads."""
    return add_distill_heads(_hc_build_model_config(common), tessera=True)


if __name__ == "__main__":
    run(build_model_config, build_train_module_config)
