"""FT-first efficient model, arm HC12-D2T: arm HC12 + fine-patch and TESSERA v2 distillation.

favyen 2026-12-15 (session PLAN_hc_distill.md). Arm HC12 (``rc_hc12.py``: HC with a
12-block stage B, no capture reconstructor) with the two training-only distill heads
and losses of ``rc_hcd2t.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hc12 import build_model_config as _hc12_build_model_config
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

from olmoearth_pretrain.internal.experiment import CommonComponents
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """HC12's model config plus the fine-patch and TESSERA distill heads."""
    return add_distill_heads(_hc12_build_model_config(common), tessera=True)


if __name__ == "__main__":
    run(build_model_config, build_train_module_config)
