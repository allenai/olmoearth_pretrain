"""FT-first efficient model, arm HCI12: interleaved per-capture / per-patch blocks, A B A B A B A B A B A B, fixed ps4.

favyen 2026-12-12 (session PLAN_hci.md). Arm HC's two block kinds, interleaved
(``HierarchicalClsConfig.schedule``) instead of run as two stages:

* A = a d384 / 6-head block over the visible capture tokens (one per spatial patch x
  timestep x modality) plus 2 CLS tokens per spatial patch, global attention, 3D RoPE;
* B = a d768 / 12-head block over one token per spatial patch, the reshape of the patch's
  (CLS1, CLS2) residuals to 768 (no projection or norm); after B the token is split back
  into the two CLS slots, and the capture tokens, untouched by B, resume at the next A
  block, now reading CLS tokens that carry spatial context.

Fixed patch size 4 as arm HCR4 (``rc_hcr_ps4.py``: native 4 x 4 patch embedding at d768,
then Linear(768 -> 384)), final norm at d768, mean pooler, released v1.3 losses, no capture
reconstructor. ``rc_hci16_ps4.py`` is the A B B B x 4 schedule.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcr_ps4 import build_dataloader_config  # noqa: E402
from rc_hcr_ps4 import build_model_config as _hcr4_build_model_config  # noqa: E402
from rc_mp8 import (  # noqa: E402
    build_common_components,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402

SCHEDULE = "AB" * 6


def build_model_config(
    common: CommonComponents, schedule: str = SCHEDULE
) -> LatentMIMConfig:
    """HCR4's model without the reconstructor, with an interleaved A / B block schedule."""
    config = _hcr4_build_model_config(common)
    config.hc_recon_config = None
    enc = config.encoder_config
    enc.depth = schedule.count("B")
    hcls = enc.hcls_config
    assert hcls is not None
    hcls.stage_a_depth = schedule.count("A")
    hcls.schedule = schedule
    return config


def run(model_config_builder=build_model_config) -> None:
    """Run the experiment (MP train module: no recon loss weight)."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=model_config_builder,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
