"""FT-first efficient model, arm HC12: arm HCR without the capture reconstructor.

favyen 2026-12-12 (option c after the HC / HCR 240k rows). ``rc_hcr.py`` with
``hc_recon_config = None`` (no reconstructor built, no recon loss): HC with a 12-block
stage B. Paired with HC (8 blocks), it isolates the stage-B depth change in HCR vs HC.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_hcr import build_model_config as _hcr_build_model_config  # noqa: E402
from rc_mp8 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """HCR's model config with the reconstructor dropped."""
    config = _hcr_build_model_config(common)
    config.hc_recon_config = None
    return config


def run() -> None:
    """Run the experiment (MP train module: no recon loss weight)."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run()
