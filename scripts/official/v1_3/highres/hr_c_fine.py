"""Highres pretraining hr_c_fine (card t-yqqszk, 2026-12-23).

hr_c with fine highres tokens: ``highres`` / ``highres_nir`` tokens are embedded from
8 x 8 pixels (was 32 x 32) and sit on their own grid nested in the base grid: every
rank batch of the highres sets draws ``m`` from {1, 2, 3, 4} (p = .2, .4, .2, .2) and
each base token then holds ``m x m`` highres tokens (a highres token covers
``10 * patch_size / m`` metres; grid at most 40 x 40). The masking decides per base
cell and timestep, keeps at most 512 / (visible band sets) highres tokens per band set
visible and predicts at most 512 highres tokens per sample; positions come from the
token centres and a token-size encoding is added (``highres_common.FINE_*``,
``RandomTimeWithDecodeMaskingStrategy``, ``CompositeEncodings``). Everything else is
hr_c's.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claude_findings"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import highres_common as hc  # noqa: E402
from common import build_model_config, build_visualize_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import main  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_fine.py"
HIGHRES, HIGHRES_NIR = hc.HIGHRES, hc.HIGHRES_NIR
build_common_components = hc.build_common_components_fn([HIGHRES, HIGHRES_NIR])


def build_dataset_config(common):
    """Set A + highres sets."""
    return hc.build_dataset_config(common)


def build_train_module_config(common):
    """Run C's train module with the fine-token masking caps."""
    return hc.build_train_module_config(common, fine_tokens=True)


def build_dataloader_config(common):
    """Run C's loader, one sub-dataset per global batch, fine highres grids."""
    return hc.build_dataloader_config(common, fine_tokens=True)


def build_trainer_config(common):
    """Run C's trainer re-importing this module."""
    return hc.build_trainer_config(common, MODULE_PATH)


def run() -> None:
    """Run the experiment."""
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
