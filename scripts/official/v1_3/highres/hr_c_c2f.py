"""Highres pretraining hr_c_c2f (card t-yqqszk, 2026-12-29): coarse-to-fine ViT-B.

hr_c_fine_distill (run C: 8 x 8 px fine highres tokens, m in {1, 2, 3, 4} per base
token, DINOv3 ViT-L SAT distillation) with a coarse-to-fine encoder: the first
``COARSE_BLOCKS`` of the 12 blocks run on a sequence where each base cell's ``m x m``
fine highres / highres_nir tokens are merged into one token (the mean of their
encoded embeddings over the visible ones), and the last ones on the fine sequence,
each fine token starting from its own embedding plus its cell's coarse-stage update
(see ``Encoder`` in ``nn/flexi_vit.py``). Other modalities, the decoder, the MIM loss
and the distillation targets are unchanged. Inference at 8 px tokens drops from
~1.6 to ~0.7 TFLOPs per 512 x 512 image.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claude_findings"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import highres_common as hc  # noqa: E402
import hr_c_fine_distill as base  # noqa: E402
from common import build_visualize_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import main  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_c2f.py"
# Encoder blocks on the merged (base-grid) sequence; the rest run on fine tokens.
COARSE_BLOCKS = 8
build_common_components = base.build_common_components
build_dataset_config = base.build_dataset_config
build_train_module_config = base.build_train_module_config
build_dataloader_config = base.build_dataloader_config


def build_model_config(common):
    """Run C's model with the first COARSE_BLOCKS encoder blocks on merged cells."""
    config = base.build_model_config(common)
    config.encoder_config.coarse_blocks = COARSE_BLOCKS
    return config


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
