"""Highres pretraining hr_c_mix2 (card t-yqqszk, 2026-12-03).

R4: two thirds of the batches come from the highres sets (by set size the share is
~40% with stage A data).

2026-12-06 relaunch (resumes the same run): mix2 was data-loader starved on highres
batches (~75% of wall time waiting), so it reads through the node-local H5 cache and
uses 24 loader workers per rank instead of 16.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claude_findings"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import highres_common as hc  # noqa: E402
from common import build_model_config, build_visualize_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import main  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/highres/hr_c_mix2.py"
HIGHRES, HIGHRES_NIR = hc.HIGHRES, hc.HIGHRES_NIR
build_common_components = hc.build_common_components_fn([HIGHRES, HIGHRES_NIR])


def build_dataset_config(common):
    """Set A + highres sets, read through the node-local H5 cache."""
    return hc.build_dataset_config(common, local_cache=True)


def build_train_module_config(common):
    """Run C's train module."""
    return hc.build_train_module_config(common)


def build_dataloader_config(common):
    """Run C's loader, one sub-dataset per global batch."""
    return hc.build_dataloader_config(
        common, highres_batch_fraction=2 / 3, num_workers=24
    )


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
