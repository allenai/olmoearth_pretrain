"""L1-only control for ``gan_maps``: ``gan_l1`` + supervision heads on the maps.

Separates the adversarial term from the map supervision (``gan_maps`` vs this arm).

The v1.3 register-grid supervision heads on the decode-only maps (worldcover, srtm, osm, canopy height, cdl, worldcereal). The maps are
not reconstructed or discriminated; their decoder tokens are dropped.

See ``gan_common.py`` for the shared recipe. W&B project ``2026_12_06_gan_loss``;
trained as ``v1_3_gan_maps_l1``.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gan_common  # noqa: E402
from base import build_visualize_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/gan_maps_l1.py"

WITH_MAPS = True
ADVERSARIAL = False

build_common_components = partial(
    gan_common.build_common_components, with_maps=WITH_MAPS
)
build_model_config = partial(
    gan_common.build_model_config, with_maps=WITH_MAPS, adversarial=ADVERSARIAL
)
build_train_module_config = partial(
    gan_common.build_train_module_config, with_maps=WITH_MAPS, adversarial=ADVERSARIAL
)
build_dataloader_config = gan_common.build_dataloader_config
build_dataset_config = gan_common.build_dataset_config


def build_trainer_config(common: CommonComponents):
    """Teacher (d768) in-loop evals, re-importing THIS module."""
    return gan_common.build_trainer_config(common, MODULE_PATH)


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
