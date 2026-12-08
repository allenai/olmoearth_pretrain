"""``gan_base`` with the discriminator loss cut off from the shared encoder.

At 80k/160k ``gan_base`` was far behind the L1-only arm downstream (d768 mean
0.458 / 0.509 vs 0.595 / 0.607), and its L1 lagged from step 0, before the adversarial
ramp: the discriminator BCE training the encoder through the registers is the likely
cause. Here the discriminator sees detached registers and detached patch-embedding
parameters, so its loss trains only the discriminator decoder; the encoder learns from
L1 + the generator's adversarial term. With the encoder out of the D loss, its weight
goes back to 1.0.

See ``gan_common.py`` for the shared recipe. W&B project ``2026_12_06_gan_loss``;
trained as ``v1_3_gan_base_ddet``.
"""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gan_common  # noqa: E402
from base import build_visualize_config  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

MODULE_PATH = "scripts/official/v1_3/ablations/gan_base_ddet.py"

WITH_MAPS = False
ADVERSARIAL = True

build_common_components = partial(
    gan_common.build_common_components, with_maps=WITH_MAPS
)
build_model_config = partial(
    gan_common.build_model_config, with_maps=WITH_MAPS, adversarial=ADVERSARIAL
)
build_train_module_config = partial(
    gan_common.build_train_module_config,
    with_maps=WITH_MAPS,
    adversarial=ADVERSARIAL,
    disc_trains_encoder=False,
    disc_loss_weight=1.0,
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
