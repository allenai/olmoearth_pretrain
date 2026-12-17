r"""Pair-scorer text heads on the frozen published v1.3 (Part 5: more layers).

v1.3's location tokens and the text embedding each go through a linear map to PAIR_LATENT,
the two are concatenated and two layers (PAIR_HIDDEN, GELU, 1) give a logit per (token, text)
pair; the losses (cell-caption InfoNCE, label classification) are unchanged. Only the head
trains, on text_mix_frozen.py's head-only schedule (20k steps at 1e-3).

    pair_labels_frozen_clean.py           labels_heldbench_clean.py's data and holdout
    pair_captions_labels_frozen_clean.py  captions_labels_clean.py's data and holdout
"""

from collections.abc import Callable

import text_mix_frozen as frozen
from frozen import freeze

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig
from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig

PAIR_LATENT = 512
PAIR_HIDDEN = 256


def pair_model(config: LatentMIMConfig) -> LatentMIMConfig:
    """A model config frozen at the published weights, its head a pair scorer."""
    config = freeze(config)
    assert config.text_head_config is not None
    config.text_head_config.pair_latent = PAIR_LATENT
    config.text_head_config.pair_hidden = PAIR_HIDDEN
    return config


def run(
    model_config_builder: Callable[[CommonComponents], LatentMIMConfig],
    dataset_config_builder: Callable[[CommonComponents], OlmoEarthConcatDatasetConfig],
) -> None:
    """Run with the given (unfrozen) model and dataset builders."""
    main(
        common_components_builder=frozen.build_common_components,
        model_config_builder=lambda common: pair_model(model_config_builder(common)),
        train_module_config_builder=frozen.build_train_module_config,
        dataset_config_builder=dataset_config_builder,
        dataloader_config_builder=frozen.build_dataloader_config,
        trainer_config_builder=frozen.build_trainer_config,
        visualize_config_builder=frozen.build_visualize_config,
    )
