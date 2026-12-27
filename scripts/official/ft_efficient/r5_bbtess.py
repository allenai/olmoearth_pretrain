"""FT-first efficient model, round 5 run BBtess: run BB plus TESSERA v2 distillation.

``r5_bb.py`` (round-4 best recipe at patch sizes 1..8) plus the ``tess_distill``
supervision head of the v1.3 Strata-losses arms (branch
``favyen/20261128-strata-losses``, ``strata2_arms.py``): TESSERA v2 Large embeddings
(128-d, 10 m) join the dataset as a decode-only modality and one more linear
supervision head on the location-token grid regresses them with ``1 - cos`` per pixel,
weight 1. The embeddings are not in the H5 files: they are read from the int8
precomputed store built for the TESSERA v2 modality PR (branch
``favyen/20261211-tessera-v2-map``; values * 1/32, nodata -128, 99.5% of the 1,138,828
training samples; see the store's PROVENANCE.md). Samples without them mark the
modality missing, which the supervision loss skips.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import r5_bb  # noqa: E402
from r5_bb import (  # noqa: E402, F401  (re-exported for tools that build the config)
    build_common_components,
    build_trainer_config,
    build_visualize_config,
)
from r5_bb import build_dataset_config as _bb_build_dataset_config  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.precomputed import PrecomputedModalityConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.supervision_head import (  # noqa: E402
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.train.masking import MaskingConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

TESSERA = Modality.TESSERA_V2.name
TESSERA_STORE = (
    "/weka/dfive-default/helios/dataset/osm_sampling/precomputed/"
    "tessera_v2_large_int8/1138828"
)
TESSERA_SCALE = 1 / 32
TESSERA_NODATA = -128.0
TESSERA_LOSS_WEIGHT = 1.0


def _add_decode_only(masking_config: MaskingConfig) -> MaskingConfig:
    """Copy of ``masking_config`` with TESSERA as one more decode-only modality."""
    strategy = dict(masking_config.strategy_config)
    only_decode = list(strategy["only_decode_modalities"])
    if TESSERA not in only_decode:
        only_decode.append(TESSERA)
    strategy["only_decode_modalities"] = only_decode
    return replace(masking_config, strategy_config=strategy)


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """Run BB's model plus the TESSERA ``1 - cos`` supervision head."""
    config = r5_bb.build_model_config(common)
    sup = config.supervision_head_config
    assert sup is not None
    sup.modality_configs[TESSERA] = SupervisionModalityConfig(
        task_type=SupervisionTaskType.REGRESSION,
        num_output_channels=Modality.TESSERA_V2.num_bands,
        weight=TESSERA_LOSS_WEIGHT,
        regression_loss_type="cos",
    )
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Run BB's train module with TESSERA decode-only."""
    config = r5_bb.build_train_module_config(common)
    config.masking_config = _add_decode_only(config.masking_config)
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Run BB's dataloader with TESSERA decode-only (so outside the token budget)."""
    config = r5_bb.build_dataloader_config(common)
    config.masking_config = _add_decode_only(config.masking_config)
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """Run BB's dataset plus TESSERA from the precomputed store."""
    config = _bb_build_dataset_config(common)
    config.training_modalities = list(config.training_modalities) + [TESSERA]
    config.precomputed_modalities = {
        TESSERA: PrecomputedModalityConfig(
            path=TESSERA_STORE, scale=TESSERA_SCALE, nodata=TESSERA_NODATA
        )
    }
    return config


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
