"""OlmoEarth pretraining with TESSERA v2 embeddings as a decode-only map modality.

The model and training are v1.3 (``scripts/official/v1_3/base.py``) with ``tessera_v2``
(TESSERA v2 Large student embeddings, 128 channels, used as stored) as one more
decode-only map modality: the decoder predicts it and the patch-discrimination loss
scores it against the frozen random-projection target, like worldcover. There is no
supervision head for it.

TESSERA embeddings exist for 1,133,592 of the 1,138,828 samples (99.5%), computed from
every S2 and S1 capture in each sample's ~1-year window (the all-captures dataset) and
read from an int8 precomputed store keyed by H5 sample index; the other samples, and
pixels with no valid observation, are missing the modality. The store's
``PROVENANCE.md`` says how it was made.
"""

import logging
import sys
from pathlib import Path

# Allow importing from scripts/official/.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))

from v1_3.base import (  # noqa: E402
    build_common_components as _v1_3_build_common_components,
)
from v1_3.base import (  # noqa: E402
    build_dataloader_config as _v1_3_build_dataloader_config,
)
from v1_3.base import build_dataset_config as _v1_3_build_dataset_config  # noqa: E402
from v1_3.base import (  # noqa: E402
    build_model_config,  # noqa: E402
    build_visualize_config,
    set_student_loop_evals,
)
from v1_3.base import (  # noqa: E402
    build_train_module_config as _v1_3_build_train_module_config,
)
from v1_3.base import build_trainer_config as _v1_3_build_trainer_config  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.precomputed import PrecomputedModalityConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402
from olmoearth_pretrain.train.masking import MaskingConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/vnext/202612/tessera_distillation.py"
WANDB_PROJECT = "2026_12_11_vnext_tessera"

TESSERA_V2 = Modality.TESSERA_V2.name
# idx.npy + values.npy keyed by the v1.3 H5's sample index (1,138,828 samples); built by
# scripts/tools/build_tessera_v2_precomputed.py. int8: value = round(32 * embedding),
# -128 = no observation.
TESSERA_V2_DIR = "/weka/dfive-default/helios/dataset/osm_sampling/precomputed/tessera_v2_large_int8/1138828"
TESSERA_V2_SCALE = 1 / 32
TESSERA_V2_NODATA = -128


def build_common_components(*args, **kwargs) -> CommonComponents:
    """v1.3 modalities + tessera_v2 (model, decoder, target encoder, token exits)."""
    common = _v1_3_build_common_components(*args, **kwargs)
    common.training_modalities = list(common.training_modalities) + [TESSERA_V2]
    return common


def _with_tessera_decode_only(masking_config: MaskingConfig) -> MaskingConfig:
    """Add tessera_v2 to the masking strategy's decode-only modalities."""
    strategy = dict(masking_config.strategy_config)
    strategy["only_decode_modalities"] = list(strategy["only_decode_modalities"]) + [
        TESSERA_V2
    ]
    masking_config.strategy_config = strategy
    return masking_config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """v1.3 train module; tessera_v2 decode-only."""
    config = _v1_3_build_train_module_config(common)
    config.masking_config = _with_tessera_decode_only(config.masking_config)
    return config


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """v1.3 dataloader; tessera_v2 decode-only."""
    config = _v1_3_build_dataloader_config(common)
    config.masking_config = _with_tessera_decode_only(config.masking_config)
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthDatasetConfig:
    """The v1.3 H5 + tessera_v2 from its int8 precomputed store."""
    config = _v1_3_build_dataset_config(common)
    config.precomputed_modalities = {
        TESSERA_V2: PrecomputedModalityConfig(
            path=TESSERA_V2_DIR, scale=TESSERA_V2_SCALE, nodata=TESSERA_V2_NODATA
        )
    }
    return config


def build_trainer_config(common: CommonComponents):
    """v1.3 trainer and in-loop evals, re-importing THIS module, in this run's project."""
    config = set_student_loop_evals(_v1_3_build_trainer_config(common), MODULE_PATH)
    config.callbacks["wandb"].project = WANDB_PROJECT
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
