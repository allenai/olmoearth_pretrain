"""NISAR + NAIP "run C" with TESSERA v2 as a decode-only map: the Base run.

``naip_nisar.py`` (the released v1.3 recipe with NISAR and NAIP inputs) plus
``tessera_distillation.py``'s ``tessera_v2`` target: the decoder predicts the TESSERA v2
Large embedding map and the patch-discrimination loss scores it against the frozen
random-projection target, like worldcover. There is no supervision head for it.

**TESSERA coverage.** Only the random-time osm_sampling half of the data has TESSERA
embeddings (99.5% of its 400,000 samples); osm_recent has none, so ``tessera_v2`` is
missing on that half. The int8 store is keyed by the v1.3 H5's sample index, and the
naip_10 H5 read here holds the same samples in a different tile order, so
``TESSERA_V2_INDEX_MAP`` translates (built and checked on S2 / S1 / Landsat pixels by
``scripts/tools/build_tessera_v2_naip_h5_index_map.py``).

**Variants.** ``build_*_for`` take the model size, learning rate, schedule and length,
so the Large runs (``naip_nisar_tessera_large*.py``) differ from this one only there.
Each run script exports its own ``build_*`` functions: the in-loop eval jobs import the
script named by ``MODULE_PATH`` and look them up by name.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))

import naip_nisar  # noqa: E402
from olmo_core.optim.scheduler import Scheduler  # noqa: E402
from olmo_core.train.common import Duration  # noqa: E402
from v1_3.base import build_visualize_config  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.precomputed import PrecomputedModalityConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
    main,
)
from olmoearth_pretrain.internal.utils import MODEL_SIZE_ARGS  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.masking import MaskingConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/vnext/202612/naip_nisar_tessera.py"
WANDB_PROJECT = "2026_12_21_naip_nisar_tessera"

TESSERA_V2 = Modality.TESSERA_V2.name
# idx.npy + values.npy keyed by the v1.3 H5's sample index; int8, value = round(32 *
# embedding), -128 = no observation. See tessera_distillation.py.
TESSERA_V2_DIR = "/weka/dfive-default/helios/dataset/osm_sampling/precomputed/tessera_v2_large_int8/1138828"
TESSERA_V2_SCALE = 1 / 32
TESSERA_V2_NODATA = -128
# naip_10 H5 sample index -> v1.3 H5 sample index.
TESSERA_V2_INDEX_MAP = (
    "/weka/dfive-default/helios/dataset/osm_sampling/precomputed/"
    "tessera_v2_large_int8/naip10_h5_to_v13_h5_sample_idx.npy"
)

LARGE_SIZE_NAME = "large_shallow_decoder"
# The Large runs keep a permanent checkpoint every 20k steps (Base: every 5k). Must
# divide the in-loop eval interval (80k).
LARGE_SAVE_INTERVAL = 20_000


def build_common_components(
    script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
) -> CommonComponents:
    """The NISAR + NAIP modalities + tessera_v2."""
    common = naip_nisar.build_common_components(
        script, cmd, run_name, cluster, overrides
    )
    common.training_modalities = [*common.training_modalities, TESSERA_V2]
    return common


def build_model_config_for(
    common: CommonComponents, size_name: str | None = None
) -> LatentMIMConfig:
    """The run C model; with ``size_name``, at that preset with the pooler at its width.

    Only the size fields change, as in the v1.3 Large run
    (``v1_3_large_rc_ld1_pixtgt_pix512``): encoder / decoder width, depth and heads, and
    the pooler's storage and attention widths.
    """
    config = naip_nisar.build_model_config(common)
    if size_name is None:
        return config
    size = MODEL_SIZE_ARGS[size_name]
    width = size["encoder_embedding_size"]
    assert size["decoder_embedding_size"] == width
    encoder = config.encoder_config
    decoder = config.decoder_config
    pooler = encoder.attention_pooler_config
    assert pooler is not None
    # Base runs the pooler's attention at encoder width; keep that.
    assert pooler.attn_dim == encoder.embedding_size
    assert encoder.mlp_ratio == decoder.mlp_ratio == size["mlp_ratio"]
    encoder.embedding_size = width
    encoder.depth = size["encoder_depth"]
    encoder.num_heads = size["encoder_num_heads"]
    pooler.pooler_dim = width
    pooler.attn_dim = width
    decoder.encoder_embedding_size = width
    decoder.decoder_embedding_size = width
    decoder.depth = size["decoder_depth"]
    decoder.num_heads = size["decoder_num_heads"]
    decoder.pooler_dim = width
    return config


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The run C Base model."""
    return build_model_config_for(common)


def _with_tessera_decode_only(masking_config: MaskingConfig) -> MaskingConfig:
    """Add tessera_v2 to the masking strategy's decode-only modalities."""
    strategy = dict(masking_config.strategy_config)
    strategy["only_decode_modalities"] = [
        *strategy["only_decode_modalities"],
        TESSERA_V2,
    ]
    masking_config.strategy_config = strategy
    return masking_config


def build_train_module_config_for(
    common: CommonComponents,
    *,
    lr: float | None = None,
    scheduler: Scheduler | None = None,
    rank_microbatch_size: int | None = None,
) -> LatentMIMTrainModuleConfig:
    """Run C's train module with tessera_v2 decode-only; optionally another LR schedule."""
    config = naip_nisar.build_train_module_config(common)
    config.masking_config = _with_tessera_decode_only(config.masking_config)
    if lr is not None:
        config.optim_config.lr = lr
    if scheduler is not None:
        config.scheduler = scheduler
    if rank_microbatch_size is not None:
        config.rank_microbatch_size = rank_microbatch_size
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """Run C's train module (lr 1e-4, 8k warmup + cosine) with tessera_v2 decode-only."""
    return build_train_module_config_for(common)


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Run C's dataloader; tessera_v2 decode-only."""
    config = naip_nisar.build_dataloader_config(common)
    assert config.masking_config is not None
    config.masking_config = _with_tessera_decode_only(config.masking_config)
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """Run C's data, with tessera_v2 on the random-time osm_sampling half."""
    config = naip_nisar.build_dataset_config(common)
    osm_sampling = config.dataset_configs[0]
    assert osm_sampling.h5py_dir == naip_nisar.OSM_SAMPLING_NAIP_H5_DIR
    osm_sampling.precomputed_modalities = {
        TESSERA_V2: PrecomputedModalityConfig(
            path=TESSERA_V2_DIR,
            scale=TESSERA_V2_SCALE,
            nodata=TESSERA_V2_NODATA,
            sample_index_map_file=TESSERA_V2_INDEX_MAP,
        )
    }
    return config


def build_trainer_config_for(
    common: CommonComponents,
    module_path: str,
    *,
    max_steps: int = naip_nisar.MAX_STEPS,
    save_interval: int | None = None,
):
    """Run C's trainer and in-loop evals re-importing ``module_path``, in this project."""
    config = naip_nisar.build_trainer_config_for(common, module_path)
    config.callbacks["wandb"].project = WANDB_PROJECT
    config.max_duration = Duration.steps(max_steps)
    if save_interval is not None:
        config.callbacks["checkpointer"].save_interval = save_interval
    return config


def build_trainer_config(common: CommonComponents):
    """The trainer, with in-loop evals re-importing THIS module."""
    return build_trainer_config_for(common, MODULE_PATH)


def run_with(model_config_builder, train_module_config_builder, trainer_config_builder):
    """Run a variant: shared modalities, data and dataloader, the given other builders."""
    main(
        common_components_builder=build_common_components,
        model_config_builder=model_config_builder,
        train_module_config_builder=train_module_config_builder,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=trainer_config_builder,
        visualize_config_builder=build_visualize_config,
    )


if __name__ == "__main__":
    run_with(build_model_config, build_train_module_config, build_trainer_config)
