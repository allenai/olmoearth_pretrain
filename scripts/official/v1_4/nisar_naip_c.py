"""NISAR + NAIP "run C": the released v1.3 recipe with NISAR and NAIP inputs.

Rebuilds ``v1_3_nisar_naip_c`` (trained 2026-10-29..11-03 on
``favyen/20261028-nisar-naip-c`` @ e4b625b58, 667,200 steps, W&B
``2026_10_23_nisar_pretrain``) on the current code.

**Recipe.** The released OlmoEarth-v1_3-Base recipe (``v1_3_rc_ld1_pixtgt_pix512``),
which differs from ``../v1_3/base.py`` in four places: a 1-layer AttentionPooler,
``rope_mixed_base`` 10000, per-batch location-query patch sizes under a 512-query budget,
and pixel-resolution MIM targets.

**Inputs.** ``nisar_asc`` / ``nisar_desc`` (NISAR L-band GCOV HH/HV, dB) and ``naip_10``
(2.5 m NAIP RGBIR on the S2 token grid) are encoded on top of S2, S1 and Landsat.

**Data.** Two H5 sets, concatenated:

* random-time: 100k osm_sampling tiles (400,000 samples, 70,068 with NAIP; 2016-2024
  dates, no NISAR), picked from the naip_10 H5 by ``OSM_RANDOM_TIME_FILTER_IDX_FILE``;
* recent: osm_recent (399,848 samples, 12 months spanning 2025-10-20..2026-10-15, so
  S2 / S1 / Landsat / NISAR are co-temporal), with 2024/2025 NAIP on its CONUS tiles.

**Masking and shapes.**

* Every rank batch draws ``e ~ U{1..4}`` visible encode-decode band sets (a sample
  with ``n <= e`` present draws its own ``e ~ U{1..n-1}``); its other present band sets
  are hidden.
* Half of each visible band set's tokens are encoded and the rest predicted. Every
  hidden band-set token is a decode candidate.
* At most ``MAX_DECODE_TOKENS`` predicted encode-decode tokens per sample (a uniform
  subset; the rest are target-only). Every decode-only map token is predicted on top,
  as in v1.3.
* The crop is sized by the encoder budget ``e * hw^2 * t / 2 <= 512`` (``>= 38``), so
  ``e = 2`` gives exactly v1.3's shapes. The grid is capped at ``hw <= 20``, so larger
  crops at ``e = 1`` come from more timesteps, not more area.
* Every rank draws the same shape per step (``sync_shapes_across_ranks``), and the
  patch-discrimination loss truncates its score matrices to the decoder tokens (exact).
* Rank microbatch 32 (two microbatches per rank on 8 GPUs at global batch 512): the
  same optimization as 64. Microbatch 64 ran out of memory in run C's smoke test (before
  the grid cap) and has not been retried since.

**In-loop evals** are ``../v1_3/base.py``'s (AEF trials + PASTIS on the student at
d128 / d64), run as Beaker jobs that re-import ``MODULE_PATH``.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from olmo_core.train.common import Duration  # noqa: E402
from v1_2.base import build_trainer_config as _v1_2_build_trainer_config  # noqa: E402
from v1_3.base import (
    build_common_components as _v1_3_build_common_components,  # noqa: E402
)
from v1_3.base import (
    build_dataloader_config as _v1_3_build_dataloader_config,  # noqa: E402
)
from v1_3.base import build_model_config as _v1_3_build_model_config  # noqa: E402
from v1_3.base import (  # noqa: E402
    build_train_module_config as _v1_3_build_train_module_config,
)
from v1_3.base import build_visualize_config, set_student_loop_evals  # noqa: E402

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig  # noqa: E402
from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
    main,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.masking import MaskingConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_4/nisar_naip_c.py"
WANDB_PROJECT = "2026_12_11_v1_4_nisar_naip"
# Same step count as v1.3 (300 epochs of the full osm_sampling H5); 300 epochs of this
# ~800k-sample mix would be only ~470k steps.
MAX_STEPS = 667_200

# --- released v1.3 recipe (v1_3_rc_ld1_pixtgt_pix512) on top of ../v1_3/base.py ---------
POOLER_DEPTH = 1
# What the released v1.3 trained with; ../v1_2/base.py now sets 10.0.
ROPE_MIXED_BASE = 10000.0
MAX_LOCATION_QUERIES = 512

# --- modalities and data ------------------------------------------------------------------
EXTRA_MODALITIES = [
    Modality.NISAR_ASC.name,
    Modality.NISAR_DESC.name,
    Modality.NAIP_10.name,
]
OSM_SAMPLING_NAIP_H5_DIR = (
    "/weka/dfive-default/helios/dataset/osm_sampling/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_landsat_naip_10_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_"
    "worldcereal_worldcover_wri_canopy_height_map/1138828"
)
# The random-time tiles, as indices into the naip_10 H5 above.
OSM_RANDOM_TIME_FILTER_IDX_FILE = (
    "/weka/dfive-default/helios/dataset/osm_recent/filters/"
    "osm_sampling_naip10_random_time_100k_sample_idx.npy"
)
OSM_RECENT_NAIP_H5_DIR = (
    "/weka/dfive-default/helios/dataset/osm_recent/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_naip_10_nisar_asc_nisar_desc_openstreetmap_raster_sentinel1_"
    "sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_wri_canopy_height_map/399848"
)

# --- masking and shape sampler ---------------------------------------------------------------
# v1.3's largest encoder count: 2 of 3 band sets visible, half of hw^2 t <= 512.
ENCODER_TOKEN_BUDGET = 512
MIN_ENCODER_TOKENS = 38  # = v1.3's hw^2 t >= 38 at e = 2
MAX_NUM_VISIBLE = 4
# Predicted encode-decode tokens per sample (maps excluded).
MAX_DECODE_TOKENS = 1024
MAX_GRID = 20  # v1.3's largest grid within its budget (hw^2 <= 512)
# v1.3's all-token budget and floor scaled by 5/3 for the two NISAR band sets. With the
# encoder budget these do not size the crops; kept as trained.
TOKEN_BUDGET = 5120
MIN_TOKENS_PER_INSTANCE = 380
RANK_MICROBATCH_SIZE = 32


def build_common_components(
    script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
) -> CommonComponents:
    """The v1.3 modalities + NISAR asc/desc + naip_10.

    Module-level: the in-loop eval jobs look it up to rebuild the model's tokenization.
    """
    config = _v1_3_build_common_components(script, cmd, run_name, cluster, overrides)
    config.training_modalities = [*config.training_modalities, *EXTRA_MODALITIES]
    return config


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """The released v1.3 model: 1-layer pooler, rope_mixed_base 10000."""
    config = _v1_3_build_model_config(common)
    pooler_config = config.encoder_config.attention_pooler_config
    assert pooler_config is not None
    pooler_config.pooler_depth = POOLER_DEPTH
    config.encoder_config.rope_mixed_base = ROPE_MIXED_BASE
    config.decoder_config.rope_mixed_base = ROPE_MIXED_BASE
    return config


def build_dataset_config(common: CommonComponents) -> OlmoEarthConcatDatasetConfig:
    """random-time osm_sampling 100k (with naip_10) + osm_recent (with NISAR + naip_10)."""
    return OlmoEarthConcatDatasetConfig(
        dataset_configs=[
            OlmoEarthDatasetConfig(
                h5py_dir=OSM_SAMPLING_NAIP_H5_DIR,
                training_modalities=common.training_modalities,
                filter_idx_file=OSM_RANDOM_TIME_FILTER_IDX_FILE,
            ),
            OlmoEarthDatasetConfig(
                h5py_dir=OSM_RECENT_NAIP_H5_DIR,
                training_modalities=common.training_modalities,
            ),
        ],
    )


def set_masking(masking_config: MaskingConfig) -> None:
    """Uniform visible count, predicted visible remainder, decode cap (maps excluded)."""
    strategy = masking_config.strategy_config
    assert strategy["type"] == "random_time_with_decode", strategy
    strategy["num_visible"] = "uniform"
    strategy["decode_visible_remainder"] = True
    strategy["max_decode_tokens"] = MAX_DECODE_TOKENS
    strategy["decode_cap_skips_decode_only"] = True


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """Shapes from the encoder budget (t / 2), one visible count per step on all ranks."""
    config = _v1_3_build_dataloader_config(common)
    config.max_location_queries = MAX_LOCATION_QUERIES
    config.token_budget = TOKEN_BUDGET
    config.min_tokens_per_instance = MIN_TOKENS_PER_INSTANCE
    assert config.masking_config is not None
    set_masking(config.masking_config)
    config.encoder_token_budget = ENCODER_TOKEN_BUDGET
    config.min_encoder_tokens = MIN_ENCODER_TOKENS
    config.max_num_visible = MAX_NUM_VISIBLE
    config.encoder_budget_half_t = True
    config.sync_shapes_across_ranks = True
    config.sampled_hw_p_list = [h for h in config.sampled_hw_p_list if h <= MAX_GRID]
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """The v1.3 train module with pixel targets, the new masking and truncated patch-disc."""
    config = _v1_3_build_train_module_config(common)
    config.pixel_targets = True
    set_masking(config.masking_config)
    config.loss_config.loss_config["truncate_to_decoder"] = True
    config.rank_microbatch_size = RANK_MICROBATCH_SIZE
    return config


def build_trainer_config_for(common: CommonComponents, module_path: str):
    """v1.3's student in-loop evals re-importing ``module_path``, own W&B project, 667,200 steps.

    Keeps every permanent checkpoint (5k steps, ~2.9 GB each), as run C did: the in-loop
    eval jobs and later evals at matched steps load them after training has moved on.
    """
    trainer_config = set_student_loop_evals(
        _v1_2_build_trainer_config(common), module_path
    )
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.callbacks["checkpointer"].max_checkpoints = None
    trainer_config.max_duration = Duration.steps(MAX_STEPS)
    return trainer_config


def build_trainer_config(common: CommonComponents):
    """The trainer, with in-loop evals re-importing THIS module."""
    return build_trainer_config_for(common, MODULE_PATH)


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
