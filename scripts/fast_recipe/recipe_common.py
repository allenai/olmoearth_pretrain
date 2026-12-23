"""Shared pieces of the fast-recipe training scripts.

Goal of the fast recipes: the v1.3 eval quality in under 4 h of wall clock on one H100.
Every recipe here is the v1.3 stack (``scripts/official/v1_3/base.py``) with:

* a wall-clock budget (:mod:`olmoearth_pretrain.train.time_budget`): training stops at
  ``FR_JOB_START + FR_BUDGET_S - reserve`` and the cosine LR schedule follows elapsed
  time, so a recipe needs no step count;
* in-loop evals off (the final checkpoint is evaluated by separate jobs);
* no intermediate permanent checkpoints (one final save at the deadline);
* the chunked #705 H5 set with ``read_crop_only``.

The architecture of each recipe is baked into its own module (eval jobs rebuild the
model from ``MODULE_PATH``), so each module calls :func:`set_module_evals` with its path.
"""

import os
import sys
from pathlib import Path

# The official recipes live in scripts/official.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "official"))

from olmo_core.train.common import Duration  # noqa: E402
from v1_3 import base as v13  # noqa: E402

from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.nn.location_token_distillation_head import (  # noqa: E402
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.train.time_budget import (  # noqa: E402
    TimeBudgetCallback,
    TimeBudgetCosWithWarmup,
)

H5_705 = (
    "/weka/dfive-default/helios/dataset/osm_sampling_h5_20261219/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_"
    "worldcover_worldpop_wri_canopy_height_map/1139100"
)

# Total wall-clock budget measured from the job script's start (FR_JOB_START), leaving
# ~7 min of the 4 h for Beaker/gantry setup before the script starts.
DEFAULT_BUDGET_S = 4 * 3600 - 420
# Kept back at the end for the final (synchronous) checkpoint save and shutdown.
RESERVE_S = 240


def build_v13_sized_model_config(
    common: CommonComponents, size_name: str, pooler_dim: int
) -> LatentMIMConfig:
    """The v1.3 model (pooler + supervision heads + [128, 64] student) at another size."""
    config = v13.build_attention_pooler_model_config(
        common, pooler_dim=pooler_dim, size_name=size_name
    )
    config.supervision_head_config = v13.build_supervision_head_config()
    pooler_config = config.encoder_config.attention_pooler_config
    assert pooler_config is not None
    pooler_config.student_dims = list(v13.PROJECTION_DIMS)
    pooler_config.student_output_norm = True
    config.location_token_distillation_head_config = (
        LocationTokenDistillationHeadConfig(
            back_projection_hidden=v13.BACK_PROJECTION_HIDDEN
        )
    )
    return config


def time_budget_scheduler(warmup: int, alpha_f: float = 0.1) -> TimeBudgetCosWithWarmup:
    """Cosine over the wall-clock budget after ``warmup`` steps of linear warmup."""
    return TimeBudgetCosWithWarmup(warmup=warmup, alpha_f=alpha_f)


def apply_fast_trainer(trainer_config, module_path: str):
    """Budget callback, evals off, one final checkpoint; evals pointed at module_path."""
    trainer_config = v13.set_student_loop_evals(trainer_config, module_path)
    trainer_config.callbacks["downstream_evaluator"].enabled = False
    budget = float(os.environ.get("FR_BUDGET_S", DEFAULT_BUDGET_S))
    trainer_config.callbacks["time_budget"] = TimeBudgetCallback(
        budget_s=budget, reserve_s=RESERVE_S
    )
    # The budget callback ends training; max_duration only has to be out of reach.
    trainer_config.max_duration = Duration.steps(100_000_000)
    ckpt = trainer_config.callbacks["checkpointer"]
    ckpt.save_interval = 100_000_000
    ckpt.ephemeral_save_interval = None
    return trainer_config


def build_dataset_config(common: CommonComponents):
    """The v1.3 dataset on the chunked #705 set with crop-only reads."""
    config = v13.build_dataset_config(common)
    config.h5py_dir = H5_705
    config.read_crop_only = True
    return config
