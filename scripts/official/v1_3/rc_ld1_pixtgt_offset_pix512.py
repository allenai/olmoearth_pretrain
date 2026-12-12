"""v1.3 release-candidate recipe with the sub-patch offset loss (PR #630).

Port of ``scripts/official/v1_3/ablations/rc_ld1_pixtgt_phase1_pix512.py`` from
``gabi/latent-phase-penalty``, trained as ``v1_3_rc_ld1_pixtgt_phase1_pix512`` (W&B
``20260921_perceiver_shapes``, run ``rpjc5up2``). That run is the one PR #630
evaluated. The original script used the pre-rename Perceiver/latent names; this one
builds the same configuration with the current AttentionPooler/location-query names.

Relative to ``base.py`` (the shipped OlmoEarth-v1_3-Base recipe):

* AttentionPooler depth 1 instead of 4.
* Pixel-resolution MIM targets (``pixel_targets``): each token cell is scored on one
  uniformly drawn pixel, shared across its timesteps and modalities.
* Per-pixel location queries in training: each rank batch draws a location-query
  patch size that divides its patch size, under a budget of 512 location queries per
  sample (``max_location_queries``; ``max_latents`` in the original run).
* Sub-patch offset loss at weight 1.0 (``latent_phase_penalty`` in the original run).
  It applies whenever a batch's location queries are finer than its patches.
* ``rope_mixed_base`` 10000.0, the value this run and the shipped v1.3 trained with.
  ``base.py`` inherits 10.0 from ``v1_2/base.py``.

In-loop evals: ``base.py``'s 18 student tasks at patch size 1, plus the original run's
extra tasks at one location query per pixel: the d128 student at patch sizes 2 and 4,
and m-eurosat and PASTIS on the d768 location tokens at patch size 4.
"""

import logging
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import (  # noqa: E402
    STUDENT_LOOP_EVAL_INTERVAL_STEPS,
    build_dataset_config,
    build_visualize_config,
    route_loop_evals_through_beaker,
    set_student_loop_evals,
)
from base import (  # noqa: E402
    build_common_components as _v1_3_build_common_components,
)
from base import build_dataloader_config as _v1_3_build_dataloader_config  # noqa: E402
from base import build_model_config as _v1_3_build_model_config  # noqa: E402
from base import (  # noqa: E402
    build_train_module_config as _v1_3_build_train_module_config,
)
from olmo_core.launch.beaker import BeakerEnvVar  # noqa: E402
from olmo_core.train.common import Duration  # noqa: E402
from v1_2.base import build_trainer_config as _v1_2_build_trainer_config  # noqa: E402

from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoaderConfig  # noqa: E402
from olmoearth_pretrain.internal.all_evals import EMBEDDING_EVAL_TASKS  # noqa: E402
from olmoearth_pretrain.internal.experiment import (  # noqa: E402
    CommonComponents,
    SubCmd,
    main,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModuleConfig,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py"

POOLER_DEPTH = 1
MAX_LOCATION_QUERIES = 512
SUBPATCH_OFFSET_LOSS_WEIGHT = 1.0
ROPE_MIXED_BASE = 10000.0
#: torch.compile's on-disk caches (Inductor graphs, Triton kernels): restarts and later
#: runs of this recipe reuse the compiled kernels.
COMPILE_CACHE_DIR = "/weka/dfive-default/olmoearth_pretrain/compile_cache/v1_3_rc"

# Student tasks the original run also scored at coarser encoder patch sizes, one
# location query per pixel. Names are the patch-size-1 tasks in EMBEDDING_EVAL_TASKS.
PS2_STUDENT_TASKS = (
    "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "ethiopia_crops_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat",
)
PS4_STUDENT_TASKS = (
    "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "canada_crops_coarse_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "canada_crops_fine_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "descals_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "ethiopia_crops_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "glance_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "lcmap_lu_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
    "pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat",
    "us_trees_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
)
# Catalog tasks the original run scored on the d768 location tokens.
LOCATION_TOKEN_TASKS = ("m-eurosat", "pastis")
LOCATION_TOKEN_TASK_PATCH_SIZE = 4


def build_model_config(common: CommonComponents) -> LatentMIMConfig:
    """base.py's model with a 1-layer AttentionPooler and RoPE-mixed base 10000."""
    config = _v1_3_build_model_config(common)
    pooler = config.encoder_config.attention_pooler_config
    assert pooler is not None
    pooler.pooler_depth = POOLER_DEPTH
    config.encoder_config.rope_mixed_base = ROPE_MIXED_BASE
    config.decoder_config.rope_mixed_base = ROPE_MIXED_BASE
    return config


def build_common_components(
    script: str, cmd: SubCmd, run_name: str, cluster: str, overrides: list[str]
) -> CommonComponents:
    """base.py's components, with torch.compile's caches on Weka (COMPILE_CACHE_DIR)."""
    common = _v1_3_build_common_components(script, cmd, run_name, cluster, overrides)
    if common.launch is not None and common.launch.weka_buckets:
        common.launch.env_vars.append(
            BeakerEnvVar(name="TORCHINDUCTOR_CACHE_DIR", value=COMPILE_CACHE_DIR)
        )
    return common


def build_dataloader_config(common: CommonComponents) -> OlmoEarthDataLoaderConfig:
    """base.py's dataloader with per-pixel location queries under a 512 budget."""
    config = _v1_3_build_dataloader_config(common)
    config.max_location_queries = MAX_LOCATION_QUERIES
    # Speed only (same batches): keep each rank's dataloader workers off 3 physical
    # cores and pin the training process's main thread there, so the workers do not
    # slow the thread issuing GPU work (see olmoearth_pretrain/data/cpu_affinity.py);
    # ~13% faster median step in a 1,200-step test.
    config.reserved_cores_per_rank = 3
    config.pin_main_thread = True
    return config


def build_train_module_config(common: CommonComponents) -> LatentMIMTrainModuleConfig:
    """base.py's train module with pixel targets and the sub-patch offset loss."""
    config = _v1_3_build_train_module_config(common)
    config.pixel_targets = True
    config.subpatch_offset_loss_weight = SUBPATCH_OFFSET_LOSS_WEIGHT
    # Speed only: same loss and gradients as plain bf16 autocast (see
    # olmoearth_pretrain/train/cast_once.py); ~3% faster step in a same-run A/B.
    config.cast_linear_weights_once = True
    # Speed only: compile the whole training forward (model, targets and losses) with
    # dynamic shapes; Dynamo inlines the per-block compiled blocks. About 15 ms per step
    # faster than per-block compile alone, and within 0.12% of its loss in a 30k-step
    # A/B. Before step 1 the train module compiles every batch shape: about 35 min with
    # COMPILE_CACHE_DIR warm, about 85 min cold. base.py keeps compile off because it
    # degraded training quality; those A/Bs predate PR #600, which fixed Dynamo skipping
    # RoPE, and a compiled 30k-step A/B on this recipe since matched eager within seed noise.
    config.compile_model = True
    config.compile_model_forward = True
    return config


def _extra_loop_eval_tasks(catalog: dict) -> dict:
    """The original run's evals beyond base.py's, all at one location query per pixel."""
    interval = Duration.steps(STUDENT_LOOP_EVAL_INTERVAL_STEPS)
    tasks = {}
    for patch_size, names in ((2, PS2_STUDENT_TASKS), (4, PS4_STUDENT_TASKS)):
        for name in names:
            task_name = name.replace("_ws16_ps1_", f"_ws16_ps{patch_size}_")
            tasks[f"{task_name}_proj128"] = replace(
                EMBEDDING_EVAL_TASKS[name],
                patch_size=patch_size,
                location_query_patch_size=1,
                eval_on_student_location_tokens=True,
                eval_student_dim=128,
                eval_interval=interval,
            )
    for name in LOCATION_TOKEN_TASKS:
        tasks[name] = replace(
            catalog[name],
            patch_size=LOCATION_TOKEN_TASK_PATCH_SIZE,
            location_query_patch_size=1,
            eval_interval=interval,
        )
    return tasks


def build_trainer_config(common: CommonComponents):
    """base.py's student evals plus the original run's extra tasks."""
    trainer_config = _v1_2_build_trainer_config(common)
    catalog = trainer_config.callbacks["downstream_evaluator"].tasks
    trainer_config = set_student_loop_evals(trainer_config, MODULE_PATH)
    tasks = dict(trainer_config.callbacks["downstream_evaluator"].tasks)
    tasks.update(_extra_loop_eval_tasks(catalog))
    trainer_config = route_loop_evals_through_beaker(trainer_config, MODULE_PATH, tasks)
    # The loop-eval jobs rebuild the train module from this recipe. Keep them
    # uncompiled, as every eval of these runs has been: evals never call
    # model_forward, and compiled blocks would only shift their scores by rounding.
    evaluator = trainer_config.callbacks["downstream_evaluator"]
    evaluator.beaker_eval_extra_overrides = [
        *(evaluator.beaker_eval_extra_overrides or []),
        "--train_module.compile_model=false",
        "--train_module.compile_model_forward=false",
    ]
    return trainer_config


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
