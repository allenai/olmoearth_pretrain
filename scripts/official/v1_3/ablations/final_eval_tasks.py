"""The 32-task final eval set the PR #695 reference run was scored with.

The v1.3 RC recipe that ``base.py`` replaced (``rc_ld1_pixtgt_offset_pix512.py``,
removed in efa9e8e52) carried 14 evals beyond ``base.py``'s 18 student tasks: the d128
student at patch sizes 2 and 4, and m-eurosat and PASTIS on the d768 location tokens at
patch size 4, all at one location query per pixel. The reference run
``v13_speedup_full_stack10_b`` was scored on all 32 at step 667200 (W&B
``josiahs_v1_3_full_validation``, group ``final_evals``). ``add_final_eval_tasks``
builds the 14 the same way that recipe did, so an ablation's final evals line up.
"""

from dataclasses import replace

from base import STUDENT_LOOP_EVAL_INTERVAL_STEPS
from olmo_core.train.common import Duration
from olmo_core.train.config import TrainerConfig
from v1_2.base import build_trainer_config as _v1_2_build_trainer_config

from olmoearth_pretrain.internal.all_evals import EMBEDDING_EVAL_TASKS
from olmoearth_pretrain.internal.experiment import CommonComponents

# Student tasks scored at coarser encoder patch sizes, one location query per pixel.
# Names are the patch-size-1 tasks in EMBEDDING_EVAL_TASKS.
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
# Catalog tasks scored on the d768 location tokens.
LOCATION_TOKEN_TASKS = ("m-eurosat", "pastis")
LOCATION_TOKEN_TASK_PATCH_SIZE = 4


def extra_final_eval_tasks(catalog: dict) -> dict:
    """The 14 tasks beyond base.py's 18, all at one location query per pixel."""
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


def add_final_eval_tasks(
    trainer_config: TrainerConfig, common: CommonComponents, module_path: str
) -> TrainerConfig:
    """Add the 14 extra tasks to a base.py-style trainer's 18 student tasks."""
    catalog = _v1_2_build_trainer_config(common).callbacks["downstream_evaluator"].tasks
    evaluator = trainer_config.callbacks["downstream_evaluator"]
    evaluator.tasks = {**evaluator.tasks, **extra_final_eval_tasks(catalog)}
    evaluator.beaker_eval_module_path = module_path
    return trainer_config
