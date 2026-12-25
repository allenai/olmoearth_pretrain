"""Task bins for the fast-recipe final evals and the screening eval (no heavy imports).

``FINAL_BINS`` is the 32-config final eval set the reference ``v13_speedup_full_stack10_b``
(W&B ``josiahs_v1_3_full_validation/ugufln9r``, step 667,200) was scored on, split into
the six one-GPU jobs ``final_stack10b_p0..p5`` ran (same split as
``/weka/dfive-default/josiah/v13d_handoff/final_bins.txt``). Each job takes 1.5-1.9 h on
one H100; embedding extraction is ~98% of it (patch size 1 and 4 take the same time,
so it is likely bound by reading the eval data, not by the model).

``SCREEN_BINS`` is one job whose mean tracks the 32-config mean (see
``/weka/dfive-default/josiah/fast_recipe/research/eval_pipeline.md``). It runs in about
35 min of eval time on the reference model. ``SCREEN2_BINS`` swaps its catalog PASTIS for
year-aligned PASTIS (about 48 min), for models trained on small crops.

    python scripts/fast_recipe/eval_bins.py all|one|pixel|screen|screen2|screen2x|screen3|pastis|diag_teacher
"""

import sys

FINAL_BINS: tuple[tuple[str, ...], ...] = (
    (
        "us_trees_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "pastis_year_aligned_ws16_ps2_sentinel1_sentinel2_landsat_proj128",
        "descals_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
        "pastis",
        "ethiopia_crops_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
        "m-eurosat",
    ),
    (
        "pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_proj64",
        "pastis_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_proj128",
        "lcmap_lu_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "descals_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "ethiopia_crops_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
    ),
    (
        "glance_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
        "glance_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "canada_crops_coarse_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "descals_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
    ),
    (
        "pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_proj128",
        "lcmap_lu_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "canada_crops_fine_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "canada_crops_fine_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "ethiopia_crops_year_aligned_ws16_ps2_sentinel1_sentinel2_landsat_knn_proj128",
    ),
    (
        "us_trees_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "canada_crops_fine_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
        "canada_crops_coarse_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
        "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "africa_crop_mask_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
    ),
    (
        "us_trees_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
        "glance_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "lcmap_lu_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj64",
        "ethiopia_crops_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "africa_crop_mask_year_aligned_ws16_ps2_sentinel1_sentinel2_landsat_knn_proj128",
    ),
)
FINAL_TASKS: tuple[str, ...] = tuple(name for b in FINAL_BINS for name in b)
# All 32 in one job, in FINAL_BINS order: for models too cheap to need six GPUs (the
# untrained floors in floors/). On the reference model this would be about 10.6 h of
# embedding (bound by eval data loading, not the model): pair it with the launcher's
# EVAL_NUM_WORKERS to stay under a job's time limit.
ONE_BIN: tuple[tuple[str, ...], ...] = (FINAL_TASKS,)
# A per-pixel model (the raw/stats floors) gives a dataset's ps2 and ps4 proj128 configs
# exactly the embedding of its ps1 proj128 config (one location query per pixel either
# way), so those 12 repeat it: the kNN scores exactly, the PASTIS linear probe up to its
# shuffle RNG. PIXEL_BIN is the other 20, in FINAL_BINS order, for such models.
PIXEL_TWIN_OF: dict[str, str] = {
    c: c.replace("_ps2_", "_ps1_").replace("_ps4_", "_ps1_")
    for c in FINAL_TASKS
    if "_year_aligned_" in c and ("_ps2_" in c or "_ps4_" in c)
}
PIXEL_BIN: tuple[tuple[str, ...], ...] = (
    tuple(c for c in FINAL_TASKS if c not in PIXEL_TWIN_OF),
)

# One job: 35 min of eval time on the reference model (m-eurosat 16 s, PASTIS 856 s,
# Africa 282 s, Canada coarse 974 s) plus ~2 min of startup. Picked from the 35 complete
# 32-config results in W&B (14 final evals, the reference's and stack10_worldcover's
# in-loop evals at 80k-640k, the 15k/30k compile A/B): covers the d768 location tokens
# (EuroSAT kNN, PASTIS linear probe), the student at patch size 1 and at patch size 4
# with per-pixel queries, and leaves out Ethiopia (noise). Its mean, through SCREEN_FIT,
# predicts the 32-config mean with r = 0.991 and a leave-one-run-out RMSE of 0.42
# points over 55.9-66.3 (research note: eval_pipeline.md).
SCREEN_BINS: tuple[tuple[str, ...], ...] = (
    (
        "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "m-eurosat",
        "pastis",
    ),
)
SCREEN_TASKS: tuple[str, ...] = tuple(name for b in SCREEN_BINS for name in b)
# predicted 32-config mean = SCREEN_FIT[0] + SCREEN_FIT[1] * screen mean (both x100).
# The reference: screen 79.42 -> predicted 65.52 (actual 65.61).
SCREEN_FIT: tuple[float, float] = (2.087, 0.7988)

# ``screen`` with the catalog PASTIS (64x64 S2 tiles on the d768 location tokens) swapped
# for year-aligned PASTIS at ps4 on the student (16x16 windows). Catalog PASTIS is 1 of
# the 32 configs but 1/4 of ``screen``, and it penalizes models trained on small crops
# (a 32-px-crop ViT-B: 37.7-40.0 vs 45.2 for the same model trained on the full H5
# crops) while the kNN configs do not. One job: 48 min of eval time on the reference
# model (PASTIS year-aligned ps4 1,601 s; 51 min at the median over 14 final evals).
# Same 35 points: r = 0.991, leave-one-run-out RMSE 0.41 (0.40 on the 14 finals),
# worst residual -0.89 (final_fdt_s1clean_s1pct).
SCREEN2_BINS: tuple[tuple[str, ...], ...] = (
    (
        "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "m-eurosat",
        "pastis_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_proj128",
    ),
)
SCREEN2_TASKS: tuple[str, ...] = tuple(name for b in SCREEN2_BINS for name in b)
# The reference: screen2 79.30 -> predicted 65.66 (actual 65.61).
SCREEN2_FIT: tuple[float, float] = (3.521, 0.7836)
# screen2's configs that screen lacks (one ~27 min job): completes screen2 for a
# checkpoint that already has a screen run (score.py merges a prefix's runs).
SCREEN2X_BINS: tuple[tuple[str, ...], ...] = (
    tuple(name for name in SCREEN2_TASKS if name not in SCREEN_TASKS),
)
# screen2 plus catalog PASTIS (one job, ~1 h): the screen2 prediction of the 32-config
# mean, and the two PASTIS configs furthest apart (catalog 64x64 linear probe on the
# location tokens; year-aligned ps4 on the 128-d student) for the PASTIS pass bar.
SCREEN3_BINS: tuple[tuple[str, ...], ...] = ((*SCREEN2_TASKS, "pastis"),)
# All five PASTIS configs of the final set (one job).
PASTIS_BINS: tuple[tuple[str, ...], ...] = (
    tuple(name for name in FINAL_TASKS if name.startswith("pastis")),
)

# Diagnostic (not part of the 32): is the detached 128-d student a bottleneck? One job,
# module scripts/fast_recipe/diag_teacher_readout.py (lean ViT-S) or
# diag_teacher_readout_ref.py (base_final_evals, ViT-B): Africa ps1 and Canada coarse ps4
# under five readouts each (student[:128] with / without int8, teacher location tokens
# with / without int8, teacher PCA-128) and PASTIS year-aligned ps4 under three (student
# and teacher without int8, teacher PCA-128), each config embedded once (~1-1.5 h with
# 16 loader workers: three PASTIS probes).
_DIAG_CONFIGS = (
    (
        "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn",
        (
            "diag_student128_int8",
            "diag_student128_noq",
            "diag_teacher_int8",
            "diag_teacher_noq",
            "diag_teacher_pca128_noq",
        ),
    ),
    (
        "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn",
        (
            "diag_student128_int8",
            "diag_student128_noq",
            "diag_teacher_int8",
            "diag_teacher_noq",
            "diag_teacher_pca128_noq",
        ),
    ),
    (
        "pastis_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat",
        ("diag_student128_noq", "diag_teacher_noq", "diag_teacher_pca128_noq"),
    ),
)
DIAG_TEACHER_BINS: tuple[tuple[str, ...], ...] = (
    tuple(
        f"{stem}_{readout}" for stem, readouts in _DIAG_CONFIGS for readout in readouts
    ),
)
DIAG_TEACHER_TASKS: tuple[str, ...] = DIAG_TEACHER_BINS[0]

# Crop-gap diagnostic (module scripts/fast_recipe/diag_crop_gap.py, or diag_crop_gap_ref.py
# for base.py checkpoints): Canada coarse ps4 and PASTIS year-aligned ps4 / ps1 under the
# official configs, dumping embeddings, inputs and probe predictions (2 jobs).
CROP_GAP_BINS: tuple[tuple[str, ...], ...] = (
    (
        "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_cropgap",
        "pastis_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_cropgap",
    ),
    ("pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_cropgap",),
)
CROP_GAP_TASKS: tuple[str, ...] = CROP_GAP_BINS[0] + CROP_GAP_BINS[1]

# Bin set -> (tasks scored, fit of the 32-config mean) for score.py --configs.
SCREENS: dict[str, tuple[tuple[str, ...], tuple[float, float]]] = {
    "screen": (SCREEN_TASKS, SCREEN_FIT),
    "screen2": (SCREEN2_TASKS, SCREEN2_FIT),
}

assert len(FINAL_TASKS) == 32 and len(set(FINAL_TASKS)) == 32
assert set(SCREEN_TASKS) <= set(FINAL_TASKS)
assert set(SCREEN2_TASKS) <= set(FINAL_TASKS)
assert len(PIXEL_TWIN_OF) == 12 and set(PIXEL_TWIN_OF.values()) <= set(FINAL_TASKS)

BIN_SETS = {
    "all": FINAL_BINS,
    "one": ONE_BIN,
    "pixel": PIXEL_BIN,
    "screen": SCREEN_BINS,
    "screen2": SCREEN2_BINS,
    "screen3": SCREEN3_BINS,
    "pastis": PASTIS_BINS,
    "screen2x": SCREEN2X_BINS,
    "diag_teacher": DIAG_TEACHER_BINS,
    "crop_gap": CROP_GAP_BINS,
}


def bins(which: str) -> tuple[tuple[str, ...], ...]:
    """Jobs of a bin set: all (6 jobs); the others are one job each."""
    if which not in BIN_SETS:
        raise ValueError(f"unknown bin set {which!r} ({'|'.join(BIN_SETS)})")
    return BIN_SETS[which]


if __name__ == "__main__":
    for b in bins(sys.argv[1] if len(sys.argv) > 1 else "all"):
        print(",".join(b))
