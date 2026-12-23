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

    python scripts/fast_recipe/eval_bins.py all|screen|screen2|screen2x   # one bin per line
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

# Bin set -> (tasks scored, fit of the 32-config mean) for score.py --configs.
SCREENS: dict[str, tuple[tuple[str, ...], tuple[float, float]]] = {
    "screen": (SCREEN_TASKS, SCREEN_FIT),
    "screen2": (SCREEN2_TASKS, SCREEN2_FIT),
}

assert len(FINAL_TASKS) == 32 and len(set(FINAL_TASKS)) == 32
assert set(SCREEN_TASKS) <= set(FINAL_TASKS)
assert set(SCREEN2_TASKS) <= set(FINAL_TASKS)

BIN_SETS = {
    "all": FINAL_BINS,
    "screen": SCREEN_BINS,
    "screen2": SCREEN2_BINS,
    "screen2x": SCREEN2X_BINS,
}


def bins(which: str) -> tuple[tuple[str, ...], ...]:
    """The jobs of a bin set: all (6 jobs), screen, screen2, screen2x (1 job each)."""
    if which not in BIN_SETS:
        raise ValueError(f"unknown bin set {which!r} ({'|'.join(BIN_SETS)})")
    return BIN_SETS[which]


if __name__ == "__main__":
    for b in bins(sys.argv[1] if len(sys.argv) > 1 else "all"):
        print(",".join(b))
