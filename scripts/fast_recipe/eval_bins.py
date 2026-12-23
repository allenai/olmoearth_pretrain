"""Task bins for the fast-recipe final evals and the screening eval (no heavy imports).

``FINAL_BINS`` is the 32-config final eval set the reference ``v13_speedup_full_stack10_b``
(W&B ``josiahs_v1_3_full_validation/ugufln9r``, step 667,200) was scored on, split into
the six one-GPU jobs ``final_stack10b_p0..p5`` ran (same split as
``/weka/dfive-default/josiah/v13d_handoff/final_bins.txt``). Each job takes 1.5-1.9 h on
one H100; embedding extraction is ~98% of it (patch size 1 and 4 take the same time,
so it is likely bound by reading the eval data, not by the model).

``SCREEN_BINS`` is one job whose mean tracks the 32-config mean (see
``/weka/dfive-default/josiah/fast_recipe/research/eval_pipeline.md``). It runs in about
35 min of eval time on the reference model.

    python scripts/fast_recipe/eval_bins.py all|one|pixel|screen   # one comma-separated bin per line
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
# predicted 32-config mean = SCREEN_FIT[0] + SCREEN_FIT[1] * screen mean (both x100).
# The reference: screen 79.42 -> predicted 65.52 (actual 65.61).
SCREEN_FIT: tuple[float, float] = (2.087, 0.7988)

assert len(FINAL_TASKS) == 32 and len(set(FINAL_TASKS)) == 32
assert set(SCREEN_TASKS) <= set(FINAL_TASKS)
assert len(PIXEL_TWIN_OF) == 12 and set(PIXEL_TWIN_OF.values()) <= set(FINAL_TASKS)


def bins(which: str) -> tuple[tuple[str, ...], ...]:
    """``all``: the 6 final bins; ``one``: all 32 in one; ``pixel``: PIXEL_BIN; ``screen``."""
    if which == "all":
        return FINAL_BINS
    if which == "one":
        return ONE_BIN
    if which == "pixel":
        return PIXEL_BIN
    if which == "screen":
        return SCREEN_BINS
    raise ValueError(f"unknown bin set {which!r} (all|one|pixel|screen)")


if __name__ == "__main__":
    for b in bins(sys.argv[1] if len(sys.argv) > 1 else "all"):
        print(",".join(b))
