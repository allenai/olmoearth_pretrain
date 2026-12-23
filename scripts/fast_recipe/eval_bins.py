"""Task bins for the fast-recipe final evals and the screening eval (no heavy imports).

``FINAL_BINS`` is the 32-config final eval set the reference ``v13_speedup_full_stack10_b``
(W&B ``josiahs_v1_3_full_validation/ugufln9r``, step 667,200) was scored on, split into
the six one-GPU jobs ``final_stack10b_p0..p5`` ran (same split as
``/weka/dfive-default/josiah/v13d_handoff/final_bins.txt``). Each job takes 1.5-1.9 h on
one H100; embedding extraction (data-bound) is ~98% of it.

``SCREEN_BINS`` is one job whose mean tracks the 32-config mean (see
``/weka/dfive-default/josiah/fast_recipe/research/eval_pipeline.md``). It runs in about
40 min of eval time on the reference model.

    python scripts/fast_recipe/eval_bins.py all|screen   # one comma-separated bin per line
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

# One job, ~40 min of eval time on the reference model (plus ~3 min of startup).
# Chosen from the 14 complete final evals in W&B (see the research note): its mean,
# mapped through SCREEN_FIT, predicts the 32-config mean.
SCREEN_BINS: tuple[tuple[str, ...], ...] = (
    (
        "pastis",
        "m-eurosat",
        "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "canada_crops_coarse_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "descals_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128",
        "lcmap_lu_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
    ),
)
SCREEN_TASKS: tuple[str, ...] = tuple(name for b in SCREEN_BINS for name in b)
# predicted 32-config mean = SCREEN_FIT[0] + SCREEN_FIT[1] * screen mean (both x100).
SCREEN_FIT: tuple[float, float] = (0.0, 1.0)

assert len(FINAL_TASKS) == 32 and len(set(FINAL_TASKS)) == 32
assert set(SCREEN_TASKS) <= set(FINAL_TASKS)


def bins(which: str) -> tuple[tuple[str, ...], ...]:
    """``all`` -> the six final-eval bins; ``screen`` -> the one screening bin."""
    if which == "all":
        return FINAL_BINS
    if which == "screen":
        return SCREEN_BINS
    raise ValueError(f"unknown bin set {which!r} (all|screen)")


if __name__ == "__main__":
    for b in bins(sys.argv[1] if len(sys.argv) > 1 else "all"):
        print(",".join(b))
