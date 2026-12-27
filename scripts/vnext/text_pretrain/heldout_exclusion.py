"""Family-B training data without the held-out-datasets eval (piper-text-work session, familyb/heldout_exclusion).

The held-out datasets (heldout_datasets/eval in the session folder): yemen_crops, quebec_wetlands, flanders_crops,
so2sat_lcz, norway_nin, mapbiomas, plus hls_burn_scars and flanders_cover_crop (92,422 samples). Filter files
(filter_idx_file, sample indices to keep) drop, per H5 window:

1. samples whose source dataset is a held-out dataset under any name (bank slugs mapbiomas_brasil_annual_lulc and
   olmoearth_hls_burn_scars; GEA datasets mapbiomas, quebec-wetlands, norway-nin);
2. windows whose footprint comes within 1 km of any held-out sample (centre within 1 km + the window's
   half-diagonal: 1,905 m for the 128 px bank windows, 2,005 m for the pretraining subtiles, whose centres are
   derived from the 256 px tile centre, 1,445 m for the 63 px GEA windows);
3. crop-register samples (EuroCrops / WorldCereal / LUCAS names) inside the Flanders region polygon.

One bank file serves Piper's three bank H5 sets (same window order: mix/h5/103112 is the first 103,112 windows,
the labels-bank and nobench 697,317 sets share every index). The pretraining-window file also covers the OSM label
store (osm_labels.py) and the caption stores, which are indexed by those windows.
"""

from olmoearth_pretrain.data.concat import OlmoEarthConcatDatasetConfig
from olmoearth_pretrain.data.dataset import OlmoEarthDatasetConfig

_W = "/weka/dfive-default/agent/favyen/2026-12-23-favyen-piper-text-work"
HELDX_DIR = f"{_W}/familyb/heldout_exclusion"

BANK_FILTER = f"{HELDX_DIR}/bank_697317_heldx.npy"
PRETRAIN_FILTER = f"{HELDX_DIR}/pretrain_1138828_heldx.npy"
GEA_FILTER_TEXT_HELDX = f"{HELDX_DIR}/gea_788573_idx_text_usable_heldout_excluded.npy"
GEA_FILTER_TEXT_PUBLIC_HELDX = (
    f"{HELDX_DIR}/gea_788573_idx_text_usable_public_heldout_excluded.npy"
)
# Cumulative versions that also drop the frozen final test set (heldout_datasets/final: swisscrop25,
# abares_tree_crops, grid3_settlements, dk_protected_nature; report_final.json). Only models trained with these are
# clean on the final set.
FINAL_SUFFIX = "_final"

_PIPER = "/weka/dfive-default/agent/piperbots"
BANK_H5PY_DIRS = (
    f"{_PIPER}/2026-11-04-piperw-text-pretrain/mix/h5/103112",
    f"{_PIPER}/2026-11-17-piperw-text-labels-bank/h5/697317",
    f"{_PIPER}/2026-12-16-piperw-labels-bank-nobench/h5/697317",
)
PRETRAIN_H5PY_DIR = (
    "/weka/dfive-default/helios/dataset/osm_sampling/h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_"
    "wri_canopy_height_map/1138828"
)
GEA_H5PY_DIR = f"{_W}/familyb/gea_labels/h5/788573"
# The GEA build's own filters and their held-out-excluded versions (= the filter minus the rule above).
GEA_FILTERS = {
    f"{GEA_H5PY_DIR}/idx_text_usable.npy": GEA_FILTER_TEXT_HELDX,
    f"{GEA_H5PY_DIR}/idx_text_usable_public.npy": GEA_FILTER_TEXT_PUBLIC_HELDX,
}


def _final(path: str) -> str:
    return path.removesuffix(".npy") + f"{FINAL_SUFFIX}.npy"


def heldout_filter(dataset: OlmoEarthDatasetConfig, final: bool = False) -> str:
    """The filter file that makes ``dataset`` clean of the held-out datasets (its existing filter AND the rule).

    With ``final``, the cumulative filter that also excludes the frozen final test set.
    """
    path = _heldout_filter(dataset)
    return _final(path) if final else path


def _heldout_filter(dataset: OlmoEarthDatasetConfig) -> str:
    h5 = dataset.h5py_dir.rstrip("/")
    current = dataset.filter_idx_file
    if h5 == GEA_H5PY_DIR:
        if current not in GEA_FILTERS:
            raise ValueError(
                f"GEA dataset with filter {current}: no held-out-excluded version (have {list(GEA_FILTERS)})"
            )
        return GEA_FILTERS[current]
    if h5 in BANK_H5PY_DIRS or h5 == PRETRAIN_H5PY_DIR:
        if current is not None:
            raise ValueError(
                f"{h5} already has filter_idx_file={current}; intersect it with the held-out filter first"
            )
        return BANK_FILTER if h5 in BANK_H5PY_DIRS else PRETRAIN_FILTER
    raise ValueError(f"No held-out exclusion filter for {h5}")


def with_heldout_exclusion(
    config: OlmoEarthConcatDatasetConfig | OlmoEarthDatasetConfig,
    final: bool = False,
) -> OlmoEarthConcatDatasetConfig | OlmoEarthDatasetConfig:
    """Every dataset reads only samples clean of the held-out datasets (and the final set if ``final``)."""
    datasets = (
        config.dataset_configs
        if isinstance(config, OlmoEarthConcatDatasetConfig)
        else [config]
    )
    for dataset in datasets:
        dataset.filter_idx_file = heldout_filter(dataset, final=final)
    return config
