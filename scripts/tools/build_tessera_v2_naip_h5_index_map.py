"""Map naip_10 H5 sample index -> v1.3 H5 sample index (the TESSERA store's key).

The two osm_sampling H5 sets hold the same 284,707 tiles x 4 crops in a different tile
order. Tiles are matched by latlon_distribution.npy; crop k of a tile maps to crop k
(checked below on S2 pixels + timestamps).
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

A = "/weka/dfive-default/helios/dataset/osm_sampling/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_wri_canopy_height_map/1138828"
B = "/weka/dfive-default/helios/dataset/osm_sampling/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_landsat_naip_10_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map/1138828"
la = np.load(f"{A}/latlon_distribution.npy")
lb = np.load(f"{B}/latlon_distribution.npy")
n = len(la)
for latlon in (la, lb):
    assert (latlon.reshape(-1, 4, 2) == latlon.reshape(-1, 4, 2)[:, :1]).all()
ta = {x.tobytes(): i for i, x in enumerate(la[::4])}
assert len(ta) == n // 4
tile = np.array([ta[x.tobytes()] for x in lb[::4]])
assert len(np.unique(tile)) == n // 4
m = (tile[:, None] * 4 + np.arange(4)[None]).reshape(-1).astype(np.int64)
np.save(sys.argv[1], m)
idx = np.load(
    "/weka/dfive-default/helios/dataset/osm_recent/filters/osm_sampling_naip10_random_time_100k_sample_idx.npy"
)
store = np.load(
    "/weka/dfive-default/helios/dataset/osm_sampling/precomputed/tessera_v2_large_int8/1138828/idx.npy"
)
print(
    "filter samples with TESSERA via map:",
    np.isin(m[idx], store).mean(),
    "all:",
    np.isin(m, store).mean(),
)


def chk(i):
    """1 if sample i matches its mapped sample, 0 if not, 2 if a modality is absent in one."""
    a = h5py.File(f"{A}/sample_{m[i]}.h5")
    b = h5py.File(f"{B}/sample_{i}.h5")
    if not np.array_equal(a["timestamps"][:], b["timestamps"][:]):
        return 0
    for k in ("sentinel2_l2a", "sentinel1", "landsat"):
        if (k in a) != (k in b):
            return 2
        # sentinel1 (float dB) differs by rounding between the two conversions.
        if k in a and not (
            np.allclose(a[k][:], b[k][:], atol=1e-2)
            if k == "sentinel1"
            else np.array_equal(a[k][:], b[k][:])
        ):
            return 0
    return 1


pick = np.random.default_rng(0).choice(idx, 2000, replace=False)
with ThreadPoolExecutor(32) as ex:
    r = np.array(list(ex.map(chk, pick)))
print(
    "checked",
    len(r),
    "identical",
    (r == 1).sum(),
    "mismatch",
    (r == 0).sum(),
    "modality presence differs",
    (r == 2).sum(),
)
