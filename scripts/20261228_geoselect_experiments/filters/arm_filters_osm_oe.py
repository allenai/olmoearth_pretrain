"""osm_oe: OlmoEarth selection minus window-years already in the current pool. Per-arm filter files over all GeoSelect h5 folders.

Each h5 sample's window is identified by (window-centre lat/lon, year): lat/lon from latlon_distribution.npy,
year from the sample's timestamps. Selection parquets give (lat, lon, year) per window-year. A window-year is
kept once (first folder that holds it). Writes OUT/{arm}/{group}.npy (sample indices, all 4 quadrants).
"""

import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

G = "/weka/dfive-default/gabrielt/geoselect"
OUT = f"{G}/arm_filters"
SUB = "h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_wri_canopy_height_map"
dirs = []
for g in sorted(os.listdir(f"{G}/olmoearth")):
    if g.startswith(("pilot", "joint", "tes")):
        continue
    ds = glob.glob(f"{G}/olmoearth/{g}/{SUB}/[0-9]*")
    if ds:
        dirs.append((g, ds[0]))
print("folders", len(dirs), [g for g, _ in dirs], flush=True)
CUR = "/weka/dfive-default/helios/dataset/osm_sampling/h5py_data_w_missing_timesteps_zstd_3_128_x_4/cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_worldpop_wri_canopy_height_map/1138828"
sel = {
    k: pd.read_parquet(f"{G}/{p}")[["lat", "lon", "year"]]
    for k, p in {
        "oe": "global/geoselect_windows.parquet",
        "tes": "tessera_select/tessera_b284684/geoselect_windows.parquet",
        "joint": "tessera_select/joint_b284684/geoselect_windows.parquet",
    }.items()
}
ARMS = {"osm_oe": ["oe"]}


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6371.0


def year_of(path):
    with h5py.File(path) as f:
        t = f["timestamps"][()]
    y = t[:, 2]
    y = y[y > 0]
    return int(np.bincount(y).argmax()) if len(y) else -1


# per folder: window keys
win = {}
for g, d in dirs:
    n = int(d.rsplit("/", 1)[1])
    ll = np.load(f"{d}/latlon_distribution.npy")
    w = np.arange(n // 4)
    with ThreadPoolExecutor(64) as ex:
        yrs = np.array(list(ex.map(lambda i: year_of(f"{d}/sample_{4 * i}.h5"), w)))
    win[g] = (d, n, ll[4 * w], yrs)
    print(
        f"{g}: {n} samples, {len(w)} windows, years {np.unique(yrs, return_counts=True)}",
        flush=True,
    )
# current pool windows (lat, lon, year), to drop from the selection
n = 1138828
ll = np.load(f"{CUR}/latlon_distribution.npy")
w = np.arange(n // 4)
with ThreadPoolExecutor(64) as ex:
    cy = np.array(list(ex.map(lambda i: year_of(f"{CUR}/sample_{4 * i}.h5"), w)))
cll = ll[4 * w]
print(
    f"current pool: {len(w)} windows, years {np.unique(cy, return_counts=True)}",
    flush=True,
)
ctree = cKDTree(xyz(cll[:, 0], cll[:, 1]))
os.makedirs(OUT, exist_ok=True)
summary = {}
for arm, srcs in ARMS.items():
    s = (
        pd.concat([sel[k] for k in srcs])
        .drop_duplicates(["lat", "lon", "year"])
        .reset_index(drop=True)
    )
    dist, idx = ctree.query(
        xyz(s.lat.values, s.lon.values), k=16, distance_upper_bound=0.3
    )
    incur = np.array(
        [
            any((not np.isinf(d)) and cy[i] == y for d, i in zip(dist[j], idx[j]))
            for j, y in enumerate(s.year.values)
        ]
    )
    print(
        f"{arm}: {incur.sum()} of {len(s)} selection window-years already in the current pool; dropped",
        flush=True,
    )
    s = s[~incur].reset_index(drop=True)
    tree = cKDTree(xyz(s.lat.values, s.lon.values))
    syear = s.year.values
    found = np.zeros(len(s), bool)
    os.makedirs(f"{OUT}/{arm}", exist_ok=True)
    per = {}
    for g, (d, n, ll, yrs) in win.items():
        dist, idx = tree.query(xyz(ll[:, 0], ll[:, 1]), k=8, distance_upper_bound=0.3)
        keep = []
        for wi in range(len(yrs)):
            for dd, ii in zip(dist[wi], idx[wi]):
                if np.isinf(dd):
                    break
                if syear[ii] == yrs[wi] and not found[ii]:
                    found[ii] = True
                    keep.append(wi)
                    break
        keep = np.array(keep, dtype=np.int64)
        idxs = (
            (4 * keep[:, None] + np.arange(4)).ravel()
            if len(keep)
            else np.zeros(0, np.int64)
        )
        np.save(f"{OUT}/{arm}/{g}.npy", idxs)
        per[g] = int(len(keep))
    summary[arm] = {
        "selection_window_years": int(len(s)),
        "found": int(found.sum()),
        "per_folder_windows": per,
    }
    print(arm, summary[arm], flush=True)
json.dump(summary, open(f"{OUT}/summary_osm_oe.json", "w"), indent=1)
print("ARM_FILTERS_DONE")
