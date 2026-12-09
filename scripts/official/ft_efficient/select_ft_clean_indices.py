r"""Keep-list of open-set H5 samples clean of the FT suite's val/test windows (run O).

Run O (``rc_pixsup_openset.py``) trains on the open-set label bank, which ingests many
public datasets, some of them the FT suite's evals or their sources. The FT suite
fine-tunes on each task's whole train split, so only the val/test windows must stay
out of pretraining. This script drops every open-set H5 sample whose footprint
intersects a val or test window of any FT suite task, purely spatially (no time
check, so it is conservative), and intersects the result with the existing AEF-clean
keep-list (``open_set_aef_clean_allsplits_<count>.npy``, from
``favyen/20260712-open-set:scripts/official/v1_3/open_set_aef_clean/
select_aef_clean_indices.py``), which O inherits from the earlier ``osm_aef_clean`` arm.

* An H5 sample is the ``--half_extent_m`` square around its
  ``latlon_distribution.npy`` center (open-set: 128 px at 10 m, centered, so 640 m).
* An eval window is its rslearn ``metadata.json`` bounds in its own UTM projection.
* A window counts as val/test when ANY of its split tags (``split``, ``eval_split``,
  ``olmoearth_evals_split``, ``source_split``) is val/valid/test (the tags disagree for
  some datasets, e.g. small_sentinel2_vessel_type; the union is the conservative
  choice).
* A sample collides when the two squares intersect, tested in the window's CRS.

Usage (weka mounted)::

    python scripts/official/ft_efficient/select_ft_clean_indices.py \
        --output /weka/dfive-default/agent/favyen/2026-12-05-favyen-ft-efficient-model/open_set/filters/open_set_ft_clean_1448494.npy
"""

import argparse
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

logger = logging.getLogger("select_ft_clean_indices")

OPEN_SET_H5_DIR = (
    "/weka/dfive-default/helios/dataset/open_set_dataset/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_1/"
    "cdl_landsat_open_set_open_set_change_boundary_open_set_regression_"
    "openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_worldcover_"
    "wri_canopy_height_map/1448494"
)
FILTERS_DIR = "/weka/dfive-default/helios/dataset/open_set_dataset/filters"
EVAL_DATASETS_ROOT = "/weka/dfive-default/olmoearth/eval_datasets"
# FT suite task key -> rslearn eval dataset holding its windows. nandi / kenya FT read
# ``*_fullwin`` copies of these windows (model.yaml crops removed); same geometry.
FT_SUITE_DATASETS = {
    "nandi": "nandi_crop_map",
    "vtype": "small_sentinel2_vessel_type",
    "pastisfg": "pastis_fine_grained",
    "wcfg": "worldcover_fine_grained",
    "kenya": "kenya_intercropping",
    "canada": "canada_crops_coarse_year_aligned",
    "pastis": "pastis_year_aligned",
    "solar": "solar_farm",
}
SPLIT_KEYS = ("split", "eval_split", "olmoearth_evals_split", "source_split")
HELDOUT = {"val", "valid", "validation", "test"}
EARTH_RADIUS_M = 6371000.0


def _read_window(path: str) -> dict:
    with open(os.path.join(path, "metadata.json")) as f:
        meta = json.load(f)
    projection = meta["projection"]
    x_res, y_res = projection["x_resolution"], projection["y_resolution"]
    assert abs(x_res) == abs(y_res), projection
    b0, b1, b2, b3 = meta["bounds"]
    options = meta.get("options") or {}
    tags = {str(options.get(k)).lower() for k in SPLIT_KEYS if options.get(k)}
    return dict(
        crs=projection["crs"],
        # Pixel bounds -> projection units (rslearn y_resolution is negative).
        cx=(b0 + b2) / 2 * x_res,
        cy=(b1 + b3) / 2 * y_res,
        half=max(b2 - b0, b3 - b1) / 2 * abs(x_res),
        heldout=bool(tags & HELDOUT),
        tags=",".join(sorted(tags)),
    )


def load_windows(task: str, dataset: str) -> pd.DataFrame:
    """Every window of one eval dataset, with its held-out (val/test) flag."""
    root = os.path.join(EVAL_DATASETS_ROOT, dataset, "windows")
    paths = [
        os.path.join(root, group, window)
        for group in sorted(os.listdir(root))
        for window in os.listdir(os.path.join(root, group))
    ]
    with ThreadPoolExecutor(64) as executor:
        df = pd.DataFrame(list(executor.map(_read_window, paths)))
    df["task"] = task
    df["dataset"] = dataset
    logger.info(
        f"{task} ({dataset}): {len(df)} windows, {int(df.heldout.sum())} val/test; "
        f"tags {df.tags.value_counts().to_dict()}"
    )
    return df


def _unit_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


def find_collisions(
    latlon: np.ndarray, windows: pd.DataFrame, half_extent_m: float
) -> pd.DataFrame:
    """(window_row, sample_idx) pairs whose square footprints intersect."""
    tree = cKDTree(_unit_xyz(latlon[:, 0], latlon[:, 1]))
    pairs = []
    for crs, group in windows.groupby("crs"):
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = to_ll.transform(group.cx.values, group.cy.values)
        # Chord radius covering both squares' corners, plus slack for projection skew.
        radius = (
            np.sqrt(2) * (half_extent_m + group.half.max()) + 100
        ) / EARTH_RADIUS_M
        candidates = tree.query_ball_point(_unit_xyz(lat, lon), radius)
        rows = np.repeat(group.index.values, [len(c) for c in candidates])
        if not len(rows):
            continue
        idx = np.concatenate([np.asarray(c, dtype=np.int64) for c in candidates])
        from_ll = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        sx, sy = from_ll.transform(latlon[idx, 1], latlon[idx, 0])
        lim = half_extent_m + windows.half.values[rows]
        hit = (np.abs(sx - windows.cx.values[rows]) < lim) & (
            np.abs(sy - windows.cy.values[rows]) < lim
        )
        pairs.append(pd.DataFrame({"window_row": rows[hit], "sample_idx": idx[hit]}))
    if not pairs:
        return pd.DataFrame(columns=["window_row", "sample_idx", "task"])
    out = pd.concat(pairs, ignore_index=True)
    out["task"] = windows.task.values[out.window_row]
    return out


def main() -> None:
    """Scan the H5 build and write the FT-clean (and AEF-clean) keep-list."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--h5_dir", default=OPEN_SET_H5_DIR)
    parser.add_argument("--half_extent_m", type=float, default=640.0)
    parser.add_argument(
        "--base_filter",
        default=None,
        help="keep-list to intersect with (default: the AEF-clean allsplits list)",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--report_only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    count = int(Path(args.h5_dir).name)
    latlon = np.load(os.path.join(args.h5_dir, "latlon_distribution.npy"))
    assert len(latlon) == count, (len(latlon), count)
    base_path = args.base_filter or os.path.join(
        FILTERS_DIR, f"open_set_aef_clean_allsplits_{count}.npy"
    )
    base = np.load(base_path).astype(np.int64)
    logger.info(f"base keep-list {base_path}: {len(base)} / {count}")

    windows = pd.concat(
        [load_windows(t, d) for t, d in FT_SUITE_DATASETS.items()], ignore_index=True
    )
    heldout = windows[windows.heldout].reset_index(drop=True)
    pairs = find_collisions(latlon, heldout, args.half_extent_m)
    colliding = np.unique(pairs.sample_idx.values.astype(np.int64))
    report = []
    for task in FT_SUITE_DATASETS:
        hits = pairs[pairs.task == task]
        samples = np.unique(hits.sample_idx.values.astype(np.int64))
        n_win = int((heldout.task == task).sum())
        report.append(
            dict(
                task=task,
                heldout_windows=n_win,
                windows_hit=int(hits.window_row.nunique()),
                samples_hit=len(samples),
                samples_hit_in_base=int(np.isin(samples, base).sum()),
            )
        )
    report_df = pd.DataFrame(report)
    keep = np.setdiff1d(base, colliding).astype(np.int64)
    logger.info(
        "per-task collisions (val/test windows only):\n" + report_df.to_string()
    )
    logger.info(
        f"all tasks: {len(colliding)} samples collide "
        f"({int(np.isin(colliding, base).sum())} of them in the base keep-list); "
        f"keep {len(keep)} / {len(base)} ({len(keep) / count:.2%} of the build)"
    )
    if not args.report_only:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        np.save(args.output, keep)
        report_df.to_csv(args.output.removesuffix(".npy") + "_report.csv", index=False)
        logger.info(f"wrote {args.output}")


if __name__ == "__main__":
    main()
