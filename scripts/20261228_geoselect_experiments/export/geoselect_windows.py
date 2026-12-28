"""Create rslearn res_10 windows for a GeoSelect (or random-land) export manifest.

Grid: each manifest row is a 2,560 m window on the 320 m UTM pyramid grid of zone `zone`
(EPSG:326zz everywhere, including the southern hemisphere, so windows align exactly with the
embedding pyramid): x = col*2560, y_top = 9,502,720 - row*2560. The rslearn window uses
projection (EPSG:326zz, 10, -10), so its pixel row index is -y/10 and the 256 px window index is
export_row = row - 3712 (9,502,720 / 2,560 = 3,712); export_col = col.

Time: the window time range starts on June 30 of the manifest year, so the configs' monthly
layers (time_offset -180d .. +150d, duration 30d) cover Jan 1 .. Dec 27 of that calendar year,
matching the annual embeddings GeoSelect scored.

Window names carry no year (crs_res_col_row, as in osm_sampling), so a location that GeoSelect
picked in several years keeps only its best-ranked year.

Usage:
  python geoselect_windows.py --manifest .../export_manifest_geoselect.parquet --ds_path ROOT \
      --sample 500 --seed 20261204          # pilot: random sample of the deduplicated list
  python geoselect_windows.py ... --rank_start 0 --rank_end 284684   # production slice
"""

import argparse
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pandas as pd
from rasterio.crs import CRS
from rslearn.dataset import Dataset, Window
from rslearn.utils.geometry import Projection
from upath import UPath

ROW_OFFSET = 3712  # 9,502,720 m / 2,560 m
WINDOW_SIZE = 256
RES = 10
GROUP = "res_10"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--ds_path", required=True)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--rank_start", type=int, default=0)
    p.add_argument("--rank_end", type=int, default=-1)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--nparts", type=int, default=1)
    p.add_argument("--pass_idx", type=int, default=-1)
    p.add_argument(
        "--unranked_only",
        action="store_true",
        help="only rows with rank == -1 (window-years only in the 79k set)",
    )
    a = p.parse_args()

    m = pd.read_parquet(a.manifest).sort_values("rank")
    if (
        a.pass_idx >= 0
    ):  # extra-year manifest: each pass holds each location at most once
        m = m[m["pass"] == a.pass_idx]
        assert not m.duplicated(["zone", "row", "col"]).any()
    else:
        m = m.drop_duplicates(["zone", "row", "col"], keep="first")
    if (
        a.unranked_only
    ):  # 79k-only rows carry rank -1, which the rank-range filter drops
        m = m[m["rank"] == -1]
    if a.sample:
        m = m.sample(n=a.sample, random_state=a.seed)
    elif not a.unranked_only:
        end = a.rank_end if a.rank_end >= 0 else int(m["rank"].max()) + 1
        m = m[(m["rank"] >= a.rank_start) & (m["rank"] < end)]
    if (
        a.nparts > 1
    ):  # disjoint, stable split by window name (independent of manifest order)
        names = [
            f"EPSG:326{int(z):02d}_{RES}_{int(c)}_{int(r) - ROW_OFFSET}"
            for z, r, c in zip(m.zone, m.row, m.col)
        ]
        m = m[[zlib.crc32(n.encode()) % a.nparts == a.part for n in names]]
    print(f"creating {len(m):,} windows", flush=True)

    ds = Dataset(UPath(a.ds_path))

    def make(r) -> None:
        crs = f"EPSG:326{int(r.zone):02d}"
        col, row = int(r.col), int(r.row) - ROW_OFFSET
        start = datetime(int(r.year), 6, 30, tzinfo=UTC)
        Window(
            storage=ds.storage,
            group=GROUP,
            name=f"{crs}_{RES}_{col}_{row}",
            projection=Projection(CRS.from_string(crs), RES, -RES),
            bounds=(
                col * WINDOW_SIZE,
                row * WINDOW_SIZE,
                (col + 1) * WINDOW_SIZE,
                (row + 1) * WINDOW_SIZE,
            ),
            time_range=(start, start + timedelta(days=14)),
            options={
                "manifest_rank": int(r.rank),
                "year": int(r.year),
                "quadrant": int(r.quadrant),
                "cluster": int(r.cluster) if "cluster" in r._fields else -1,
            },
            data_factory=ds.window_data_storage_factory,
        ).save()

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(make, m.itertuples(index=False)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
