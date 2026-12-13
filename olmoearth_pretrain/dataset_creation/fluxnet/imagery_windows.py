"""FLUXNET eval with imagery: the eval samples again as 10 m windows on the tower.

The ``eval`` group of the FLUXNET dataset holds one 0.1 deg window per (tower,
anchor) with the ERA5 series alone, and 39 % of its anchors pre-date 2017, when
Sentinel imagery is missing or sparse. This script draws a new eval subset from
the anchors on or after ``--first-anchor`` (same towers, same tower splits,
spread evenly over towers) and writes each sample as a ``WINDOW_PX`` x
``WINDOW_PX`` px rslearn window at 10 m centred on the tower, with:

* ``era5_daily``: the ``(14, 448, 1, 1)`` ERA5 series, stored as one pixel
  covering the window (``spatial_size`` [1, 1]), copied from the tables the
  ERA5-only dataset was built from, so both datasets give the same weather;
* ``label``: the target point, at the window centre, with the same targets;
* ``sentinel2`` / ``sentinel1``: empty here; ``fetch_imagery.sh`` fills them
  with rslearn (``prepare`` then ``materialize``), as configured in
  ``imagery_dataset.json``: up to 12 mosaics of 30 days from Planetary
  Computer, most recent first, kept as soon as one period holds an image.

A window's time range is its imagery period (``max_matches`` x
``period_duration`` of the Sentinel layers, before the anchor). The ERA5 series
ends on the same day, so no input sees anything after the anchor.

Only anchors with relative GPP and the three flux targets are kept, so every
window serves the headline task (``rgpp``, one value per window). The draw is
round-robin over towers, so its first rows are a tower-balanced draw too: the
smaller subsets ``NESTED_SIZES`` are tagged inside it (``n750``, ``n500``).

Outputs under ``--out``: ``config.json`` (a copy of ``imagery_dataset.json``),
the ``eval`` windows, ``meta/windows_eval.parquet`` and
``meta/label_stats.json``. A fixed subset can be replayed with ``--keys`` (a
``windows_eval.parquet`` of an earlier run).

Usage::

    python -m olmoearth_pretrain.dataset_creation.fluxnet.imagery_windows --out DIR
    bash olmoearth_pretrain/dataset_creation/fluxnet/fetch_imagery.sh prepare DIR
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rslearn.dataset import Dataset, Window
from rslearn.utils.feature import Feature
from rslearn.utils.geometry import WGS84_PROJECTION, Projection, STGeometry
from rslearn.utils.get_utm_ups_crs import get_utm_ups_projection
from rslearn.utils.raster_array import RasterArray, RasterMetadata
from rslearn.utils.raster_format import NumpyRasterFormat
from rslearn.utils.vector_format import GeojsonCoordinateMode, GeojsonVectorFormat
from shapely.geometry import Point
from upath import UPath

from .common import (
    DEFAULT_ROOT,
    ERA5_LAYER,
    ERA5L_BANDS,
    LABEL_LAYER,
    NODATA,
    WINDOW_DAYS,
)
from .write_windows import EVAL_REQUIRED, TARGETS, balanced_subset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATASET_CONFIG = Path(__file__).with_name("imagery_dataset.json")
GROUP = "eval"
WINDOW_PX = 32
RESOLUTION = 10.0
# Windows per split, and the smaller subsets tagged inside the draw.
SPLIT_SIZE = 1000
NESTED_SIZES = (750, 500)
HEADLINE_TARGET = "rgpp"
FIRST_ANCHOR = "2017-01-01"
PRESENCE_TAGS = {"gpp_anom": "has_anom", "le": "has_le", "rgpp": "has_rgpp"}
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def select_eval(
    candidates: pd.DataFrame,
    first_anchor: int,
    quotas: dict[str, int],
    seed: int,
    keys: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The eval subset: per split, anchors in the Sentinel era spread over towers.

    Args:
        candidates: ``meta/candidates.parquet`` of the FLUXNET dataset.
        first_anchor: Earliest anchor kept (days since 1970-01-01).
        quotas: Windows per split.
        seed: Sampling seed.
        keys: ``site_id, anchor, draw_rank`` of a fixed subset; when given, it
            replaces the seeded selection.

    Returns:
        The selected candidate rows, with their position in the draw
        (``draw_rank``, per split).
    """
    if keys is not None:
        rows = candidates.merge(
            keys[["site_id", "anchor", "draw_rank"]], on=["site_id", "anchor"]
        )
        if len(rows) != len(keys):
            raise ValueError(f"{len(keys) - len(rows)} keys are not candidates")
        return rows
    required = [*EVAL_REQUIRED, HEADLINE_TARGET]
    eligible = candidates[
        candidates[required].notna().all(axis=1)
        & (candidates["anchor"] >= first_anchor)
    ]
    parts = []
    for split, n in quotas.items():
        pool = eligible[eligible["split"] == split]
        if len(pool) < n:
            logger.warning("%s: %d candidates < %d wanted", split, len(pool), n)
        part = balanced_subset(pool, n, seed)
        parts.append(part.assign(draw_rank=np.arange(len(part))))
    return pd.concat(parts, ignore_index=True)


def window_geometry(lon: float, lat: float) -> tuple[Projection, tuple[int, ...]]:
    """UTM projection and pixel bounds of a window centred on a point.

    Args:
        lon: Longitude of the centre (deg).
        lat: Latitude of the centre (deg).

    Returns:
        ``(projection, (x0, y0, x1, y1))`` with the point in the centre pixel.
    """
    projection = get_utm_ups_projection(lon, lat, RESOLUTION, -RESOLUTION)
    centre = STGeometry(WGS84_PROJECTION, Point(lon, lat), None)
    centre = centre.to_projection(projection)
    x0 = int(np.floor(centre.shp.x)) - WINDOW_PX // 2
    y0 = int(np.floor(centre.shp.y)) - WINDOW_PX // 2
    return projection, (x0, y0, x0 + WINDOW_PX, y0 + WINDOW_PX)


def write_window(
    dataset: Dataset,
    name: str,
    lon: float,
    lat: float,
    anchor: int,
    block: np.ndarray,
    targets: dict[str, Any],
    options: dict[str, Any],
) -> None:
    """Save one window with its ERA5 series and label point.

    Args:
        dataset: The imagery dataset.
        name: Window name.
        lon: Longitude of the window centre and of the label point (deg).
        lat: Latitude of the window centre and of the label point (deg).
        anchor: Anchor date (days since 1970-01-01); every input ends there.
        block: ``(448, 14)`` ERA5 rows ending the day before the anchor.
        targets: Label properties.
        options: Window options.
    """
    query = dataset.layers["sentinel2"].data_source.query_config
    end = EPOCH + timedelta(days=int(anchor))
    projection, bounds = window_geometry(lon, lat)
    window = Window(
        storage=dataset.storage,
        group=GROUP,
        name=name,
        projection=projection,
        bounds=bounds,
        time_range=(end - query.max_matches * query.period_duration, end),
        options=options,
    )
    window.save()
    era5_start = end - timedelta(days=WINDOW_DAYS)
    raster = RasterArray(
        array=np.ascontiguousarray(block.T)[:, :, None, None].astype(np.float32),
        timestamps=[
            (era5_start + timedelta(days=k), era5_start + timedelta(days=k + 1))
            for k in range(WINDOW_DAYS)
        ],
        metadata=RasterMetadata(nodata_value=NODATA),
    )
    # One pixel covering the window, placed as rslearn places a spatial_size
    # [1, 1] layer when it materializes one.
    band_set = dataset.layers[ERA5_LAYER].band_sets[0]
    era5_projection, era5_bounds = band_set.get_final_projection_and_bounds(
        projection, bounds
    )
    NumpyRasterFormat().encode_raster(
        window.get_raster_dir(ERA5_LAYER, list(ERA5L_BANDS)),
        era5_projection,
        era5_bounds,
        raster,
    )
    window.mark_layer_completed(ERA5_LAYER)
    point = STGeometry(WGS84_PROJECTION, Point(lon, lat), (era5_start, end))
    GeojsonVectorFormat(coordinate_mode=GeojsonCoordinateMode.WGS84).encode_vector(
        window.get_layer_dir(LABEL_LAYER), [Feature(point, targets)]
    )
    window.mark_layer_completed(LABEL_LAYER)


def write_site(job: tuple[dict[str, Any], list[dict[str, Any]], str, str]) -> int:
    """Worker: write every selected window of one tower.

    Args:
        job: ``(site row, candidate rows, source meta dir, dataset path)``.

    Returns:
        Windows written.
    """
    site, rows, meta_dir, ds_path = job
    series = np.load(Path(meta_dir) / "era5" / f"{site['site_id']}.npy")
    dataset = Dataset(UPath(ds_path))
    for row in rows:
        end = EPOCH + timedelta(days=int(row["anchor"]))
        targets = {t: float(row[t]) for t in TARGETS if np.isfinite(row[t])}
        options: dict[str, Any] = dict(
            split=row["split"], site_id=row["site_id"], igbp=str(site["igbp"]),
            region=row["region"], hub=row["hub"], site_group=str(row["site_group"]),
            anchor_date=end.strftime("%Y-%m-%d"), **targets,
        )  # fmt: skip
        for size in NESTED_SIZES:
            if row["draw_rank"] < size:
                options[f"n{size}"] = "1"
        # Same presence tags as the ERA5-only dataset, so its task configs apply.
        for target, tag in PRESENCE_TAGS.items():
            if target in targets:
                options[tag] = "1"
        t0 = int(row["t0"])
        write_window(
            dataset,
            f"{row['site_id']}_{end:%Y%m%d}",
            float(site["lon"]),
            float(site["lat"]),
            int(row["anchor"]),
            series[t0 : t0 + WINDOW_DAYS],
            targets,
            options,
        )
    return len(rows)


def write_all(
    out: Path,
    source_meta: Path,
    selected: pd.DataFrame,
    sites: pd.DataFrame,
    workers: int,
) -> None:
    """Write the dataset config, the windows and their summary tables.

    Args:
        out: Root of the new dataset.
        source_meta: ``meta`` dir of the ERA5-only FLUXNET dataset.
        selected: Rows from :func:`select_eval`.
        sites: Site table (coordinates).
        workers: Processes.
    """
    (out / "meta").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DATASET_CONFIG, out / "config.json")
    bands = Dataset(UPath(out)).layers[ERA5_LAYER].band_sets[0].bands
    if list(bands) != list(ERA5L_BANDS):
        raise ValueError(f"{DATASET_CONFIG.name}: ERA5 bands {bands} != series order")
    site_rows = sites.set_index("site_id").to_dict("index")
    jobs = [
        (dict(site_rows[site_id], site_id=site_id), part.to_dict("records"),
         str(source_meta), str(out))
        for site_id, part in selected.groupby("site_id")
    ]  # fmt: skip
    written = 0
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for k, n in enumerate(pool.imap_unordered(write_site, jobs), start=1):
            written += n
            if k % 100 == 0:
                logger.info("[%d/%d towers] %d windows", k, len(jobs), written)
    selected.to_parquet(out / "meta" / "windows_eval.parquet")
    stats = {
        split: {
            "windows": len(part), "sites": int(part["site_id"].nunique()),
            **{t: dict(n=int(part[t].notna().sum()), mean=float(part[t].mean()),
                       std=float(part[t].std())) for t in TARGETS},
        }
        for split, part in selected.groupby("split")
    }  # fmt: skip
    (out / "meta" / "label_stats.json").write_text(json.dumps(stats, indent=2))
    logger.info(
        "%d windows written to %s\n%s", written, out, json.dumps(stats, indent=2)
    )


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="ERA5-only dataset root")
    ap.add_argument("--out", required=True, help="root of the new imagery dataset")
    ap.add_argument("--first-anchor", default=FIRST_ANCHOR, help="earliest anchor date")
    ap.add_argument("--n-train", type=int, default=SPLIT_SIZE)
    ap.add_argument("--n-val", type=int, default=SPLIT_SIZE)
    ap.add_argument("--n-test", type=int, default=SPLIT_SIZE)
    ap.add_argument("--keys", default=None, help="table fixing the subset")
    ap.add_argument(
        "--limit", type=int, default=0, help="pilot: only this many windows"
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    source_meta = Path(args.root) / "meta"
    candidates = pd.read_parquet(source_meta / "candidates.parquet")
    sites = pd.read_parquet(source_meta / "sites_split.parquet")
    first = (datetime.fromisoformat(args.first_anchor).replace(tzinfo=UTC) - EPOCH).days
    quotas = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    keys = pd.read_parquet(args.keys) if args.keys else None
    selected = select_eval(candidates, first, quotas, args.seed, keys)
    if args.limit:
        selected = selected.sample(args.limit, random_state=args.seed)
    write_all(
        Path(args.out),
        source_meta,
        selected.reset_index(drop=True),
        sites,
        args.workers,
    )


if __name__ == "__main__":
    main()
