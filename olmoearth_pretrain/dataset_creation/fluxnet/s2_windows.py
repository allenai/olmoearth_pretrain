"""Sentinel-2 archive for the OlmoEarth probe: one rslearn window per site-year.

Every Planetary Computer S2 L2A acquisition day over a ``CHIP`` x ``CHIP`` px
(10 m, UTM) chip centred on the tower, for every calendar year that the 360-day
look-back of a 2016+ anchor touches. Probe inputs (12 anchor-aligned 30-day slots,
the latest clear scene, ...) are assembled from this archive afterwards, so the
temporal window is a probe-time choice and Planetary Computer is read once.

Layers (identical matching: one item group per acquisition day, chronological):

* ``sentinel2_l2a``: the 12 OlmoEarth S2 bands, uint16, harmonized, bilinear;
* ``scl``: the L2A scene classification, nearest-neighbour, for clear-sky picks.

Windows are spread over ``--groups`` groups (``g00``, ``g01``, ...) so separate
CPU jobs can each materialize one group (file window storage, disjoint dirs).

Usage::

    python -m olmoearth_pretrain.dataset_creation.fluxnet.s2_windows --out DIR [--smoke 20]
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from rslearn.dataset import Dataset, Window
from rslearn.utils.geometry import WGS84_PROJECTION, STGeometry
from rslearn.utils.get_utm_ups_crs import get_utm_ups_projection
from shapely.geometry import Point
from upath import UPath

from .common import DEFAULT_ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

S2_LAYER = "sentinel2_l2a"
SCL_LAYER = "scl"
# OlmoEarth's S2 L2A band order (olmoearth_pretrain/data/constants.py).
S2_BANDS = (
    "B02",
    "B03",
    "B04",
    "B08",
    "B05",
    "B06",
    "B07",
    "B8A",
    "B11",
    "B12",
    "B01",
    "B09",
)
CHIP = 128
FIRST_ANCHOR = datetime(2016, 1, 1, tzinfo=UTC)
FIRST_YEAR = 2015  # Planetary Computer's L2A collection starts 2015-06-27
LOOKBACK_DAYS = 360  # 12 x 30-day slots
MAX_TILE_CLOUD = 90  # skip tiles that are almost fully cloudy
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Always in the smoke set: the report's two worked examples.
SMOKE_KEEP = ("DE-Hai_2019", "US-SRM_2019")


def dataset_config() -> dict:
    """Rslearn ``config.json``: both layers read Planetary Computer per acquisition day."""

    def layer(bands: list[str], resampling: str) -> dict:
        return {
            "type": "raster",
            "band_sets": [
                {
                    "bands": bands,
                    "dtype": "uint16",
                    "format": {
                        "class_path": "rslearn.utils.raster_format.NumpyRasterFormat"
                    },
                }
            ],
            "resampling_method": resampling,
            "data_source": {
                "class_path": "rslearn.data_sources.planetary_computer.Sentinel2",
                "ingest": False,
                "init_args": {
                    "harmonize": True,
                    "query": {"eo:cloud_cover": {"lt": MAX_TILE_CLOUD}},
                    "sort_by": "eo:cloud_cover",
                    "timeout": "0:0:30",
                },
                "query_config": {
                    "space_mode": "MOSAIC",
                    "period_duration": "1d",
                    "max_matches": 366,
                    "min_matches": 0,
                    "per_period_mosaic_reverse_time_order": False,
                },
            },
        }

    return {
        "layers": {
            S2_LAYER: layer(list(S2_BANDS), "bilinear"),
            SCL_LAYER: layer(["SCL"], "nearest"),
        }
    }


def site_years(windows: pd.DataFrame) -> pd.DataFrame:
    """Calendar years each site needs: those overlapping ``[anchor - 360, anchor)`` of a 2016+ anchor.

    Args:
        windows: ``windows_all`` table (``anchor`` in days since 1970-01-01).

    Returns:
        One row per (``site_id``, ``year``), plus the site's number of 2016+ anchors.
    """
    first = (FIRST_ANCHOR - EPOCH).days
    w = windows[windows["anchor"] >= first]
    start = pd.to_datetime(w["anchor"] - LOOKBACK_DAYS, unit="D").dt.year
    end = pd.to_datetime(w["anchor"] - 1, unit="D").dt.year
    rows = {
        (site, year)
        for site, y0, y1 in zip(w["site_id"], start, end)
        for year in range(max(y0, FIRST_YEAR), y1 + 1)
    }
    out = pd.DataFrame(sorted(rows), columns=["site_id", "year"])
    return out.merge(
        w.groupby("site_id").size().rename("n_anchors").reset_index(), on="site_id"
    )


def write(out: Path, years: pd.DataFrame, sites: pd.DataFrame, groups: int) -> None:
    """Write ``config.json`` and one window per site-year.

    Args:
        out: Dataset root.
        years: Output of :func:`site_years`.
        sites: ``sites_split`` indexed by ``site_id``.
        groups: Number of window groups.
    """
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataset_config(), indent=2))
    storage = Dataset(UPath(out)).storage
    half = CHIP // 2
    for i, (site_id, year) in enumerate(zip(years["site_id"], years["year"])):
        site = sites.loc[site_id]
        proj = get_utm_ups_projection(site["lon"], site["lat"], 10, -10)
        centre = STGeometry(
            WGS84_PROJECTION, Point(site["lon"], site["lat"]), None
        ).to_projection(proj)
        x, y = int(np.floor(centre.shp.x)), int(np.floor(centre.shp.y))
        Window(
            storage=storage, group=f"g{i % groups:02d}", name=f"{site_id}_{year}", projection=proj,
            bounds=(x - half, y - half, x + half, y + half),
            time_range=(datetime(year, 1, 1, tzinfo=UTC), datetime(year + 1, 1, 1, tzinfo=UTC)),
            options=dict(site_id=site_id, year=str(year), split=site["split"], igbp=str(site["igbp"]),
                         region=site["region"], lat=float(site["lat"]), lon=float(site["lon"])),
        ).save()  # fmt: skip


def main() -> None:
    """Write one Sentinel-2 archive window per FLUXNET site-year."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", required=True, help="S2 dataset root")
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="only this many site-years (random, seeded)",
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    meta = Path(a.root) / "meta"
    years = site_years(
        pd.read_parquet(meta / "windows_all.parquet", columns=["site_id", "anchor"])
    )
    sites = pd.read_parquet(meta / "sites_split.parquet").set_index("site_id")
    logger.info("%d site-years at %d sites", len(years), years["site_id"].nunique())
    if a.smoke:
        names = years["site_id"] + "_" + years["year"].astype(str)
        keep = names.isin(SMOKE_KEEP)
        rest = years[~keep].sample(a.smoke - int(keep.sum()), random_state=a.seed)
        years = pd.concat([years[keep], rest]).sort_values(["site_id", "year"])
        a.groups = 1
    years = years.sort_values(["site_id", "year"]).reset_index(drop=True)
    write(Path(a.out), years, sites, a.groups)
    logger.info("wrote %d windows in %d groups to %s", len(years), a.groups, a.out)


if __name__ == "__main__":
    main()
