"""10 m imagery chips for the weather evals: window geometry, layers and writer.

The FLUXNET and USDM evals were built for the ERA5 encoder alone: one 0.1 deg
window holding a 448-day ERA5-Land series and a label point. To score them with
Sentinel-1 and Sentinel-2 as well, the same (location, anchor) samples are
written again as ``CHIP`` x ``CHIP`` px UTM windows at 10 m, with these layers:

* ``era5_daily``: the same ``(14, 448, 1, 1)`` series, pre-materialized and
  stored as one pixel covering the chip (``spatial_size`` [1, 1], like the
  ``era5d_448d_historical`` layer of the LFMC and DFMC datasets);
* ``label``: the same target point, at the chip centre;
* ``sentinel2`` / ``sentinel1``: ``MOSAICS`` per-period mosaics of
  ``PERIOD_DAYS`` days from Planetary Computer, filled afterwards by ``rslearn
  dataset prepare`` and ``rslearn dataset materialize``. The data sources and
  their options are those of the LFMC dataset that main's eval loader already
  reads; only the period length differs, and the source classes are the thin
  subclasses of ``imagery_sources.py``, which repair invalid scene footprints.

A window keeps a Sentinel layer as soon as ``MIN_MATCHES`` of its periods hold an
image, so its series can be shorter than ``MOSAICS``: towers above about 60 N
have no Sentinel-2 acquisition in midwinter, and requiring every period would
drop Sentinel-2 for their whole year. The mosaics are stored most recent first;
each one's acquisition time is in the window's ``items.json``.

The eval subset is drawn at its largest size and smaller ones are tagged inside
it (``n750``, ``n500`` for ``NESTED_SIZES``): the draws are round-robin, so the
first rows of a draw are themselves a balanced draw.

A window's time range is its imagery period ``[anchor - MOSAICS * PERIOD_DAYS,
anchor)``. The ERA5 series ends on the same day, so no input sees anything after
the anchor.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from rslearn.dataset import Dataset, Window
from rslearn.utils.feature import Feature
from rslearn.utils.geometry import WGS84_PROJECTION, Projection, STGeometry
from rslearn.utils.get_utm_ups_crs import get_utm_ups_projection
from rslearn.utils.raster_array import RasterArray, RasterMetadata
from rslearn.utils.raster_format import NumpyRasterFormat
from rslearn.utils.vector_format import GeojsonCoordinateMode, GeojsonVectorFormat
from shapely.geometry import Point
from upath import UPath

from .fluxnet.common import ERA5_LAYER, ERA5L_BANDS, LABEL_LAYER, NODATA, WINDOW_DAYS

CHIP = 32
RESOLUTION = 10.0
MOSAICS = 12
PERIOD_DAYS = 30
MIN_MATCHES = 1
# Windows per split of the eval subset, and the smaller subsets tagged inside it.
SPLIT_SIZE = 1000
NESTED_SIZES = (750, 500)
S2_LAYER = "sentinel2"
S1_LAYER = "sentinel1"
# rslearn's Planetary Computer sources, with invalid scene footprints repaired.
SOURCES = "olmoearth_pretrain.dataset_creation.imagery_sources"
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
S1_BANDS = ("vv", "vh")
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def sentinel_layer_configs(
    mosaics: int, period_days: int, min_matches: int
) -> dict[str, Any]:
    """Rslearn layer configs of the Sentinel-2 and Sentinel-1 mosaics.

    Args:
        mosaics: Mosaics per window.
        period_days: Length of one mosaic period (days).
        min_matches: Fewest periods with an image for a window to get the layer.

    Returns:
        ``{layer name: layer config}`` for both sensors.
    """
    query_config = {
        "space_mode": "PER_PERIOD_MOSAIC",
        "period_duration": f"{period_days}d",
        "max_matches": mosaics,
        "min_matches": min_matches,
    }
    sentinel2 = {
        "type": "raster",
        "band_sets": [{"bands": list(S2_BANDS), "dtype": "uint16"}],
        "data_source": {
            "class_path": f"{SOURCES}.Sentinel2",
            "ingest": False,
            "init_args": {"harmonize": True, "sort_by": "eo:cloud_cover"},
            "query_config": query_config,
        },
    }
    sentinel1 = {
        "type": "raster",
        "band_sets": [{"bands": list(S1_BANDS), "dtype": "float32"}],
        "data_source": {
            "class_path": f"{SOURCES}.Sentinel1",
            "ingest": False,
            "init_args": {
                "query": {
                    "sar:instrument_mode": {"eq": "IW"},
                    "sar:polarizations": {"eq": ["VV", "VH"]},
                },
            },
            "query_config": query_config,
        },
    }
    return {S2_LAYER: sentinel2, S1_LAYER: sentinel1}


def nested_size_tags(rank: int, scale: int = 1) -> dict[str, str]:
    """Tags of the smaller eval subsets a window belongs to.

    Args:
        rank: Position of the window in its round-robin draw (0 = first).
        scale: Number of equal draws a split is made of (1, or the number of
            classes when each class is drawn separately).

    Returns:
        ``{"n<size>": "1"}`` for every nested size whose draw holds the window.
    """
    return {f"n{size}": "1" for size in NESTED_SIZES if rank < size // scale}


def dataset_config(mosaics: int, period_days: int, min_matches: int) -> dict[str, Any]:
    """Rslearn ``config.json`` of an imagery-chip dataset.

    Args:
        mosaics: Sentinel mosaics per window.
        period_days: Length of one mosaic period (days).
        min_matches: Fewest periods with an image for a window to get a layer.

    Returns:
        The config dict: pre-materialized ERA5 and label layers, plus the two
        Sentinel layers with their data sources.
    """
    era5_band_set = {
        "bands": list(ERA5L_BANDS),
        "dtype": "float32",
        "nodata_value": NODATA,
        "format": {"class_path": "rslearn.utils.raster_format.NumpyRasterFormat"},
        "spatial_size": [1, 1],
    }
    layers: dict[str, Any] = {
        ERA5_LAYER: {"type": "raster", "band_sets": [era5_band_set]},
        LABEL_LAYER: {"type": "vector"},
    }
    layers.update(sentinel_layer_configs(mosaics, period_days, min_matches))
    return {"layers": layers}


def chip_geometry(
    lon: float, lat: float, chip: int
) -> tuple[Projection, tuple[int, int, int, int]]:
    """UTM projection and pixel bounds of a chip centred on a point.

    Args:
        lon: Longitude of the centre (deg).
        lat: Latitude of the centre (deg).
        chip: Chip side (pixels at 10 m).

    Returns:
        ``(projection, (x0, y0, x1, y1))`` with the point in the centre pixel.
    """
    projection = get_utm_ups_projection(lon, lat, RESOLUTION, -RESOLUTION)
    centre = STGeometry(WGS84_PROJECTION, Point(lon, lat), None).to_projection(
        projection
    )
    x, y = int(np.floor(centre.shp.x)), int(np.floor(centre.shp.y))
    half = chip // 2
    return projection, (x - half, y - half, x - half + chip, y - half + chip)


class ChipWriter:
    """Writes imagery-chip windows with their ERA5 series and label point."""

    def __init__(self, ds_path: str, chip: int, imagery_days: int) -> None:
        """Open the dataset and set up the formats.

        Args:
            ds_path: rslearn dataset root (its ``config.json`` must exist).
            chip: Chip side (pixels at 10 m).
            imagery_days: Length of the imagery period before the anchor (days).
        """
        self.dataset = Dataset(UPath(ds_path))
        self.chip = chip
        self.imagery_days = imagery_days
        self.era5_band_set = self.dataset.layers[ERA5_LAYER].band_sets[0]
        self.raster_format = NumpyRasterFormat()
        self.vector_format = GeojsonVectorFormat(
            coordinate_mode=GeojsonCoordinateMode.WGS84
        )

    def write(
        self,
        group: str,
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
            group: Window group.
            name: Window name.
            lon: Longitude of the chip centre and of the label point (deg).
            lat: Latitude of the chip centre and of the label point (deg).
            anchor: Anchor date (days since 1970-01-01); every input ends there.
            block: ``(448, 14)`` ERA5 rows ending the day before the anchor.
            targets: Label properties.
            options: Window tags.
        """
        end = EPOCH + timedelta(days=int(anchor))
        projection, bounds = chip_geometry(lon, lat, self.chip)
        window = Window(
            storage=self.dataset.storage,
            group=group,
            name=name,
            projection=projection,
            bounds=bounds,
            time_range=(end - timedelta(days=self.imagery_days), end),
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
        # One pixel covering the chip, placed as rslearn itself places a
        # spatial_size [1, 1] layer when it materializes one.
        era5_projection, era5_bounds = (
            self.era5_band_set.get_final_projection_and_bounds(projection, bounds)
        )
        self.raster_format.encode_raster(
            window.get_raster_dir(ERA5_LAYER, list(ERA5L_BANDS)),
            era5_projection,
            era5_bounds,
            raster,
        )
        window.mark_layer_completed(ERA5_LAYER)
        feature = Feature(
            STGeometry(WGS84_PROJECTION, Point(lon, lat), (era5_start, end)), targets
        )
        self.vector_format.encode_vector(window.get_layer_dir(LABEL_LAYER), [feature])
        window.mark_layer_completed(LABEL_LAYER)
