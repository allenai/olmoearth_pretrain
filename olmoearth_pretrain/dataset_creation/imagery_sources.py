"""Planetary Computer Sentinel sources that tolerate invalid scene footprints.

A few Sentinel-1 RTC scenes on Planetary Computer carry a footprint polygon that
crosses itself. While matching scenes to a window, rslearn 0.1.5 intersects every
candidate footprint with the window (``safely_reproject_within_valid_area``), and
GEOS raises ``TopologyException`` on such a polygon. ``rslearn dataset prepare``
then fails for every window that scene overlaps, however often it is retried.

The classes here repair the footprint when a scene is read from the catalogue and
are otherwise rslearn's own; ``imagery_chips.py`` names them in the dataset
config. Only ``prepare`` and ``materialize`` instantiate them: reading a
materialized dataset does not.
"""

from __future__ import annotations

from typing import Any

import shapely
from rslearn.data_sources import planetary_computer
from rslearn.data_sources.stac import SourceItem
from rslearn.utils.geometry import STGeometry

POLYGON_TYPES = ("Polygon", "MultiPolygon")


def valid_footprint(shp: shapely.Geometry) -> shapely.Geometry:
    """Repair a scene footprint that is not a valid polygon.

    Args:
        shp: the footprint as read from the catalogue.

    Returns:
        the footprint itself when it is valid, else its valid polygonal part
        (``shapely.make_valid``, without the lines and points that can produce).
    """
    if shp.is_valid:
        return shp
    repaired = shapely.make_valid(shp)
    if repaired.geom_type in POLYGON_TYPES:
        return repaired
    polygons = [part for part in repaired.geoms if part.geom_type in POLYGON_TYPES]
    return shapely.unary_union(polygons)


def repair_item(item: SourceItem) -> SourceItem:
    """Give a scene a valid footprint, in place.

    Args:
        item: the scene as rslearn built it from the catalogue.

    Returns:
        the same item, with its footprint repaired when it was invalid.
    """
    geometry = item.geometry
    item.geometry = STGeometry(
        geometry.projection, valid_footprint(geometry.shp), geometry.time_range
    )
    return item


class Sentinel2(planetary_computer.Sentinel2):
    """rslearn's Planetary Computer Sentinel-2 L2A source, footprints repaired."""

    def _stac_item_to_item(self, stac_item: Any) -> SourceItem:
        """Build the rslearn item of a catalogue scene.

        Args:
            stac_item: the scene returned by the catalogue search.

        Returns:
            rslearn's item for it, with a valid footprint.
        """
        item = super()._stac_item_to_item(stac_item)
        return repair_item(item)


class Sentinel1(planetary_computer.Sentinel1):
    """rslearn's Planetary Computer Sentinel-1 RTC source, footprints repaired."""

    def _stac_item_to_item(self, stac_item: Any) -> SourceItem:
        """Build the rslearn item of a catalogue scene.

        Args:
            stac_item: the scene returned by the catalogue search.

        Returns:
            rslearn's item for it, with a valid footprint.
        """
        item = super()._stac_item_to_item(stac_item)
        return repair_item(item)
