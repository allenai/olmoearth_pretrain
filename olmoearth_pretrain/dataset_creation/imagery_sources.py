"""Planetary Computer Sentinel sources for large fetches from a shared address.

Subclasses of rslearn's Sentinel-2 and Sentinel-1 sources that differ in two
ways; ``imagery_chips.py`` names them in the dataset config. Only ``prepare``
and ``materialize`` instantiate them: reading a materialized dataset does not.

Invalid footprints. A few Sentinel-1 RTC scenes carry a footprint polygon that
crosses itself. While matching scenes to a window, rslearn 0.1.5 intersects every
candidate footprint with the window (``safely_reproject_within_valid_area``), and
GEOS raises ``TopologyException`` on such a polygon. ``rslearn dataset prepare``
then fails for every window that scene overlaps, however often it is retried.
The footprint is repaired when the scene is read from the catalogue.

Shared access tokens. Reading a scene needs a SAS token per storage container.
The Planetary Computer client keeps its tokens per process, and the endpoint
that issues them allows few requests per outgoing address, which all of AI2's
clusters share. Eight materialize jobs of 64 workers asked for about a thousand
tokens at once: the endpoint answered 429 ("try again in 35 seconds") to them
and to every other AI2 job, and most workers sat in the client's retry loop.
Here the workers of a job share one token per container through a file: a
worker that needs a token takes a lock, re-reads the file and only then asks
the endpoint, so a job sends one request per container every 35 minutes.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import shapely
from planetary_computer import sas
from rslearn.data_sources import planetary_computer
from rslearn.data_sources.stac import SourceItem
from rslearn.utils.geometry import STGeometry

logger = logging.getLogger(__name__)

POLYGON_TYPES = ("Polygon", "MultiPolygon")
# Folder of the token files shared by the processes of one job; a job-local
# temporary folder unless this variable names another one.
TOKEN_DIR_ENV = "IMAGERY_SAS_TOKEN_DIR"
# A shared token is renewed once it has less than this left. Tokens last 45
# minutes; the client renews its own below 60 s, which this must stay above.
MIN_TOKEN_TTL_S = 600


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


def read_token(path: Path) -> sas.SASToken | None:
    """Read a shared token file.

    Args:
        path: the token file.

    Returns:
        the token, or None when the file is missing or unreadable.
    """
    try:
        return sas.SASToken(**json.loads(path.read_text()))
    except (OSError, ValueError):
        return None


def write_token(path: Path, token: sas.SASToken) -> None:
    """Write a shared token file in one step, so no reader sees half of it.

    Args:
        path: the token file.
        token: the token to store.
    """
    payload = {"msft:expiry": token.expiry.isoformat(), "token": token.token}
    scratch = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    scratch.write_text(json.dumps(payload))
    os.replace(scratch, path)


def use_shared_token(url: str) -> None:
    """Make the client sign an asset URL with the job's shared SAS token.

    Puts a token for the URL's storage container in the client's own cache, so
    that the ``planetary_computer.sign`` call that follows sends no request. The
    token comes from the job's token file; it is fetched from the endpoint,
    under a lock, only when that file has none with ``MIN_TOKEN_TTL_S`` left.

    Args:
        url: unsigned URL of a scene asset.
    """
    parsed = urlparse(url)
    if not parsed.netloc.endswith(sas.BLOB_STORAGE_DOMAIN):
        return
    account = parsed.netloc.split(".")[0]
    container = parsed.path.split("/")[1]
    key = f"{sas.Settings.get().sas_url}/{account}/{container}"
    cached = sas.TOKEN_CACHE.get(key)
    if cached is not None and cached.ttl() >= MIN_TOKEN_TTL_S:
        return

    default_dir = Path(tempfile.gettempdir()) / "imagery_sas_tokens"
    folder = Path(os.environ.get(TOKEN_DIR_ENV) or default_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{account}_{container}.json"
    with open(folder / f"{account}_{container}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        token = read_token(path)
        if token is None or token.ttl() < MIN_TOKEN_TTL_S:
            sas.TOKEN_CACHE.pop(key, None)
            token = sas.get_token(account, container)
            write_token(path, token)
            logger.info("Fetched a SAS token for %s/%s", account, container)
        sas.TOKEN_CACHE[key] = token


class Sentinel2(planetary_computer.Sentinel2):
    """rslearn's Sentinel-2 L2A source: footprints repaired, tokens shared."""

    def _stac_item_to_item(self, stac_item: Any) -> SourceItem:
        """Build the rslearn item of a catalogue scene.

        Args:
            stac_item: the scene returned by the catalogue search.

        Returns:
            rslearn's item for it, with a valid footprint.
        """
        item = super()._stac_item_to_item(stac_item)
        return repair_item(item)

    def get_asset_url(self, item: SourceItem, asset_key: str) -> str:
        """Get the signed URL of one asset of a scene.

        Args:
            item: the scene.
            asset_key: which asset.

        Returns:
            the URL, signed with the job's shared token.
        """
        use_shared_token(item.asset_urls[asset_key])
        return super().get_asset_url(item, asset_key)

    def _get_product_xml(self, item: SourceItem) -> ET.Element:
        """Fetch the product metadata of a scene, which harmonization reads.

        Args:
            item: the scene.

        Returns:
            the parsed product metadata.
        """
        use_shared_token(item.asset_urls["product-metadata"])
        return super()._get_product_xml(item)


class Sentinel1(planetary_computer.Sentinel1):
    """rslearn's Sentinel-1 RTC source: footprints repaired, tokens shared."""

    def _stac_item_to_item(self, stac_item: Any) -> SourceItem:
        """Build the rslearn item of a catalogue scene.

        Args:
            stac_item: the scene returned by the catalogue search.

        Returns:
            rslearn's item for it, with a valid footprint.
        """
        item = super()._stac_item_to_item(stac_item)
        return repair_item(item)

    def get_asset_url(self, item: SourceItem, asset_key: str) -> str:
        """Get the signed URL of one asset of a scene.

        Args:
            item: the scene.
            asset_key: which asset.

        Returns:
            the URL, signed with the job's shared token.
        """
        use_shared_token(item.asset_urls[asset_key])
        return super().get_asset_url(item, asset_key)
