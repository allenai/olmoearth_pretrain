#!/usr/bin/env python3
r"""Build OpenStreetMap land-use side layers (EUROLU) for fast-recipe compact crop sets (CPU).

For every row of a compact crop set (``fr_c32``, ``fr_c64``, ``fr_c32x2``), rasterize
OSM land-use polygons onto the row's stored window (10 m, the set's ``crop_px``) and
write a side directory next to the sets (never inside them)::

    <out>/osm_landuse.npy  (N, crop, crop, 1, 2) uint8   bit flags, row-aligned
    <out>/valid.npy        (N,) bool                     rows the loss may use
    <out>/stats.npz        per-row bit fractions, France / PASTIS / tile flags
    <out>/meta.json        parent build_id, bit table, snapshot, masks, checks

Bit table (``BITS``; channel 0 the land-use classes, channel 1 the extras):

====  ===  ==============  =================================================================
chan  bit  name            OSM tags
====  ===  ==============  =================================================================
0     0    vineyard        ``landuse=vineyard``
0     1    orchard         ``landuse=orchard``, not olive, row centre ``|lat| >= 30``
0     2    olive           ``landuse=orchard`` whose crop/trees/produce/plant mentions olive
0     3    greenhouse      ``landuse=greenhouse_horticulture`` or ``building=greenhouse``
0     4    plant_nursery   ``landuse=plant_nursery``
0     5    allotments      ``landuse=allotments``
0     6    farmland        ``landuse=farmland``
0     7    meadow          ``landuse=meadow``
1     0    mapped          any area with a ``landuse``, ``natural`` or ``leisure`` tag (minus
                           the overlay tags of ``OVERLAY_TAGS``), or any class above
1     1    plantation      ``landuse=orchard``, not olive, row centre ``|lat| < 30``
1     2    farmland_crop   ``landuse=farmland`` with a ``crop`` (or trees/produce/plant) tag
====  ===  ==============  =================================================================

Sub-types come from ``crop``, then ``trees``, ``produce``, ``plant`` (the first present),
as ``research/eurolu_data/scripts/extract_landuse.py`` read them; the tag logic is that
script's (a ``landuse`` class wins over ``building=greenhouse``).

Geometry: row ``r`` of a set is H5 sample ``s = index/source_index[r]`` of the #705 set;
``--grid`` (``research/eurolu_data/h5_sample_grid.npz``) gives its UTM grid tile
``(epsg, col, row)`` and 128 px subtile ``sub``, so the window's top-left pixel is
``x0 = col*256 + (sub%2)*128 + crop_hw[r,1]``, ``y0 = row*256 + (sub//2)*128 +
crop_hw[r,0]`` (10 m pixels of the zone, pixel row = -northing / 10) and the window
spans ``crop`` pixels from there. Polygons are clipped (in lon/lat, to the window's
bounding box plus a margin), projected to the zone and burned with pixel-centre sampling
(rasterio ``all_touched=False``). ``research/eurolu_feasibility.md`` section 2.5 confirmed
this window convention against the stored OSM building band; ``--align-tiles`` repeats
that check for the rows of these tiles (the stored ``openstreetmap_raster`` building band
vs OSM buildings burned the way the original raster was made, 2.5 m then every 4th
pixel) and records it in ``meta.json``.

Validity (``valid.npy``): False if the window centre is within 5 km of France (Natural
Earth 10m admin-0 ``FRA``, overseas departments included), if the window overlaps one of
the four PASTIS Sentinel-2 tiles (T30UXV, T31TFJ, T31TFM, T32ULU; their full 109.8 km
footprints), or if the 2x2-degree PBF tile holding the window centre is missing or
failed to parse. The layer itself is written for every row.

Source: the full-tag 2x2-degree PBF tiles the #705 OSM raster's rslearn config names
(``--pbf-dir``, cut from the 2025-05-09 Geofabrik extracts), read once: each worker
parses one tile with pyosmium (areas assembled for the ``landuse``, ``natural``,
``leisure`` and ``building`` keys; tiles with duplicated object IDs, from merged country
extracts, are sorted and de-duplicated into a local temporary PBF first) and burns its
polygons onto every row of every set whose window touches the tile; the main process
ORs the tiles' results.

Runs outside the repo venv (needs ``osmium`` >= 4, ``shapely`` >= 2, ``rasterio``,
``pyproj``, ``geopandas``, ``numpy``; e.g. a throwaway ``uv venv``), and imports nothing
from the repo. Refuses an output directory that exists and is not empty, checks the
parent's index against its ``meta.json`` row count and records its ``build_id`` (the
lean loader refuses a side layer whose ``parent_build_id`` differs from its set's).

Usage::

    build_osm_landuse.py --set fr_c32=<parent dir>:<out dir> [--set ...] \
        --grid h5_sample_grid.npz --naturalearth ne_10m_admin_0_countries.shp \
        [--pbf-dir <dir>] [--procs 32] [--align-tiles osm_10_44,osm_-122_36]
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from multiprocessing import Pool
from typing import Any

import numpy as np

PBF_DIR = (
    "/weka/dfive-default/helios/dataset_creation/osm_sampling/source_data/"
    "openstreetmap_2x2deg"
)
FORMAT_VERSION = 1
LAYER = "osm_landuse"

# (name, channel, bit, description), in head order for channel 0.
BITS: list[tuple[str, int, int, str]] = [
    ("vineyard", 0, 0, "landuse=vineyard"),
    ("orchard", 0, 1, "landuse=orchard, not olive, window centre |lat| >= 30"),
    ("olive", 0, 2, "landuse=orchard whose crop/trees/produce/plant mentions olive"),
    ("greenhouse", 0, 3, "landuse=greenhouse_horticulture or building=greenhouse"),
    ("plant_nursery", 0, 4, "landuse=plant_nursery"),
    ("allotments", 0, 5, "landuse=allotments"),
    ("farmland", 0, 6, "landuse=farmland"),
    ("meadow", 0, 7, "landuse=meadow"),
    (
        "mapped",
        1,
        0,
        "any landuse=*, natural=* or leisure=* area (minus OVERLAY_TAGS) or any class",
    ),
    ("plantation", 1, 1, "landuse=orchard, not olive, window centre |lat| < 30"),
    ("farmland_crop", 1, 2, "landuse=farmland with a crop/trees/produce/plant tag"),
]
BIT_INDEX = {name: i for i, (name, _, _, _) in enumerate(BITS)}
# Land-use classes of extract_landuse.py (polygon class codes below).
LANDUSE_CLASSES = (
    "vineyard",
    "orchard",
    "greenhouse_horticulture",
    "plant_nursery",
    "allotments",
    "farmland",
    "meadow",
)
# Tags that mark an overlay (a designation or a landform), not what covers the ground:
# they do not make a pixel "mapped".
OVERLAY_TAGS = {
    "leisure": {"nature_reserve"},
    "landuse": {"conservation"},
    "natural": {
        "peninsula",
        "valley",
        "mountain_range",
        "ridge",
        "cape",
        "isthmus",
        "plateau",
        "massif",
        "hill",
        "landform",
        "arch",
    },
}
# Polygon kinds burned per row: a channel-0/1 bit name, or one of these.
MAPPED = "mapped"
BUILDING = "building"  # only kept on --align-tiles
OLIVE_WORDS = ("olive",)
TEMPERATE_LAT = 30.0
# PASTIS Sentinel-2 tiles: (EPSG, min easting, min northing); 109.8 km squares.
PASTIS_TILES = {
    "T30UXV": (32630, 600000.0, 5390200.0),
    "T31TFJ": (32631, 600000.0, 4790200.0),
    "T31TFM": (32631, 600000.0, 5090200.0),
    "T32ULU": (32632, 300000.0, 5290200.0),
}
S2_TILE_M = 109800.0
FRANCE_BUFFER_KM = 5.0
# Margin (degrees) around a window's lon/lat bounding box for clipping and tile lookup.
MARGIN_DEG = 2e-3
# Stored openstreetmap_raster band of OSM buildings (Modality.OPENSTREETMAP_RASTER).
BUILDING_BAND = 4
ALIGN_ROWS_PER_TILE = 300


# --------------------------------------------------------------------------- geometry


def tile_of(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """``osm_<lon0>_<lat0>`` key (``lon0 * 1000 + lat0``) of the 2x2-degree tile."""
    lon0 = (np.floor(lon / 2) * 2).astype(np.int64)
    lat0 = (np.floor(lat / 2) * 2).astype(np.int64)
    return lon0 * 1000 + lat0


def tile_name(key: int) -> str:
    """``osm_<lon0>_<lat0>`` of a :func:`tile_of` key."""
    lon0 = int(np.floor(key / 1000))
    lat0 = key - lon0 * 1000
    if lat0 > 500:  # negative latitudes wrap into the next thousand
        lon0 += 1
        lat0 -= 1000
    return f"osm_{lon0}_{lat0}"


def row_windows(set_dir: str, grid: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per row: EPSG, window top-left pixel (x0, y0), centre and corners in lon/lat."""
    from pyproj import Transformer

    meta = json.load(open(os.path.join(set_dir, "meta.json")))
    crop = int(meta["crop_px"])
    si = np.load(os.path.join(set_dir, "index", "source_index.npy")).astype(np.int64)
    hw = np.load(os.path.join(set_dir, "index", "crop_hw.npy")).astype(np.int64)
    if len(si) != int(meta["num_rows"]):
        raise ValueError(
            f"{set_dir}: {len(si)} index rows, meta says {meta['num_rows']}"
        )
    epsg = grid["epsg"][si].astype(np.int64)
    sub = grid["sub"][si].astype(np.int64)
    x0 = grid["col"][si].astype(np.int64) * 256 + (sub % 2) * 128 + hw[:, 1]
    y0 = grid["row"][si].astype(np.int64) * 256 + (sub // 2) * 128 + hw[:, 0]
    n = len(si)
    corners_lon = np.zeros((n, 4))
    corners_lat = np.zeros((n, 4))
    lon = np.zeros(n)
    lat = np.zeros(n)
    for e in np.unique(epsg):
        m = epsg == e
        tr = Transformer.from_crs(f"EPSG:{e}", "EPSG:4326", always_xy=True)
        lo, la = tr.transform((x0[m] + crop / 2) * 10.0, -(y0[m] + crop / 2) * 10.0)
        lon[m], lat[m] = lo, la
        for k, (dx, dy) in enumerate(((0, 0), (crop, 0), (0, crop), (crop, crop))):
            lo, la = tr.transform((x0[m] + dx) * 10.0, -(y0[m] + dy) * 10.0)
            corners_lon[m, k], corners_lat[m, k] = lo, la
    # The window centre lies inside the H5 sample's 2.56 km tile (stored latlon = its
    # centre): at most ~1.8 km away.
    stored = np.load(os.path.join(set_dir, "index", "latlon.npy")).astype(np.float64)
    off = np.hypot(stored[:, 0] - lat, (stored[:, 1] - lon) * np.cos(np.radians(lat)))
    if float(off.max()) > 0.025:
        raise ValueError(
            f"{set_dir}: a window centre is {off.max():.4f} deg from its stored latlon"
        )
    return dict(
        crop=np.int64(crop),
        epsg=epsg,
        x0=x0,
        y0=y0,
        lon=lon,
        lat=lat,
        bbox=np.stack(
            [
                corners_lon.min(1) - MARGIN_DEG,
                corners_lat.min(1) - MARGIN_DEG,
                corners_lon.max(1) + MARGIN_DEG,
                corners_lat.max(1) + MARGIN_DEG,
            ],
            axis=1,
        ),
        corners_lon=corners_lon,
        corners_lat=corners_lat,
        max_centre_offset_deg=np.float64(off.max()),
    )


def buffer_ground_km(geom: Any, km: float) -> Any:
    """A lon/lat (EPSG:4326) geometry grown by ``km`` of ground distance.

    Each polygon part is buffered in its own azimuthal-equidistant projection centred
    on it (distances from the centre are true, and within ~0.2% across metropolitan
    France), then the parts are unioned back in EPSG:4326. An equal-area projection
    (EPSG:8857, used before) stretches distance by its local scale: ~1.07-1.12 along
    the parallels at 47-51 N, so a "10 km" buffer reached only ~9 km east-west.
    """
    import shapely
    from pyproj import CRS, Transformer
    from shapely.ops import transform

    parts = list(getattr(geom, "geoms", [geom]))
    grown = []
    for part in parts:
        c = part.centroid
        aeqd = CRS.from_proj4(
            f"+proj=aeqd +lat_0={c.y} +lon_0={c.x} +datum=WGS84 +units=m +no_defs"
        )
        fwd = Transformer.from_crs("EPSG:4326", aeqd, always_xy=True).transform
        back = Transformer.from_crs(aeqd, "EPSG:4326", always_xy=True).transform
        grown.append(transform(back, transform(fwd, part).buffer(km * 1000.0)))
    return shapely.union_all(grown)


def france_buffer(shp: str, km: float) -> Any:
    """France (Natural Earth ADM0_A3 FRA, overseas departments incl.) grown by ``km``."""
    import geopandas as gpd

    ne = gpd.read_file(shp)[["ADM0_A3", "geometry"]]
    fra = ne[ne.ADM0_A3 == "FRA"].to_crs("EPSG:4326").geometry.union_all()
    return buffer_ground_km(fra, km)


def france_mask(
    lon: np.ndarray, lat: np.ndarray, shp: str, km: float = FRANCE_BUFFER_KM
) -> np.ndarray:
    """Window centre within ``km`` (ground distance) of France (:func:`france_buffer`)."""
    import shapely

    buffered = france_buffer(shp, km)
    shapely.prepare(buffered)
    return shapely.contains_xy(buffered, lon, lat)


def pastis_mask(win: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, int]]:
    """Windows that overlap a PASTIS S2 tile footprint (exact, in the tile's zone)."""
    import shapely
    from pyproj import Transformer

    out = np.zeros(len(win["lon"]), dtype=bool)
    counts = {}
    for name, (epsg, x, y) in PASTIS_TILES.items():
        to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        ex = np.array([x, x + S2_TILE_M, x, x + S2_TILE_M])
        ey = np.array([y, y, y + S2_TILE_M, y + S2_TILE_M])
        lo, la = to_ll.transform(ex, ey)
        near = (
            (win["lon"] > min(lo) - 0.1)
            & (win["lon"] < max(lo) + 0.1)
            & (win["lat"] > min(la) - 0.1)
            & (win["lat"] < max(la) + 0.1)
        )
        idx = np.flatnonzero(near)
        hit = np.zeros(len(idx), dtype=bool)
        if len(idx):
            to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
            cx, cy = to_utm.transform(
                win["corners_lon"][idx].ravel(), win["corners_lat"][idx].ravel()
            )
            cx, cy = cx.reshape(-1, 4), cy.reshape(-1, 4)
            # Corner order (0,0), (crop,0), (0,crop), (crop,crop) -> a ring.
            rings = np.stack([cx[:, [0, 1, 3, 2]], cy[:, [0, 1, 3, 2]]], axis=-1)
            polys = shapely.polygons(rings)
            box = shapely.box(x, y, x + S2_TILE_M, y + S2_TILE_M)
            hit = shapely.intersects(polys, box)
        out[idx[hit]] = True
        counts[name] = int(hit.sum())
    return out, counts


# --------------------------------------------------------------------------- polygons


def classify(tags: Any) -> tuple[str | None, str, bool]:
    """``(class, subtype, mapped)`` of an area's tags (class None: not a class)."""
    lu = tags.get("landuse")
    sub = (
        tags.get("crop")
        or tags.get("trees")
        or tags.get("produce")
        or tags.get("plant")
    ) or ""
    cls = None
    if lu in LANDUSE_CLASSES:
        cls = lu
    elif tags.get("building") == "greenhouse":
        cls = "greenhouse_building"
    mapped = cls is not None
    if not mapped:
        for key in ("landuse", "natural", "leisure"):
            value = tags.get(key)
            if value is not None and value not in OVERLAY_TAGS.get(key, ()):
                mapped = True
                break
    return cls, sub[:40], mapped


def parse_tile(path: str, keep_buildings: bool) -> dict[str, list[Any]]:
    """Polygons (lon/lat shapely geometries) of one PBF tile, by kind.

    Kinds: the land-use classes of :data:`LANDUSE_CLASSES` plus ``greenhouse_building``
    (each a list of ``(geometry, subtype)``), ``mapped`` (geometries) and, with
    ``keep_buildings``, ``building`` (every ``building=*`` area).
    """
    import osmium
    import shapely

    keys = ("landuse", "natural", "leisure", "building")
    wkbf = osmium.geom.WKBFactory()
    kinds: dict[str, list[Any]] = collections.defaultdict(list)
    fp = (
        osmium.FileProcessor(path)
        .with_areas(osmium.filter.KeyFilter(*keys))
        .with_filter(osmium.filter.EntityFilter(osmium.osm.AREA))
        .with_filter(osmium.filter.KeyFilter(*keys))
    )
    for area in fp:
        tags = area.tags
        cls, sub, mapped = classify(tags)
        building = keep_buildings and "building" in tags
        if not (mapped or building):
            continue
        try:
            wkb = wkbf.create_multipolygon(area)
        except Exception:  # noqa: BLE001 - broken geometry: skipped, as the counts did
            kinds["broken"].append(None)
            continue
        geom = shapely.from_wkb(bytes.fromhex(wkb) if isinstance(wkb, str) else wkb)
        if geom is None or geom.is_empty:
            continue
        if cls is not None:
            kinds[cls].append((geom, sub))
        if mapped:
            kinds[MAPPED].append(geom)
        if building:
            kinds[BUILDING].append(geom)
    return kinds


def parse_tile_dedupe(path: str, keep_buildings: bool, tmp_dir: str) -> dict:
    """:func:`parse_tile` on a sorted, de-duplicated local copy (merged extracts)."""
    import osmium

    fd, tmp = tempfile.mkstemp(suffix=".osm.pbf", dir=tmp_dir)
    os.close(fd)
    os.remove(tmp)
    try:
        reader = osmium.MergeInputReader()
        reader.add_file(path)
        writer = osmium.SimpleWriter(tmp)
        reader.apply(writer)  # sorts and drops duplicate versions
        writer.close()
        return parse_tile(tmp, keep_buildings)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def is_olive(sub: str) -> bool:
    """An orchard subtype that mentions olives."""
    s = sub.lower()
    return any(w in s for w in OLIVE_WORDS)


def bit_polygons(kinds: dict[str, list[Any]], temperate: bool) -> dict[str, list[Any]]:
    """The tile's polygons per output bit, for rows in (or out of) temperate latitudes."""
    out: dict[str, list[Any]] = collections.defaultdict(list)
    for geom, sub in kinds.get("vineyard", []):
        out["vineyard"].append(geom)
    for geom, sub in kinds.get("orchard", []):
        if is_olive(sub):
            out["olive"].append(geom)
        else:
            out["orchard" if temperate else "plantation"].append(geom)
    for name in ("greenhouse_horticulture", "greenhouse_building"):
        out["greenhouse"] += [g for g, _ in kinds.get(name, [])]
    for name in ("plant_nursery", "allotments", "meadow"):
        out[name] += [g for g, _ in kinds.get(name, [])]
    for geom, sub in kinds.get("farmland", []):
        out["farmland"].append(geom)
        if sub:
            out["farmland_crop"].append(geom)
    out[MAPPED] = list(kinds.get(MAPPED, []))
    return out


# --------------------------------------------------------------------------- burning

_TRANSFORMERS: dict[int, Any] = {}


def to_utm(epsg: int) -> Any:
    """Cached lon/lat -> zone transformer."""
    from pyproj import Transformer

    if epsg not in _TRANSFORMERS:
        _TRANSFORMERS[epsg] = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{epsg}", always_xy=True
        )
    return _TRANSFORMERS[epsg]


def burn(
    geoms: list[Any],
    bbox: np.ndarray,
    epsg: int,
    x0: int,
    y0: int,
    size: int,
    res: float,
) -> np.ndarray | None:
    """Pixel-centre raster ``[size, size]`` (uint8 0/1) of lon/lat polygons, or None.

    The polygons are clipped to the window's lon/lat ``bbox`` (with margin) first, so a
    large polygon is projected only where it meets the window. Pixel ``(i, j)`` covers
    zone coordinates ``x0 * 10 + j * res``, ``-y0 * 10 - i * res`` (top-left).
    """
    import shapely
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    tr = to_utm(epsg)
    shapes = []
    for geom in geoms:
        clipped = shapely.clip_by_rect(geom, *bbox)
        if clipped.is_empty:
            continue
        parts = [
            p
            for p in shapely.get_parts(clipped)
            if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty
        ]
        for p in parts:
            projected = shapely.transform(
                p, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1]))
            )
            shapes.append((projected, 1))
    if not shapes:
        return None
    out = rasterize(
        shapes,
        out_shape=(size, size),
        transform=from_origin(x0 * 10.0, -y0 * 10.0, res, res),
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    return out if out.any() else None


def tile_job(args: tuple[Any, ...]) -> dict[str, Any]:
    """Parse one PBF tile and burn its polygons onto the rows that touch it.

    Returns per set ``(rows, layer [n, crop, crop, 2] uint8)`` for the rows with any bit,
    the alignment check's sums (``--align-tiles``) and timings.
    """
    import shapely

    name, path, sets, align, tmp_dir = args
    start = time.time()
    status = "ok"
    try:
        kinds = parse_tile(path, keep_buildings=align)
    except RuntimeError as exc:
        if "twice" not in str(exc):
            raise
        kinds = parse_tile_dedupe(path, align, tmp_dir)
        status = "deduped"
    parsed = time.time()
    by_lat = {t: bit_polygons(kinds, t) for t in (True, False)}
    trees = {}
    for t, polys in by_lat.items():
        trees[t] = {k: (shapely.STRtree(v), v) for k, v in polys.items() if len(v)}
    building_tree = None
    if align and kinds.get(BUILDING):
        buildings = kinds[BUILDING]
        building_tree = (shapely.STRtree(buildings), buildings)
    results: dict[str, Any] = {}
    align_sums: dict[str, Any] = {}
    for set_name, rows in sets.items():
        crop = int(rows["crop"])
        out_rows, out_layers = [], []
        checked = 0
        sums = np.zeros((7, 7, 2))
        transposed = np.zeros(2)
        exact = 0
        for i in range(len(rows["rows"])):
            bbox = rows["bbox"][i]
            box = shapely.box(*bbox)
            epsg, x0, y0 = int(rows["epsg"][i]), int(rows["x0"][i]), int(rows["y0"][i])
            layer = None
            for bit, (tree, geoms) in trees[
                bool(abs(rows["lat"][i]) >= TEMPERATE_LAT)
            ].items():
                hits = tree.query(box)
                if not len(hits):
                    continue
                mask = burn([geoms[j] for j in hits], bbox, epsg, x0, y0, crop, 10.0)
                if mask is None:
                    continue
                if layer is None:
                    layer = np.zeros((crop, crop, 2), dtype=np.uint8)
                _, ch, b, _ = BITS[BIT_INDEX[bit]]
                layer[..., ch] |= mask << b
            if layer is not None:
                out_rows.append(int(rows["rows"][i]))
                out_layers.append(layer)
            if building_tree is not None and checked < ALIGN_ROWS_PER_TILE:
                stored = rows["building"].get(int(rows["rows"][i]))
                if stored is None:
                    continue
                tree, geoms = building_tree
                hits = tree.query(box)
                fine = (
                    burn([geoms[j] for j in hits], bbox, epsg, x0, y0, crop * 4, 2.5)
                    if len(hits)
                    else None
                )
                mimic = (
                    np.zeros((crop, crop), dtype=bool)
                    if fine is None
                    else fine[::4, ::4].astype(bool)
                )
                if not mimic.any() and not stored.any():
                    continue
                checked += 1
                exact += int(np.array_equal(mimic, stored))
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        a = mimic[
                            max(0, dy) : crop + min(0, dy),
                            max(0, dx) : crop + min(0, dx),
                        ]
                        s = stored[
                            max(0, -dy) : crop + min(0, -dy),
                            max(0, -dx) : crop + min(0, -dx),
                        ]
                        sums[dy + 3, dx + 3] += [(a & s).sum(), (a | s).sum()]
                transposed += [(mimic.T & stored).sum(), (mimic.T | stored).sum()]
        results[set_name] = (
            np.array(out_rows, dtype=np.int64),
            np.stack(out_layers)
            if out_layers
            else np.zeros((0, crop, crop, 2), np.uint8),
        )
        if building_tree is not None:
            align_sums[set_name] = dict(
                rows=checked, exact=exact, sums=sums, transposed=transposed
            )
    return dict(
        tile=name,
        status=status,
        results=results,
        align=align_sums,
        parse_s=parsed - start,
        burn_s=time.time() - parsed,
        polygons={k: len(v) for k, v in kinds.items()},
    )


# --------------------------------------------------------------------------- main


def git_commit() -> str:
    """The builder's repo commit, read from ``.git`` (or 'unknown')."""
    try:
        git = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", ".git"
        )
        with open(os.path.join(git, "HEAD")) as f:
            head = f.read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        path = os.path.join(git, ref)
        if os.path.exists(path):
            with open(path) as f:
                return f.read().strip()
        with open(os.path.join(git, "packed-refs")) as f:
            for line in f:
                if line.strip().endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return "unknown"


def summarize(
    layer: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Per-row bit fractions ``[N, len(BITS)]`` and per-bit summaries over valid rows."""
    n = layer.shape[0]
    frac = np.zeros((n, len(BITS)), dtype=np.float32)
    for start in range(0, n, 50000):
        chunk = layer[start : start + 50000, :, :, 0, :]
        for i, (_, ch, b, _) in enumerate(BITS):
            frac[start : start + 50000, i] = ((chunk[..., ch] >> b) & 1).mean((1, 2))
    mapped_frac = frac[:, BIT_INDEX[MAPPED]]
    summary = {}
    v = valid
    for i, (name, _, _, _) in enumerate(BITS):
        f = frac[v, i]
        summary[name] = {
            "pixel_frac": float(f.mean()) if v.any() else 0.0,
            "pixel_frac_of_mapped": float(f.sum() / max(mapped_frac[v].sum(), 1e-9)),
            "rows_any": int((f > 0).sum()),
            "rows_ge_5pct": int((f >= 0.05).sum()),
            "rows_ge_10pct": int((f >= 0.10).sum()),
            "full_row_equiv": float(f.sum()),
        }
    return frac, summary


def main() -> None:
    """Build the side layers of every ``--set``."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--set",
        action="append",
        required=True,
        help="name=<parent compact dir>:<output side dir>",
    )
    p.add_argument("--grid", required=True, help="h5_sample_grid.npz")
    p.add_argument("--naturalearth", required=True, help="ne_10m_admin_0_countries.shp")
    p.add_argument("--pbf-dir", default=PBF_DIR)
    p.add_argument("--procs", type=int, default=32)
    p.add_argument("--align-tiles", default="osm_10_44,osm_-122_36,osm_14_46")
    p.add_argument("--tiles", default=None, help="only these tiles (debugging)")
    p.add_argument("--tmp-dir", default=tempfile.gettempdir())
    p.add_argument("--dry-run", action="store_true", help="build, do not write")
    a = p.parse_args()
    t0 = time.time()
    specs = {}
    for item in a.set:
        name, rest = item.split("=", 1)
        parent, out = rest.split(":", 1)
        if os.path.exists(out) and os.listdir(out) and not a.dry_run:
            sys.exit(f"{out} exists and is not empty")
        specs[name] = (os.path.abspath(parent), os.path.abspath(out))
    grid = dict(np.load(a.grid))
    align_tiles = {t for t in a.align_tiles.split(",") if t}
    wins, metas = {}, {}
    for name, (parent, _) in specs.items():
        metas[name] = json.load(open(os.path.join(parent, "meta.json")))
        wins[name] = row_windows(parent, grid)
        print(
            f"{name}: {len(wins[name]['lon'])} rows, windows {time.time() - t0:.0f}s",
            flush=True,
        )
    # Rows per tile (every tile a window's bbox touches).
    available = {
        f[: -len(".osm.pbf")] for f in os.listdir(a.pbf_dir) if f.endswith(".osm.pbf")
    }
    if a.tiles:
        available &= set(a.tiles.split(","))
    tile_rows: dict[str, dict[str, np.ndarray]] = collections.defaultdict(dict)
    centre_tile_ok = {}
    for name, w in wins.items():
        bb = w["bbox"]
        keys = np.concatenate(
            [tile_of(bb[:, i], bb[:, j]) for i in (0, 2) for j in (1, 3)]
        )
        rows = np.tile(np.arange(len(bb)), 4)
        pairs = np.unique(np.stack([keys, rows], axis=1), axis=0)
        order = np.argsort(pairs[:, 0], kind="stable")
        pairs = pairs[order]
        splits = np.flatnonzero(np.diff(pairs[:, 0])) + 1
        for chunk in np.split(pairs, splits):
            tname = tile_name(int(chunk[0, 0]))
            if tname in available:
                tile_rows[tname][name] = chunk[:, 1]
        centre = np.array([tile_name(int(k)) for k in tile_of(w["lon"], w["lat"])])
        centre_tile_ok[name] = np.isin(centre, sorted(available))
    print(f"{len(tile_rows)} tiles to read, {time.time() - t0:.0f}s", flush=True)
    jobs = []
    for tname, per_set in tile_rows.items():
        sets = {}
        for name, rows in per_set.items():
            w = wins[name]
            sets[name] = dict(
                crop=w["crop"],
                rows=rows,
                epsg=w["epsg"][rows],
                x0=w["x0"][rows],
                y0=w["y0"][rows],
                lat=w["lat"][rows],
                bbox=w["bbox"][rows],
                building={},
            )
            if tname in align_tiles:
                parent = specs[name][0]
                osm = np.load(
                    os.path.join(parent, "openstreetmap_raster.npy"), mmap_mode="r"
                )
                for r in rows[: ALIGN_ROWS_PER_TILE * 2]:
                    sets[name]["building"][int(r)] = (
                        np.asarray(osm[int(r)][:, :, 0, BUILDING_BAND]) > 0
                    )
        path = os.path.join(a.pbf_dir, f"{tname}.osm.pbf")
        jobs.append((tname, path, sets, tname in align_tiles, a.tmp_dir))
    jobs.sort(key=lambda j: -os.path.getsize(j[1]))
    layers = {
        name: np.zeros((len(w["lon"]), int(w["crop"]), int(w["crop"]), 1, 2), np.uint8)
        for name, w in wins.items()
    }
    failed: list[str] = []
    log = []
    align: dict[str, dict[str, Any]] = {name: {} for name in wins}
    with Pool(a.procs) as pool:
        for k, res in enumerate(pool.imap_unordered(_safe_tile_job, jobs)):
            if "error" in res:
                failed.append(res["tile"])
                print(f"FAILED {res['tile']}: {res['error']}", flush=True)
                log.append({"tile": res["tile"], "error": res["error"]})
                continue
            for name, (rows, layer) in res["results"].items():
                layers[name][rows, :, :, 0, :] |= layer
            for name, sums in res["align"].items():
                align[name][res["tile"]] = sums
            log.append(
                {
                    "tile": res["tile"],
                    "status": res["status"],
                    "parse_s": round(res["parse_s"], 1),
                    "burn_s": round(res["burn_s"], 1),
                    "polygons": res["polygons"],
                }
            )
            if k % 200 == 0:
                print(f"{k}/{len(jobs)} tiles, {time.time() - t0:.0f}s", flush=True)
    print(f"tiles done ({len(failed)} failed), {time.time() - t0:.0f}s", flush=True)
    failed_set = set(failed)
    for name, (parent, out) in specs.items():
        w = wins[name]
        layer = layers[name]
        # A class pixel is a mapped pixel.
        any_class = (layer[..., 0] != 0) | ((layer[..., 1] & 0b110) != 0)
        layer[..., 1] |= any_class.astype(np.uint8)
        in_france = france_mask(w["lon"], w["lat"], a.naturalearth)
        in_pastis, pastis_counts = pastis_mask(w)
        centre = np.array([tile_name(int(k)) for k in tile_of(w["lon"], w["lat"])])
        tile_ok = centre_tile_ok[name] & ~np.isin(centre, sorted(failed_set))
        valid = ~in_france & ~in_pastis & tile_ok
        frac, summary = summarize(layer, valid)
        align_report = {}
        for tname, s in align[name].items():
            iou = s["sums"][..., 0] / np.maximum(s["sums"][..., 1], 1)
            best = np.unravel_index(iou.argmax(), iou.shape)
            align_report[tname] = {
                "rows": s["rows"],
                "rows_bitwise_equal": s["exact"],
                "iou_shift_0": round(float(iou[3, 3]), 4),
                "best_shift": [int(best[0]) - 3, int(best[1]) - 3],
                "iou_transposed": round(
                    float(s["transposed"][0] / max(s["transposed"][1], 1)), 4
                ),
            }
        meta = {
            "format_version": FORMAT_VERSION,
            "layer": LAYER,
            "build_id": uuid.uuid4().hex,
            "parent_dir": parent,
            "parent_build_id": metas[name]["build_id"],
            "num_rows": int(len(w["lon"])),
            "crop_px": int(w["crop"]),
            "array": {
                "file": f"{LAYER}.npy",
                "shape": list(layer.shape),
                "dtype": "uint8",
                "layout": "(row, h, w, 1, channel): bit flags, same window as the parent's maps",
            },
            "bits": [
                {"name": n, "channel": c, "bit": b, "tags": d} for n, c, b, d in BITS
            ],
            "default_classes": [n for n, c, _, _ in BITS if c == 0],
            "overlay_tags_not_mapped": {k: sorted(v) for k, v in OVERLAY_TAGS.items()},
            "temperate_lat": TEMPERATE_LAT,
            "snapshot": (
                "Geofabrik country extracts of 2025-05-09 (header 2025-05-09T20:21:00Z; "
                f"newest object 2025-05-09 17:45 UTC) cut into the 2x2-degree tiles of {a.pbf_dir}"
            ),
            "valid_rule": (
                f"False if the window centre is within {FRANCE_BUFFER_KM:g} km of France "
                "(Natural Earth 10m admin-0 FRA, overseas departments included), the "
                "window overlaps a PASTIS S2 tile footprint (full 109.8 km tiles "
                f"{sorted(PASTIS_TILES)}), or its centre 2x2-degree PBF tile is missing "
                "or failed"
            ),
            "valid_counts": {
                "valid": int(valid.sum()),
                "in_france_5km": int(in_france.sum()),
                "in_pastis_tiles": int(in_pastis.sum()),
                "in_pastis_tiles_outside_france": int((in_pastis & ~in_france).sum()),
                "pastis_per_tile": pastis_counts,
                "no_or_failed_pbf_tile": int((~tile_ok).sum()),
            },
            "failed_tiles": sorted(failed_set),
            "bit_summary_valid_rows": summary,
            "alignment_check": align_report,
            "max_centre_offset_vs_index_latlon_deg": float(w["max_centre_offset_deg"]),
            "builder": {
                "script": "scripts/fast_recipe/build_osm_landuse.py",
                "git_commit": git_commit(),
                "argv": sys.argv,
                "grid": os.path.abspath(a.grid),
                "naturalearth": os.path.abspath(a.naturalearth),
                "python": sys.version.split()[0],
                "pyosmium": _pyosmium_version(),
                "date_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "seconds": round(time.time() - t0, 1),
            },
        }
        print(
            json.dumps(
                {k: meta[k] for k in ("valid_counts", "alignment_check")}, indent=1
            )
        )
        if a.dry_run:
            print(json.dumps(summary, indent=1))
            continue
        os.makedirs(out, exist_ok=True)
        tmp = os.path.join(out, f".tmp-{uuid.uuid4().hex[:8]}")
        os.makedirs(tmp)
        np.save(os.path.join(tmp, f"{LAYER}.npy"), layer)
        np.save(os.path.join(tmp, "valid.npy"), valid)
        np.savez(
            os.path.join(tmp, "stats.npz"),
            frac=frac,
            bit_names=np.array([n for n, _, _, _ in BITS]),
            in_france=in_france,
            in_pastis=in_pastis,
            tile_ok=tile_ok,
            lat=w["lat"].astype(np.float32),
            lon=w["lon"].astype(np.float32),
            build_id=np.array(meta["build_id"]),
        )
        with open(os.path.join(tmp, "build_log.jsonl"), "w") as f:
            for rec in log:
                f.write(json.dumps(rec) + "\n")
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        for fname in os.listdir(tmp):
            os.replace(os.path.join(tmp, fname), os.path.join(out, fname))
        shutil.rmtree(tmp)
        print(f"{name}: wrote {out} ({time.time() - t0:.0f}s)", flush=True)


def _safe_tile_job(args: tuple[Any, ...]) -> dict[str, Any]:
    try:
        return tile_job(args)
    except Exception as exc:  # noqa: BLE001 - reported, the tile's rows become invalid
        return {"tile": args[0], "error": f"{type(exc).__name__}: {exc}"}


def _pyosmium_version() -> str:
    try:
        import osmium.version

        return f"{osmium.version.pyosmium_release} (libosmium {osmium.version.libosmium_version})"
    except Exception:  # noqa: BLE001
        return "unknown"


if __name__ == "__main__":
    main()
