#!/usr/bin/env python3
r"""OSM tree-crop / land-use class rasters for the TROPICS-PALM candidates (CPU).

Step 2 of ``build_tropics.py``. For every kept candidate sample (``candidates.npz``,
128 px footprint in its UTM zone, 10 m pixels), rasterize OpenStreetMap polygons onto
the sample grid as one class per pixel (``build_tropics.FINE_CLASSES`` codes 0..17;
254 = a palm polygon overlapping another tree-crop polygon; 255 = no polygon).

Classes from tags (``classify``): the crop / trees / produce / plant / species / genus
values of ``landuse=orchard|plantation|farmland|forest|...`` and ``natural=wood`` areas
(oil palm, rubber, cocoa, coffee, tea, coconut, banana, other fruit or nut trees,
timber species, other palms; a polygon whose values name several classes is skipped),
then generic cover: ``landuse=farmland`` (rice if the crop says so), ``natural=wood``,
residential / commercial / industrial, water and aquaculture, quarries and bare ground,
grass and scrub, wetlands. ``landuse=orchard|plantation`` without a known subtype and
``landuse=forest`` without species are not classes (unknown cover). Where polygons
overlap, the later class of :data:`BURN_ORDER` wins (specific tree crops over generic
cover, built and water over everything).

Source: the 2x2-degree full-tag PBF tiles the #705 OSM raster was cut from
(``--pbf-dir``; Geofabrik 2025-05-09 extracts), each parsed once by one worker
(pyosmium; tiles with duplicated IDs from merged extracts are sorted and de-duplicated
first), as in ``build_osm_landuse.py``.

Alignment check (``--align-per-tile N``): for up to N candidates per tile that store an
``openstreetmap_raster``, OSM buildings burned the way the stored raster was made
(2.5 m, every 4th pixel) vs the stored building band, IoU at shifts -3..3 px.

Runs outside the repo venv (osmium >= 4, shapely >= 2, rasterio, pyproj, numpy, h5py,
hdf5plugin); imports nothing from the repo.

Usage::

    build_tropics_osm.py --work datasets/tropics_work --procs 8 [--tiles osm_100_0,...]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import tempfile
import time
from multiprocessing import get_context
from typing import Any

import numpy as np

PBF_DIR = (
    "/weka/dfive-default/helios/dataset_creation/osm_sampling/source_data/"
    "openstreetmap_2x2deg"
)
SAMPLE_PX = 128
MARGIN_DEG = 2e-3
CONFLICT = 254
NONE = 255
BUILDING_BAND = 4  # stored openstreetmap_raster band of OSM buildings
FINE_CLASSES = (
    "oil_palm",
    "rubber",
    "cocoa",
    "coffee",
    "tea",
    "coconut",
    "banana",
    "fruit_orchard",
    "timber_plantation",
    "other_tree_plantation",
    "rice",
    "other_cropland",
    "grassland_shrubland",
    "forest",
    "built",
    "water",
    "bare_mining",
    "wetland",
)
F = {name: i for i, name in enumerate(FINE_CLASSES)}
TREE_CROPS = tuple(range(0, 10))  # oil palm .. other tree plantation
# Burn order (later wins).
BURN_ORDER = [
    F[c]
    for c in (
        "grassland_shrubland",
        "forest",
        "wetland",
        "bare_mining",
        "other_cropland",
        "rice",
        "timber_plantation",
        "other_tree_plantation",
        "fruit_orchard",
        "banana",
        "coconut",
        "tea",
        "coffee",
        "cocoa",
        "rubber",
        "oil_palm",
        "built",
        "water",
    )
]
SUB_KEYS = ("crop", "trees", "produce", "plant", "species", "genus", "taxon")
TREE_LANDUSE = {"orchard", "plantation", "farmland", "forest", "agriculture", "farm"}
BUILT_LANDUSE = {
    "residential",
    "commercial",
    "industrial",
    "retail",
    "construction",
    "railway",
    "garages",
}
WATER_LANDUSE = {"reservoir", "basin", "aquaculture", "salt_pond"}

# Sub-type value -> class. Checked in this order on each ';'/','-separated value; a
# value matching several classes takes the first (oil palm before coconut / other palms,
# cocoa before coconut, since 'coco' occurs in both).
_SUB_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "oil_palm",
        re.compile(
            r"oil[\s_-]*palm|palm[\s_-]*oil|oilpalm|elaeis|sawit|dend[eê]|palma[\s_]africana"
            r"|palma[\s_]de[\s_]aceite|palmier[\s_]+[aà][\s_]+huile|palmiste"
        ),
    ),
    ("cocoa", re.compile(r"cocoa|cacao|kakao|cacau|theobroma")),
    (
        "coconut",
        re.compile(r"coconut|cocos|kelapa|^coco$|coco[\s_]palm|cocotier|nyiur"),
    ),
    ("rubber", re.compile(r"rubber|hevea|karet|caoutchouc|caucho|seringueira|hévéa")),
    ("coffee", re.compile(r"coffee|coffea|^kopi$|^caf[eé]$|caf[eé]ier|cafetal")),
    (
        "tea",
        re.compile(
            r"^tea$|^tea[\s_]|^teh$|^th[eé]$|camellia[\s_]sinensis|tea[\s_]plant"
        ),
    ),
    ("banana", re.compile(r"banana|^musa|pisang|plantain|pl[aá]tano|bananier")),
    (
        "other_tree_plantation",
        re.compile(
            r"areca|betel|sago|^dates?$|date[\s_]palm|nipa|arenga|^aren$|sugar[\s_]palm"
        ),
    ),
    (
        "timber_plantation",
        re.compile(
            r"acacia|eucalypt|teak|tectona|^pine|pinus|albizia|gmelina|mahogany|swietenia"
            r"|sengon|^jati$|falcataria|paraserianthes|timber|pulpwood|^pulp$|leucaena"
        ),
    ),
    (
        "fruit_orchard",
        re.compile(
            r"mango|citrus|orange|^limes?$|lemon|durian|rambutan|lychee|litchi|longan"
            r"|avocado|cashew|^apples?$|papaya|guava|jackfruit|nangka|mangosteen|clove"
            r"|nutmeg|cinnamon|^kola|shea|fruit|^nuts?$|macadamia|pecan|almond|cempedak"
            r"|salak|langsat|duku|tamarind|breadfruit"
        ),
    ),
    ("rice", re.compile(r"rice|paddy|^padi$|sawah|^arroz$|^riz$")),
    (
        "other_cropland",
        re.compile(
            r"maize|corn|cassava|sugar[\s_]?cane|vegetable|soy|sorghum|millet|wheat"
            r"|groundnut|peanut|potato|tobacco|cotton|pineapple|beans|^ubi"
        ),
    ),
]


def sub_class(value: str) -> int | None:
    """Class of one sub-type value (None: unknown or ambiguous generic palm)."""
    v = value.strip().lower()
    if not v:
        return None
    for name, pat in _SUB_RULES:
        if pat.search(v):
            return F[name]
    return None


def classify(tags: Any) -> tuple[int | None, bool]:
    """``(class, is_building)`` of an area's tags (class None: not a class)."""
    lu = tags.get("landuse")
    nat = tags.get("natural")
    building = "building" in tags
    subs = [tags.get(k) for k in SUB_KEYS if tags.get(k)]
    if subs and (lu in TREE_LANDUSE or nat == "wood" or lu in {"meadow", "paddy"}):
        classes = {
            c
            for s in subs
            for part in re.split(r"[;,]", s)
            if (c := sub_class(part)) is not None
        }
        if len(classes) == 1:
            cls = classes.pop()
            # A field crop named on an orchard or forest is suspicious: unknown.
            if cls in (F["rice"], F["other_cropland"]) and lu not in (
                "farmland",
                "paddy",
                "agriculture",
                "farm",
            ):
                return None, building
            return cls, building
        if len(classes) > 1:
            return None, building
    if lu in ("orchard", "plantation"):
        return None, building
    if lu in ("farmland", "paddy", "agriculture", "farm"):
        if lu == "paddy" or tags.get("crop", "").lower() in ("rice", "paddy", "padi"):
            return F["rice"], building
        return F["other_cropland"], building
    if nat == "wood":
        return F["forest"], building
    if lu in BUILT_LANDUSE:
        return F["built"], building
    if nat == "water" or lu in WATER_LANDUSE:
        return F["water"], building
    if lu == "quarry" or nat in ("bare_rock", "sand", "scree", "shingle"):
        return F["bare_mining"], building
    if nat in ("grassland", "scrub", "heath") or lu in ("meadow", "grass"):
        return F["grassland_shrubland"], building
    if nat == "wetland":
        return F["wetland"], building
    return None, building


def tile_key(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """``(lon0, lat0)`` of the 2x2-degree tile holding each point, as one int."""
    lon0 = (np.floor(np.asarray(lon) / 2) * 2).astype(np.int64)
    lat0 = (np.floor(np.asarray(lat) / 2) * 2).astype(np.int64)
    return (lon0 + 1000) * 10000 + (lat0 + 1000)


def tile_name(key: int) -> str:
    """``osm_<lon0>_<lat0>`` of a :func:`tile_key`."""
    return f"osm_{key // 10000 - 1000}_{key % 10000 - 1000}"


def parse_tile(path: str, keep_buildings: bool) -> tuple[dict[int, list], list, dict]:
    """Polygons of one PBF tile: by class, the buildings (if kept), counts."""
    import osmium
    import shapely

    keys = ("landuse", "natural", "building")
    wkbf = osmium.geom.WKBFactory()
    by_class: dict[int, list] = collections.defaultdict(list)
    buildings: list = []
    counts: collections.Counter[str] = collections.Counter()
    fp = (
        osmium.FileProcessor(path)
        .with_areas(osmium.filter.KeyFilter(*keys))
        .with_filter(osmium.filter.EntityFilter(osmium.osm.AREA))
        .with_filter(osmium.filter.KeyFilter(*keys))
    )
    for area in fp:
        cls, building = classify(area.tags)
        building = building and keep_buildings
        if cls is None and not building:
            continue
        try:
            wkb = wkbf.create_multipolygon(area)
        except Exception:  # noqa: BLE001 - broken geometry: skipped and counted
            counts["broken"] += 1
            continue
        geom = shapely.from_wkb(bytes.fromhex(wkb) if isinstance(wkb, str) else wkb)
        if geom is None or geom.is_empty:
            continue
        if cls is not None:
            by_class[cls].append(geom)
            counts[FINE_CLASSES[cls]] += 1
        if building:
            buildings.append(geom)
    return by_class, buildings, dict(counts)


def parse_tile_any(path: str, keep_buildings: bool, tmp_dir: str) -> tuple:
    """:func:`parse_tile`, on a sorted de-duplicated copy if IDs repeat."""
    import osmium

    try:
        return (*parse_tile(path, keep_buildings), "ok")
    except RuntimeError as exc:
        if "twice" not in str(exc):
            raise
    fd, tmp = tempfile.mkstemp(suffix=".osm.pbf", dir=tmp_dir)
    os.close(fd)
    os.remove(tmp)
    try:
        reader = osmium.MergeInputReader()
        reader.add_file(path)
        writer = osmium.SimpleWriter(tmp)
        reader.apply(writer)
        writer.close()
        return (*parse_tile(tmp, keep_buildings), "deduped")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


_TR: dict[int, Any] = {}


def burn(geoms: list, bbox: np.ndarray, epsg: int, x0: int, y0: int, size: int,
         res: float) -> np.ndarray | None:  # fmt: skip
    """Pixel-centre raster (bool) of lon/lat polygons on a sample grid, or None."""
    import shapely
    from pyproj import Transformer
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    if epsg not in _TR:
        _TR[epsg] = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    tr = _TR[epsg]
    shapes = []
    for geom in geoms:
        clipped = shapely.clip_by_rect(geom, *bbox)
        if clipped.is_empty:
            continue
        for p in shapely.get_parts(clipped):
            if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty:
                shapes.append(
                    (
                        shapely.transform(
                            p,
                            lambda xy: np.column_stack(
                                tr.transform(xy[:, 0], xy[:, 1])
                            ),
                        ),
                        1,
                    )
                )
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
    return out.astype(bool) if out.any() else None


def tile_job(args: tuple) -> dict[str, Any]:
    """Parse one tile; burn its classes onto every candidate that touches it."""
    import shapely

    name, path, rows, align_n, tmp_dir = args
    start = time.time()
    try:
        by_class, buildings, counts, status = parse_tile_any(path, align_n > 0, tmp_dir)
    except Exception as exc:  # noqa: BLE001 - recorded; the tile's rows get no OSM
        return dict(tile=name, status=f"failed: {type(exc).__name__}: {exc}", cand=None)
    parsed = time.time()
    trees = {c: (shapely.STRtree(g), g) for c, g in by_class.items() if g}
    out_cand, out_ras = [], []
    align: dict[int, dict] = {}
    done = 0
    btree = (shapely.STRtree(buildings), buildings) if buildings else None
    for i in range(len(rows["cand"])):
        bbox = rows["bbox"][i]
        box = shapely.box(*bbox)
        epsg, x0, y0 = int(rows["epsg"][i]), int(rows["x0"][i]), int(rows["y0"][i])
        ras = None
        palm = None
        other_tree = None
        for cls in BURN_ORDER:
            if cls not in trees:
                continue
            tree, geoms = trees[cls]
            hits = tree.query(box)
            if not len(hits):
                continue
            mask = burn([geoms[j] for j in hits], bbox, epsg, x0, y0, SAMPLE_PX, 10.0)
            if mask is None:
                continue
            if ras is None:
                ras = np.full((SAMPLE_PX, SAMPLE_PX), NONE, np.uint8)
            ras[mask] = cls
            if cls == F["oil_palm"]:
                palm = mask
            elif cls in TREE_CROPS:
                other_tree = mask if other_tree is None else (other_tree | mask)
        if ras is not None:
            if palm is not None and other_tree is not None:
                ras[palm & other_tree] = CONFLICT
            out_cand.append(int(rows["cand"][i]))
            out_ras.append(ras)
        stored = rows.get("building", {}).get(int(rows["cand"][i]))
        if btree is not None and stored is not None and done < align_n:
            hits = btree[0].query(box)
            fine = (
                burn(
                    [btree[1][j] for j in hits], bbox, epsg, x0, y0, SAMPLE_PX * 4, 2.5
                )
                if len(hits)
                else None
            )
            mimic = (
                np.zeros((SAMPLE_PX, SAMPLE_PX), bool)
                if fine is None
                else fine[::4, ::4]
            )
            if mimic.any() or stored.any():
                done += 1
                pool = int(rows["pool"][i])
                al = align.setdefault(pool, empty_align())
                al["rows"] += 1
                al["exact"] += int(np.array_equal(mimic, stored))
                n = SAMPLE_PX
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        a = mimic[
                            max(0, dy) : n + min(0, dy), max(0, dx) : n + min(0, dx)
                        ]
                        s = stored[
                            max(0, -dy) : n + min(0, -dy), max(0, -dx) : n + min(0, -dx)
                        ]
                        al["sums"][dy + 3, dx + 3] += [(a & s).sum(), (a | s).sum()]
                al["transposed"] += [(mimic.T & stored).sum(), (mimic.T | stored).sum()]
    return dict(
        tile=name,
        status=status,
        cand=np.array(out_cand, np.int64),
        ras=np.stack(out_ras)
        if out_ras
        else np.zeros((0, SAMPLE_PX, SAMPLE_PX), np.uint8),
        polygons=counts,
        align=align,
        parse_s=parsed - start,
        burn_s=time.time() - parsed,
        rows=len(rows["cand"]),
    )


def empty_align() -> dict[str, Any]:
    """Alignment-check sums for one pool."""
    return dict(rows=0, sums=np.zeros((7, 7, 2)), transposed=np.zeros(2), exact=0)


def align_summary(al: dict[str, Any]) -> dict[str, Any]:
    """IoU grid, best shift and the transposed IoU of alignment sums."""
    iou = al["sums"][..., 0] / np.maximum(al["sums"][..., 1], 1)
    best = np.unravel_index(int(np.argmax(iou)), iou.shape)
    return {
        "rows": int(al["rows"]),
        "exact": int(al["exact"]),
        "best_shift_dy_dx": [int(best[0]) - 3, int(best[1]) - 3],
        "iou_at_0": float(iou[3, 3]),
        "iou_transposed": float(al["transposed"][0] / max(al["transposed"][1], 1)),
        "iou_grid": iou.round(3).tolist(),
    }


def stored_buildings(pool_path: str, index: int) -> np.ndarray | None:
    """The stored OSM building band of an H5 sample (None if it has no OSM raster)."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(os.path.join(pool_path, f"sample_{index}.h5"), "r") as f:
        if "openstreetmap_raster" not in f:
            return None
        return f["openstreetmap_raster"][:, :, 0, BUILDING_BAND] > 0


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--work", required=True)
    p.add_argument("--pbf-dir", default=PBF_DIR)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--tiles", default="", help="only these tiles (pilot), comma list")
    p.add_argument("--align-per-tile", type=int, default=0)
    p.add_argument(
        "--align-tiles", type=int, default=40, help="tiles with an align check"
    )
    p.add_argument("--pool-paths", default="", help="json {pool id: H5 dir} (align)")
    p.add_argument("--out-prefix", default="osm")
    args = p.parse_args()
    started = time.time()
    out_idx = os.path.join(args.work, f"{args.out_prefix}_index.npy")
    if os.path.exists(out_idx):
        raise SystemExit(f"{out_idx} exists")
    c = np.load(os.path.join(args.work, "candidates.npz"))
    keep = np.flatnonzero(c["keep"])
    clon, clat = c["corners_lon"][keep], c["corners_lat"][keep]
    bbox = np.stack(
        [
            clon.min(1) - MARGIN_DEG,
            clat.min(1) - MARGIN_DEG,
            clon.max(1) + MARGIN_DEG,
            clat.max(1) + MARGIN_DEG,
        ],
        1,
    )
    # Every tile a candidate's box touches.
    keys = np.stack(
        [tile_key(bbox[:, a], bbox[:, b]) for a, b in ((0, 1), (2, 1), (0, 3), (2, 3))],
        1,
    )
    per_tile: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(len(keep)):
        for k in set(keys[i].tolist()):
            per_tile[k].append(i)
    wanted = set(filter(None, args.tiles.split(",")))
    pool_paths = json.loads(args.pool_paths) if args.pool_paths else {}
    jobs, missing = [], []
    rng = np.random.default_rng(0)
    align_tiles = (
        set(rng.permutation(sorted(per_tile))[: args.align_tiles].tolist())
        if args.align_per_tile
        else set()
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        for k, idx in sorted(per_tile.items()):
            name = tile_name(k)
            if wanted and name not in wanted:
                continue
            path = os.path.join(args.pbf_dir, f"{name}.osm.pbf")
            if not os.path.exists(path):
                missing.append(name)
                continue
            idx = np.array(idx)
            rows = dict(
                cand=keep[idx],
                bbox=bbox[idx],
                epsg=c["epsg"][keep[idx]],
                x0=c["x0"][keep[idx]],
                y0=c["y0"][keep[idx]],
                pool=c["pool"][keep[idx]],
            )
            align_n = args.align_per_tile if k in align_tiles else 0
            if align_n:
                stored = {}
                for j in rng.permutation(len(idx))[: 3 * align_n]:
                    ci = int(keep[idx[j]])
                    pool = str(int(c["pool"][ci]))
                    if pool not in pool_paths:
                        continue
                    b = stored_buildings(pool_paths[pool], int(c["index"][ci]))
                    if b is not None:
                        stored[ci] = b
                rows["building"] = stored
            jobs.append((name, path, rows, align_n, tmp_dir))
        print(f"{len(jobs)} tiles to parse, {len(missing)} missing", flush=True)
        results = []
        log = open(os.path.join(args.work, f"{args.out_prefix}_tiles.jsonl"), "w")
        with get_context("spawn").Pool(args.procs) as pool:
            for n, r in enumerate(pool.imap_unordered(tile_job, jobs)):
                results.append(r)
                log.write(
                    json.dumps(
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ("cand", "ras", "align")
                        }
                        | {"labelled": 0 if r["cand"] is None else len(r["cand"])}
                    )
                    + "\n"
                )
                if n % 50 == 0:
                    log.flush()
                    print(
                        f"{n + 1}/{len(jobs)} tiles {time.time() - started:.0f}s",
                        flush=True,
                    )
        log.close()
    # Merge: a candidate burned from several tiles keeps, per pixel, the later class of
    # BURN_ORDER (conflicts stay conflicts).
    rank = np.full(256, -1, np.int64)
    for r_, cls in enumerate(BURN_ORDER):
        rank[cls] = r_
    rank[CONFLICT] = len(BURN_ORDER)
    merged: dict[int, np.ndarray] = {}
    align_tot: dict[int, dict] = {}
    failed = []
    polygons: collections.Counter[str] = collections.Counter()
    for r in results:
        if r["cand"] is None:
            failed.append({"tile": r["tile"], "status": r["status"]})
            continue
        polygons.update(r["polygons"])
        for pool, al in r["align"].items():
            tot = align_tot.setdefault(pool, empty_align())
            for k in ("rows", "exact", "sums", "transposed"):
                tot[k] = tot[k] + al[k]
        for ci, ras in zip(r["cand"].tolist(), r["ras"]):
            if ci in merged:
                old = merged[ci]
                take = rank[ras] > rank[old]
                old[take] = ras[take]
            else:
                merged[ci] = ras
    order = np.array(sorted(merged), np.int64)
    arr = np.lib.format.open_memmap(
        os.path.join(args.work, f"{args.out_prefix}_class.npy"),
        mode="w+",
        dtype=np.uint8,
        shape=(len(order), SAMPLE_PX, SAMPLE_PX),
    )
    px = np.zeros(256, np.int64)
    for j, ci in enumerate(order.tolist()):
        arr[j] = merged[ci]
        px += np.bincount(merged[ci].ravel(), minlength=256)
    arr.flush()
    del arr
    np.save(out_idx, order)
    summary = {
        "tiles_parsed": len(results) - len(failed),
        "tiles_failed": failed,
        "tiles_missing": missing,
        "candidates_kept": len(keep),
        "candidates_with_osm": len(order),
        "class_px": {FINE_CLASSES[k]: int(px[k]) for k in range(len(FINE_CLASSES))}
        | {"conflict_palm_vs_other_tree_crop": int(px[CONFLICT])},
        "polygons": dict(polygons),
        "align_check_by_pool": {
            str(pool): align_summary(al) for pool, al in sorted(align_tot.items())
        },
        "pbf_dir": args.pbf_dir,
        "snapshot": "Geofabrik extracts of 2025-05-09 cut to 2x2-degree tiles",
        "seconds": time.time() - started,
        "procs": args.procs,
    }
    with open(os.path.join(args.work, f"{args.out_prefix}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "align_check_by_pool"}, indent=1
        )
    )
    for pool, al in summary["align_check_by_pool"].items():
        print(pool, {k: v for k, v in al.items() if k != "iou_grid"})


if __name__ == "__main__":
    main()
