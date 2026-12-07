"""Build the pastis_changed eval dataset: PASTIS places re-imaged in a year their crop changed.

The labels for other years come from the French land parcel identification system (RPG,
Registre Parcellaire Graphique), published yearly by IGN. Run the steps in order ($DS must be
an absolute path for the rslearn commands; built with rslearn 0.1.11):

    S=scripts/tools/pastis_changed/build_dataset.py
    python $S download --work-dir $WORK    # RPG regional deliveries 2016-2025 (needs py7zr)
    python $S clip     --work-dir $WORK    # parcels/<area>/<year>.parquet per PASTIS S2 tile
    python $S labels   --work-dir $WORK    # rpg_labels/<year>.npz: RPG class raster per window
    python $S select   --work-dir $WORK    # selection.csv
    python $S windows  --work-dir $WORK --out $DS
    rslearn dataset prepare --root $DS --workers 64      # S2 monthly mosaics from
    rslearn dataset materialize --root $DS --workers 64  # Planetary Computer
    rm -r $DS/.rslearn_dataset_index
    python $S scoring  --work-dir $WORK --out $DS

Windows follow the PASTIS-R patches (metadata.geojson), keeping those with 12 months of S2,
on each patch's native 10 m UTM grid:
  windows/pastis/<id>       2019 (Sep 2018 - Aug 2019), official PASTIS label; folds 1-3
                            train, 4 val, 5 test. Test-fold windows are the in-year reference
                            (options.bench = ref2019).
  windows/changed/<id>_<Y>  the same patch in year Y (Sep Y-1 - Aug Y). label = RPG class for
                            year Y, label_2019 = official PASTIS label. All test, with
                            options.bench = changed_trainloc | changed_testloc.

Selection: train- and test-fold windows with >= 5% crop in the RPG 2019 raster. Among pixels
that are crop (classes 1-18) in both 2019 and year Y, the changed share is the fraction whose
class differs. Each window takes the year with the largest share (ties: the later year), kept
if that share is >= --min-changed. This gives 1,412 changed windows; 18 of them (2016/2017)
have a month with no S2 scene and are dropped by the loader.

The scoring file changed_year_scoring.npz is read by olmoearth_pretrain/evals/datasets/changed_year.py.
Its label_2019 keeps the official 2019 class only where the RPG 2019 raster agrees with it,
so differences between the two label pipelines are not scored as change.
"""

import argparse
import glob
import json
import os
import re
import shutil
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from rasterio import features
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform
from rslearn.dataset import Dataset, Window
from rslearn.utils.geometry import Projection
from rslearn.utils.raster_array import RasterArray, RasterMetadata
from rslearn.utils.raster_format import GeotiffRasterFormat
from shapely.geometry import box
from upath import UPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CLASS_MAP = json.loads((HERE / "rpg_class_map.json").read_text())["code_to_class"]
BASE_CONFIG = REPO / "data/rslearn_dataset_configs/config_pastis_rslearn.json"

YEARS = [y for y in range(2016, 2026) if y != 2019]
S2_LAYERS = [f"sentinel2_l2a_mo{m:02d}" for m in range(1, 13)]
SIZE = 128
RES = 10.0
NUM_CLASSES = 19  # background + 18 crops; 19 is void
FOLD_SPLIT = {1: "train", 2: "train", 3: "train", 4: "val", 5: "test"}
PASTIS_MONTHS = [
    "201809",
    "201810",
    "201811",
    "201812",
    "201901",
    "201902",
    "201903",
    "201904",
    "201905",
    "201906",
    "201907",
    "201908",
    "201909",
    "201910",
]

RPG_API = "https://data.geopf.fr/telechargement/resource/RPG"
UA = {"User-Agent": "Mozilla/5.0"}
# PASTIS S2 tile: (lon/lat bbox of its patches, UTM EPSG, RPG regions that cover it)
AREAS = {
    "pastis_T30UXV": ((-1.62, 48.63, -0.12, 49.65), 32630, ("R28", "R53")),
    "pastis_T31TFM": ((4.30, 45.93, 5.74, 46.94), 32631, ("R27", "R84")),
    "pastis_T31TFJ": ((4.27, 43.26, 5.62, 44.24), 32631, ("R76", "R84", "R93")),
    "pastis_T32ULU": ((6.28, 47.73, 7.78, 48.75), 32632, ("R27", "R44")),
}
REGIONS = sorted({r for _, _, regions in AREAS.values() for r in regions})


# ---------------------------------------------------------------- download


def _get(url: str, timeout: int = 120) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310
        return r.read().decode()


def _region_year(rid: str) -> tuple[str, int]:
    region = re.search(r"_(R\d\d)[-_]", rid)
    year = re.findall(r"(20\d\d)", rid)
    if region is None or not year:
        raise ValueError(f"cannot parse region/year from {rid}")
    return region.group(1), int(year[0])


def list_resources() -> list[str]:
    """IGN RPG deliveries for the PASTIS regions and years."""
    ids: set[str] = set()
    for page in range(1, 20):
        found = set(
            re.findall(
                r"resource/RPG/(RPG_[^\"<?]+)", _get(f"{RPG_API}?page={page}&limit=50")
            )
        )
        if not found:
            break
        ids |= found
    keep = []
    for rid in sorted(ids):
        if not re.search(r"_R\d\d[-_]", rid):
            continue
        region, year = _region_year(rid)
        if region in REGIONS and year in YEARS + [2019]:
            keep.append(rid)
    return keep


def fetch_one(rid: str, raw: Path) -> str:
    """Download and extract one delivery into raw/<rid>/ (resumable)."""
    import py7zr

    dest = raw / rid
    if (dest / ".extracted").exists():
        return f"skip {rid}"
    dest.mkdir(parents=True, exist_ok=True)
    page = _get(f"{RPG_API}/{rid}")
    urls = sorted(
        set(
            re.findall(
                r"https://data\.geopf\.fr/telechargement/download/RPG/[^\"<]+", page
            )
        )
    )
    parts = []
    for url in urls:
        fn = dest / os.path.basename(url)
        for attempt in range(5):
            try:
                if not fn.exists():
                    req = urllib.request.Request(url, headers=UA)
                    with (
                        urllib.request.urlopen(req, timeout=600) as r,  # nosec B310
                        open(f"{fn}.part", "wb") as f,
                    ):
                        shutil.copyfileobj(r, f, 1 << 22)
                    os.replace(f"{fn}.part", fn)
                break
            except OSError as e:
                print(f"retry {attempt} {url}: {e}", flush=True)
                time.sleep(30 * (attempt + 1))
        else:
            return f"FAIL {rid}"
        parts.append(fn)
    archives = [p for p in parts if p.suffix == ".7z"]
    multi = sorted(p for p in parts if re.search(r"\.7z\.\d{3}$", p.name))
    if multi:
        joined = multi[0].with_suffix("")
        with open(joined, "wb") as out:
            for p in multi:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, 1 << 22)
        archives.append(joined)
    for a in archives:
        with py7zr.SevenZipFile(a) as z:
            z.extractall(dest)
        a.unlink()
    for p in multi:
        p.unlink()
    (dest / ".extracted").touch()
    return f"ok {rid} ({len(urls)} files)"


def download(work: Path, jobs: int) -> None:
    """Fetch every RPG delivery the PASTIS tiles need."""
    rids = list_resources()
    (work / "resources.txt").write_text("\n".join(rids) + "\n")
    print(f"{len(rids)} deliveries")
    with ThreadPoolExecutor(jobs) as ex:
        for msg in ex.map(lambda r: fetch_one(r, work / "raw"), rids):
            print(msg, flush=True)


# ---------------------------------------------------------------- clip


def _parcel_file(work: Path, rid: str) -> str | None:
    for f in glob.glob(f"{work}/raw/{rid}/**/*", recursive=True):
        if "PARCELLES" in os.path.basename(f).upper() and f.lower().endswith(
            (".shp", ".gpkg")
        ):
            return f
    return None


def clip_one(work: Path, area: str, rid: str) -> gpd.GeoDataFrame:
    """Parcels of one delivery whose representative point lies in the area."""
    bbox, epsg, _ = AREAS[area]
    path = _parcel_file(work, rid)
    if path is None:
        raise FileNotFoundError(f"no parcel layer in {rid}")
    crs = pyogrio.read_info(path)["crs"]
    aoi = gpd.GeoSeries([box(*bbox)], crs=4326)
    g = pyogrio.read_dataframe(path, bbox=tuple(aoi.to_crs(crs).total_bounds))
    g.columns = [c if c == "geometry" else c.upper() for c in g.columns]
    g = g.set_crs(crs, allow_override=True).to_crs(epsg)
    g = g[g.geometry.representative_point().within(aoi.to_crs(epsg).iloc[0])]
    return g[["CODE_CULTU", "geometry"]]


def clip(work: Path, jobs: int) -> None:
    """Cut each RPG year down to the four PASTIS tiles."""
    rids = (work / "resources.txt").read_text().split()
    todo = [
        (area, rid)
        for rid in rids
        for area, (_, _, regions) in AREAS.items()
        if _region_year(rid)[0] in regions
    ]
    parts: dict[tuple[str, int], list[gpd.GeoDataFrame]] = {}
    with ProcessPoolExecutor(jobs) as ex:
        futs = {ex.submit(clip_one, work, a, r): (a, r) for a, r in todo}
        for fut, (area, rid) in futs.items():
            parts.setdefault((area, _region_year(rid)[1]), []).append(fut.result())
    for (area, year), gs in sorted(parts.items()):
        (work / "parcels" / area).mkdir(parents=True, exist_ok=True)
        out = pd.concat(gs, ignore_index=True)
        out.to_parquet(work / "parcels" / area / f"{year}.parquet")
        print(f"{area} {year}: {len(out)} parcels", flush=True)


# ---------------------------------------------------------------- windows


def patch_grid(geometry: dict[str, Any], src_crs: CRS) -> tuple[tuple, Projection]:
    """A PASTIS patch's 128x128 grid on its tile's 10 m UTM grid."""
    ring = geometry["coordinates"][0]
    if geometry["type"] == "MultiPolygon":
        ring = ring[0]
    xs, ys = [float(p[0]) for p in ring], [float(p[1]) for p in ring]
    lon, _ = warp_transform(src_crs, CRS.from_epsg(4326), [np.mean(xs)], [np.mean(ys)])
    utm = CRS.from_epsg(32600 + int((lon[0] + 180) // 6) + 1)
    ux, uy = warp_transform(src_crs, utm, xs, ys)
    x0, y0 = round(min(ux) / RES), round(-max(uy) / RES)
    return (x0, y0, x0 + SIZE, y0 + SIZE), Projection(utm, RES, -RES)


def pastis_patches(pastis_dir: Path) -> list[dict[str, Any]]:
    """PASTIS-R patches with 12 months of S2, with split, grid and area."""
    meta = json.loads((pastis_dir / "metadata.geojson").read_text())
    crs_name = meta.get("crs", {}).get("properties", {}).get("name")
    src_crs = CRS.from_user_input(crs_name) if crs_name else CRS.from_epsg(4326)
    out = []
    for f in meta["features"]:
        p = f["properties"]
        months = {str(d)[:6] for d in p["dates-S2"].values()}
        if sum(m in months for m in PASTIS_MONTHS) < 12:
            continue
        bounds, proj = patch_grid(f["geometry"], src_crs)
        x, y = warp_transform(
            proj.crs,
            CRS.from_epsg(4326),
            [(bounds[0] + SIZE / 2) * RES],
            [-(bounds[1] + SIZE / 2) * RES],
        )
        area = next(
            a
            for a, (bb, epsg, _) in AREAS.items()
            if proj.crs.to_epsg() == epsg
            and bb[0] < x[0] < bb[2]
            and bb[1] < y[0] < bb[3]
        )
        out.append(
            dict(
                id=str(p["ID_PATCH"]),
                split=FOLD_SPLIT[int(p["Fold"])],
                bounds=bounds,
                projection=proj,
                area=area,
            )
        )
    return out


def burn(g: gpd.GeoDataFrame, bounds: tuple) -> np.ndarray:
    """RPG class raster on a window grid."""
    x0, y0 = bounds[0] * RES, -bounds[1] * RES
    g = g.iloc[g.sindex.query(box(x0, y0 - SIZE * RES, x0 + SIZE * RES, y0))]
    if not len(g):
        return np.zeros((SIZE, SIZE), np.uint8)
    codes = g.CODE_CULTU.astype(str).str.strip().str.upper()
    v = codes.map(CLASS_MAP).fillna(0).astype(int).values
    return features.rasterize(
        zip(g.geometry, v),
        out_shape=(SIZE, SIZE),
        transform=from_origin(x0, y0, RES, RES),
        fill=0,
        dtype="uint8",
    )


def labels_one(work: Path, year: int, patches: list[dict[str, Any]]) -> int:
    """rpg_labels/<year>.npz: window id -> RPG class raster."""
    out = {}
    for area in AREAS:
        g = gpd.read_parquet(work / "parcels" / area / f"{year}.parquet")
        for p in patches:
            if p["area"] == area:
                out[p["id"]] = burn(g, p["bounds"])
    np.savez_compressed(work / "rpg_labels" / f"{year}.npz", **out)
    return year


def labels(work: Path, pastis_dir: Path, jobs: int) -> None:
    """Rasterize the RPG class for every PASTIS window and year."""
    patches = pastis_patches(pastis_dir)
    (work / "rpg_labels").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(labels_one, work, y, patches) for y in YEARS + [2019]]
        for fut in futs:
            print("labels", fut.result(), flush=True)


def change_stats(work: Path, area: str, patches: list[dict[str, Any]]) -> list[dict]:
    """Crop and changed pixel counts per window and year for one tile.

    Counted on one 10 m grid per tile, snapped to the window footprints in lon/lat (as the
    released dataset was), not on each window's own grid; a window can span 129 rows.
    """
    frames = {
        y: gpd.read_parquet(work / "parcels" / area / f"{y}.parquet")
        for y in YEARS + [2019]
    }
    crs = frames[2019].crs
    fp = pd.concat(
        [
            gpd.GeoSeries(
                [box(b[0] * RES, -b[3] * RES, b[2] * RES, -b[1] * RES)],
                crs=p["projection"].crs,
            ).to_crs(4326)
            for p in patches
            for b in [p["bounds"]]
        ]
    )
    w = gpd.GeoDataFrame(
        {"window": [p["id"] for p in patches], "split": [p["split"] for p in patches]},
        geometry=fp.values,
        crs=4326,
    ).to_crs(crs)
    x0, y0, x1, y1 = frames[2019].total_bounds
    c = w.geometry.centroid
    w = w[(c.x > x0) & (c.x < x1) & (c.y > y0) & (c.y < y1)]
    X0, Y0, X1, Y1 = w.total_bounds
    shape = (int(np.ceil((Y1 - Y0) / RES)), int(np.ceil((X1 - X0) / RES)))
    env = w.union_all().envelope
    cls = {}
    for y, g in frames.items():
        g = g[g.intersects(env)]
        v = g.CODE_CULTU.astype(str).str.strip().str.upper().map(CLASS_MAP).fillna(0)
        cls[y] = features.rasterize(
            zip(g.geometry, v.astype(int).values),
            out_shape=shape,
            transform=from_origin(X0, Y1, RES, RES),
            fill=0,
            dtype="uint8",
        )
    rows = []
    for name, split, geom in zip(w.window, w.split, w.geometry):
        bx0, by0, bx1, by1 = geom.bounds
        r0, c0 = int((Y1 - by1) / RES), int((bx0 - X0) / RES)
        r1, c1 = int(np.ceil((Y1 - by0) / RES)), int(np.ceil((bx1 - X0) / RES))
        a = cls[2019][r0:r1, c0:c1]
        for y in YEARS:
            b = cls[y][r0:r1, c0:c1]
            both = (a > 0) & (b > 0)
            rows.append(
                dict(
                    area=area,
                    window=name,
                    year=y,
                    split=split,
                    crop2019=int((a > 0).sum()),
                    crop_both=int(both.sum()),
                    changed=int((both & (a != b)).sum()),
                    npix=a.size,
                )
            )
    return rows


def select(work: Path, pastis_dir: Path, min_changed: float, jobs: int) -> pd.DataFrame:
    """Pick each window's most-changed year; write selection.csv."""
    patches = pastis_patches(pastis_dir)
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(change_stats, work, area, patches) for area in AREAS]
        d = pd.DataFrame([r for fut in futs for r in fut.result()])
    d.to_csv(work / "change_by_year.csv", index=False)
    d = d[(d.crop2019 >= 0.05 * d.npix) & d.split.isin(["train", "test"])].copy()
    d["frac"] = d.changed / d.crop_both.clip(lower=1)
    best = d.sort_values(["frac", "year"]).groupby("window").tail(1)
    sel = best[best.frac >= min_changed].sort_values("window")
    sel.to_csv(work / "selection.csv", index=False)
    print(f"selected {len(sel)} windows (>= {min_changed:.0%} of crop pixels changed)")
    print(sel.groupby(["year", "split"]).size().unstack(fill_value=0))
    return sel


def _write_label(window: Window, layer: str, label: np.ndarray) -> None:
    GeotiffRasterFormat().encode_raster(
        window.get_raster_dir(layer, ["label"]),
        window.projection,
        window.bounds,
        RasterArray(
            chw_array=label[None],
            time_range=window.time_range,
            metadata=RasterMetadata(),
        ),
    )
    window.mark_layer_completed(layer)


def windows(work: Path, pastis_dir: Path, out: Path) -> None:
    """Create the rslearn dataset: config, windows and label layers (no imagery)."""
    cfg = json.loads(BASE_CONFIG.read_text())
    cfg["layers"] = {
        k: v for k, v in cfg["layers"].items() if k in S2_LAYERS + ["label"]
    }
    cfg["layers"]["label_2019"] = dict(cfg["layers"]["label"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    ds = Dataset(UPath(out))
    patches = {p["id"]: p for p in pastis_patches(pastis_dir)}
    sel = pd.read_csv(work / "selection.csv", dtype={"window": str})
    rpg = {y: dict(np.load(work / "rpg_labels" / f"{y}.npz")) for y in set(sel.year)}

    def official(w: str) -> np.ndarray:
        return np.load(pastis_dir / "ANNOTATIONS" / f"TARGET_{w}.npy")[0].astype(
            np.uint8
        )

    def make(w: str, group: str, name: str, year: int, options: dict) -> Window:
        p = patches[w]
        window = Window(
            storage=ds.storage,
            group=group,
            name=name,
            projection=p["projection"],
            bounds=p["bounds"],
            time_range=(
                datetime(year - 1, 9, 1, tzinfo=UTC),
                datetime(year, 8, 27, tzinfo=UTC),
            ),
            options=options,
        )
        window.save()
        return window

    def pastis_window(w: str) -> None:
        split = patches[w]["split"]
        options = {"split": split, "eval_split": split}
        if split == "test":
            options["bench"] = "ref2019"
        _write_label(make(w, "pastis", w, 2019, options), "label", official(w))

    def changed_window(row: Any) -> None:
        w, year = row.window, int(row.year)
        options = {
            "split": "test",
            "eval_split": "test",
            "bench": f"changed_{row.split}loc",
            "year": str(year),
            "pastis_window": w,
        }
        window = make(w, "changed", f"{w}_{year}", year, options)
        _write_label(window, "label", rpg[year][w])
        _write_label(window, "label_2019", official(w))

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(pastis_window, patches))
        list(ex.map(changed_window, sel.itertuples()))
    print(f"{len(patches)} pastis windows, {len(sel)} changed windows -> {out}")


def _read(path: str) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as f:
        return f.read(1).astype(np.int64)


def _norm(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    a[(a < 0) | (a >= NUM_CLASSES)] = -1
    return a


def scoring(work: Path, out: Path) -> None:
    """Write changed_year_scoring.npz, one row per test window."""
    r19 = dict(np.load(work / "rpg_labels" / "2019.npz"))
    tif = "layers/{}/label/geotiff.tif"
    rows = []
    for d in sorted(glob.glob(f"{out}/windows/changed/*")):
        o = json.load(open(f"{d}/metadata.json"))["options"]
        off = _read(f"{d}/{tif.format('label_2019')}")
        ok = (off >= 1) & (off <= 18) & (r19[o["pastis_window"]] == off)
        rows.append(
            (
                o["bench"],
                o["pastis_window"],
                int(o["year"]),
                _read(f"{d}/{tif.format('label')}"),
                np.where(ok, off, -1),
            )
        )
    for d in sorted(glob.glob(f"{out}/windows/pastis/*")):
        if json.load(open(f"{d}/metadata.json"))["options"].get("bench") == "ref2019":
            lab = _read(f"{d}/{tif.format('label')}")
            rows.append(
                ("ref2019", os.path.basename(d), 2019, lab, np.full_like(lab, -1))
            )
    path = out / "changed_year_scoring.npz"
    np.savez_compressed(
        path,
        label=np.stack([_norm(r[3]) for r in rows]).astype(np.int8),
        label_2019=np.stack([r[4] for r in rows]).astype(np.int8),
        bench=np.array([r[0] for r in rows]),
        year=np.array([r[2] for r in rows], np.int16),
        window=np.array([r[1] for r in rows]),
    )
    print(f"{path}: {len(rows)} test windows")


def main() -> None:
    """Run one build step."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "step", choices=["download", "clip", "labels", "select", "windows", "scoring"]
    )
    ap.add_argument(
        "--work-dir", type=Path, required=True, help="RPG downloads and intermediates"
    )
    ap.add_argument("--out", type=Path, help="output rslearn dataset root")
    ap.add_argument(
        "--pastis-dir",
        type=Path,
        default=Path("/weka/dfive-default/helios/evaluation/PASTIS-R"),
        help="PASTIS-R benchmark directory (metadata.geojson + ANNOTATIONS)",
    )
    ap.add_argument("--min-changed", type=float, default=0.3)
    ap.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args()
    a.work_dir.mkdir(parents=True, exist_ok=True)
    if a.step in ("windows", "scoring") and a.out is None:
        ap.error(f"{a.step} needs --out")
    if a.step == "download":
        download(a.work_dir, a.jobs)
    elif a.step == "clip":
        clip(a.work_dir, a.jobs)
    elif a.step == "labels":
        labels(a.work_dir, a.pastis_dir, a.jobs)
    elif a.step == "select":
        select(a.work_dir, a.pastis_dir, a.min_changed, a.jobs)
    elif a.step == "windows":
        windows(a.work_dir, a.pastis_dir, a.out)
    else:
        scoring(a.work_dir, a.out)


if __name__ == "__main__":
    main()
