"""Per-row land-cover / cropland statistics of a compact crop set (CPU, parallel).

Reads only the stored map modalities of the set (``worldcover``, ``worldcereal``,
``cdl``) and the ``index/present.npy`` flags, and writes one value per stored row to
``<compact_dir>/stats/row_stats.npz`` (row ``i`` = stored row ``i``, the order the lean
loader's ``CompactSource.sample_indices`` index into) plus a distribution summary
(``row_stats_summary.json``). The lean loader's optional per-row sampling weights
(``LeanDataLoaderConfig.row_weights``, ``olmoearth_pretrain.data.row_weights``) read
``crop_frac``.

Per-row arrays (length ``num_rows``): ``crop_frac`` (WorldCover cropland or WorldCereal
temporary crops), ``crop_frac_any`` (also CDL crop codes), ``wc_crop_frac``,
``wcer_tc_frac``, ``wcer_tc_valid_frac``, ``wcer_croptype_frac`` (any WorldCereal
crop-type band), ``wcer_pos_frac`` / ``wcer_valid_frac`` ``[N, 8]`` (per band: yes / not
nodata), ``cdl_crop_frac``, ``cdl_valid_frac``, ``cdl_num_crop_codes`` (distinct CDL crop
codes in the window), ``cdl_top_crop_code`` (most frequent, 0 = none),
``wc_class_frac`` ``[N, 11]`` (``wc_classes`` order), ``wc_nodata_frac``,
``{wc,wcer,cdl}_present``, ``has_croptype_label`` (any CDL crop or WorldCereal crop-type
pixel). Metadata: ``wc_classes``, ``wcer_bands``, ``cdl_crop_codes``, ``build_id``,
``num_rows``, ``stats_version``.

Conventions (raw stored values, see ``research/compact_dataset.md``):

* A modality absent from a sample (``present`` False) is stored as zeros; all of its
  fractions are 0 here.
* ``worldcover``: ESA WorldCover class codes (10 tree, 20 shrub, 30 grass, 40 cropland,
  50 built-up, 60 bare, 70 snow, 80 water, 90 herbaceous wetland, 95 mangrove, 100 moss);
  0 = no data.
* ``worldcereal``: 8 bands of {-1, 0, 100}; -1 = no data (``WORLDCEREAL_NODATA``: the
  product does not cover this pixel / season), 0 = no, 100 = yes. Bands in
  ``Modality.WORLDCEREAL`` order; 0 = annual temporary crops, 2 / 4 / 5 / 7 = crop types
  (maize main / maize second season / spring cereals / winter cereals), 1 / 3 / 6 =
  irrigation.
* ``cdl``: USDA Cropland Data Layer codes (US only); 0 = no data. Crop codes:
  :data:`CDL_CROP_CODES` (1-61 field crops incl. hay, sod, fallow; 66-77 tree crops /
  orchards / vineyards; 204-254 specialty and double crops). Not crop: 62-65, 81-195.

Every fraction is over the 32 x 32 = 1024 pixels of the stored window (so a row with
nodata pixels has fractions summing to less than 1), stored as float32 (exact:
k / 1024).

Usage::

    python scripts/fast_recipe/compact_row_stats.py \
        --compact-dir /weka/dfive-default/josiah/fast_recipe/datasets/fr_c32 --processes 48
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from olmoearth_pretrain.data.constants import WORLDCOVER_CLASSES, Modality

WORLDCOVER_CROPLAND = 40
WORLDCEREAL_TEMPORARY_CROPS = 0
WORLDCEREAL_CROP_TYPE_BANDS = (2, 4, 5, 7)
CDL_CROP_CODES = np.array(
    sorted(set(range(1, 62)) | set(range(66, 78)) | set(range(204, 255))),
    dtype=np.int64,
)
STATS_VERSION = 1


def _crop_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=bool)
    lut[CDL_CROP_CODES] = True
    return lut


def chunk_stats(compact_dir: str, a: int, b: int) -> dict[str, np.ndarray]:
    """Statistics of stored rows ``[a, b)``."""
    with open(os.path.join(compact_dir, "meta.json")) as f:
        meta = json.load(f)
    order = [m["name"] for m in meta["modalities"]]
    present = np.load(os.path.join(compact_dir, "index", "present.npy"), mmap_mode="r")
    present = np.asarray(present[a:b])
    wc_present = present[:, order.index("worldcover")]
    wcer_present = present[:, order.index("worldcereal")]
    cdl_present = present[:, order.index("cdl")]

    def rows(name: str) -> np.ndarray:
        arr = np.load(os.path.join(compact_dir, f"{name}.npy"), mmap_mode="r")
        return np.ascontiguousarray(arr[a:b])

    n = b - a
    # worldcover: [n, H, W, 1, 1] uint8
    wc = rows("worldcover").reshape(n, -1)
    px = wc.shape[1]
    wc = np.where(wc_present[:, None], wc, 0)
    wc_class_frac = (
        np.stack([(wc == c).sum(axis=1) for c in WORLDCOVER_CLASSES], 1) / px
    )
    wc_nodata_frac = np.where(wc_present, (wc == 0).sum(axis=1) / px, 0.0)
    wc_crop = wc == WORLDCOVER_CROPLAND

    # worldcereal: [n, H, W, 1, 8] int8
    wcer = rows("worldcereal").reshape(n, px, -1)
    wcer_ok = wcer_present[:, None, None]
    wcer_pos = (wcer > 0) & wcer_ok
    wcer_valid = (wcer >= 0) & wcer_ok
    wcer_tc = wcer_pos[:, :, WORLDCEREAL_TEMPORARY_CROPS]
    wcer_croptype = wcer_pos[:, :, list(WORLDCEREAL_CROP_TYPE_BANDS)].any(axis=2)

    # cdl: [n, H, W, 1, 1] uint8
    cdl = rows("cdl").reshape(n, -1).astype(np.int64)
    cdl = np.where(cdl_present[:, None], cdl, 0)
    cdl_crop = _crop_lut()[cdl]
    counts = np.zeros((n, 256), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(n), px), cdl.reshape(-1)), 1)
    crop_counts = counts[:, CDL_CROP_CODES]

    crop = wc_crop | wcer_tc
    f32 = np.float32

    def frac(mask: np.ndarray) -> np.ndarray:
        return (mask.sum(axis=1) / px).astype(f32)

    return {
        "crop_frac": frac(crop),
        "crop_frac_any": frac(crop | cdl_crop),
        "wc_crop_frac": frac(wc_crop),
        "wcer_tc_frac": frac(wcer_tc),
        "wcer_tc_valid_frac": frac(wcer_valid[:, :, WORLDCEREAL_TEMPORARY_CROPS]),
        "wcer_croptype_frac": frac(wcer_croptype),
        "wcer_pos_frac": frac(wcer_pos),
        "wcer_valid_frac": frac(wcer_valid),
        "cdl_crop_frac": frac(cdl_crop),
        "cdl_valid_frac": frac(cdl != 0),
        "cdl_num_crop_codes": (crop_counts > 0).sum(axis=1).astype(np.uint8),
        "cdl_top_crop_code": np.where(
            crop_counts.max(axis=1) > 0, CDL_CROP_CODES[crop_counts.argmax(axis=1)], 0
        ).astype(np.uint8),
        "wc_class_frac": wc_class_frac.astype(f32),
        "wc_nodata_frac": wc_nodata_frac.astype(f32),
        "wc_present": wc_present,
        "wcer_present": wcer_present,
        "cdl_present": cdl_present,
        "has_croptype_label": cdl_crop.any(axis=1) | wcer_croptype.any(axis=1),
    }


def _chunk_stats_star(args: tuple[str, int, int]) -> dict[str, np.ndarray]:
    return chunk_stats(*args)


def compute(compact_dir: str, processes: int, chunk_rows: int) -> dict[str, np.ndarray]:
    """Every row's statistics, in stored-row order, plus metadata arrays."""
    with open(os.path.join(compact_dir, "meta.json")) as f:
        meta = json.load(f)
    num_rows = int(meta["num_rows"])
    chunks = [
        (compact_dir, a, min(a + chunk_rows, num_rows))
        for a in range(0, num_rows, chunk_rows)
    ]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        parts = list(pool.map(_chunk_stats_star, chunks))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["wc_classes"] = np.array(WORLDCOVER_CLASSES, dtype=np.int64)
    out["wcer_bands"] = np.array(Modality.WORLDCEREAL.band_order)
    out["cdl_crop_codes"] = CDL_CROP_CODES
    out["stats_version"] = np.array(STATS_VERSION)
    # The lean loader checks these against the set it reads.
    out["build_id"] = np.array(str(meta.get("build_id")))
    out["num_rows"] = np.array(num_rows)
    return out


def summarize(stats: dict[str, np.ndarray], prefix: int | None = None) -> dict:
    """Distribution summary over the first ``prefix`` rows (None: all)."""
    sl = slice(None) if prefix is None else slice(0, prefix)

    def col(name: str) -> np.ndarray:
        return stats[name][sl]

    n = len(col("crop_frac"))
    summary: dict = {"rows": n}
    for name in ("crop_frac", "crop_frac_any", "wc_crop_frac", "wcer_tc_frac"):
        values = col(name)
        summary[name] = {
            "mean": float(values.mean()),
            "frac_rows_gt0": float((values > 0).mean()),
            **{
                f"frac_rows_ge{round(t * 100)}": float((values >= t).mean())
                for t in (0.05, 0.1, 0.25, 0.5, 0.9)
            },
            "quantiles_10_25_50_75_90": [
                float(q) for q in np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
            ],
        }
    summary["frac_rows_cdl_present"] = float(col("cdl_present").mean())
    summary["frac_rows_cdl_crop_ge10"] = float((col("cdl_crop_frac") >= 0.1).mean())
    summary["frac_rows_wcer_croptype_gt0"] = float(
        (col("wcer_croptype_frac") > 0).mean()
    )
    summary["frac_rows_wcer_croptype_ge10"] = float(
        (col("wcer_croptype_frac") >= 0.1).mean()
    )
    summary["frac_rows_has_croptype_label"] = float(col("has_croptype_label").mean())
    summary["frac_rows_wcer_present"] = float(col("wcer_present").mean())
    summary["frac_rows_wcer_tc_valid_all"] = float(
        (col("wcer_tc_valid_frac") >= 1.0).mean()
    )
    summary["frac_rows_wcer_tc_valid_none"] = float(
        (col("wcer_tc_valid_frac") <= 0.0).mean()
    )
    bands = [str(b) for b in stats["wcer_bands"]]
    summary["wcer_band_valid_frac_mean"] = dict(
        zip(bands, [round(float(x), 4) for x in col("wcer_valid_frac").mean(axis=0)])
    )
    summary["wcer_band_pos_frac_mean"] = dict(
        zip(bands, [round(float(x), 4) for x in col("wcer_pos_frac").mean(axis=0)])
    )
    classes = [str(c) for c in stats["wc_classes"]]
    summary["wc_class_frac_mean"] = dict(
        zip(classes, [round(float(x), 4) for x in col("wc_class_frac").mean(axis=0)])
    )
    dominant = np.bincount(col("wc_class_frac").argmax(axis=1), minlength=len(classes))
    summary["wc_dominant_class_row_share"] = dict(
        zip(classes, [round(float(x), 4) for x in dominant / n])
    )
    # The two cropland sources on rows where both have full data.
    both = col("wc_present") & (col("wcer_tc_valid_frac") >= 1.0)
    wc10 = col("wc_crop_frac")[both] >= 0.1
    tc10 = col("wcer_tc_frac")[both] >= 0.1
    summary["wc_vs_wcer_tc_ge10_rows"] = {
        "rows": int(both.sum()),
        "both": float((wc10 & tc10).mean()),
        "wc_only": float((wc10 & ~tc10).mean()),
        "wcer_only": float((~wc10 & tc10).mean()),
        "neither": float((~wc10 & ~tc10).mean()),
    }
    cdl_rows = col("cdl_present")
    if cdl_rows.any():
        top = col("cdl_top_crop_code")[cdl_rows]
        codes, counts = np.unique(top[top > 0], return_counts=True)
        order = np.argsort(-counts)[:10]
        summary["cdl_top_crop_code_rows_top10"] = {
            str(int(codes[i])): int(counts[i]) for i in order
        }
    return summary


def main() -> None:
    """Compute, save and summarize."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--compact-dir", required=True)
    parser.add_argument("--processes", type=int, default=48)
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument(
        "--out", default=None, help="default: <compact-dir>/stats/row_stats.npz"
    )
    parser.add_argument("--prefix", type=int, default=200_000)
    args = parser.parse_args()
    out = args.out or os.path.join(args.compact_dir, "stats", "row_stats.npz")
    start = time.monotonic()
    stats = compute(args.compact_dir, args.processes, args.chunk_rows)
    elapsed = time.monotonic() - start
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[: -len(".npz")] + ".tmp.npz"
    np.savez(tmp, **stats)
    os.replace(tmp, out)
    summary = {
        "compact_dir": args.compact_dir,
        "out": out,
        "seconds": round(elapsed, 1),
        "processes": args.processes,
        f"first_{args.prefix}": summarize(stats, args.prefix),
        "all": summarize(stats),
    }
    summary_path = out[: -len(".npz")] + "_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
