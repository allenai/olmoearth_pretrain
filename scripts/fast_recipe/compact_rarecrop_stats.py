"""Per-row rare fine-crop statistics of a compact crop set (CPU), for ``rarecrop`` row weights.

Reads only the set's stored ``cdl`` layer and ``index/present.npy`` and writes, next to
``row_stats.npz``, ``<compact_dir>/stats/rarecrop_stats.npz`` (row ``i`` = stored row
``i``, the order the lean loader's ``CompactSource.sample_indices`` index into) plus a
summary (``rarecrop_stats_summary.json``). The lean loader's ``rarecrop[<k>]`` scheme
(``olmoearth_pretrain.data.row_weights``) reads ``rare_frac`` and ``rare_score``; the
CDL class balance of the supervision head (``FR_SUP_CLASS_BALANCE``,
``recipe_common.apply_sup_class_balance``) reads ``cdl_code_px``.

The rare groups are :data:`olmoearth_pretrain.data.row_weights.RARE_CROP_GROUPS`: the CDL
codes closest to the PASTIS and Canada eval classes that carry the crop gap (orchards,
grapes, fruits/vegetables, berries, sorghum, sunflower, barley, triticale, other small
grains, pulses, other crops). WorldCereal's crop-type bands (maize, spring / winter
cereals) are too coarse to tell these classes apart, and WorldCover / OpenStreetMap have
no crop types, so only CDL (US rows) carries them.

Per-row arrays (length ``num_rows``; fractions over the 32 x 32 stored window, exact
``k / 1024`` in float32; 0 when CDL is absent):

* ``rare_group_frac`` ``[N, G]``: pixel fraction of each group (``group_names`` order);
* ``rare_frac``: their sum (pixels in any rare group);
* ``rare_score``: ``sum_g rare_group_frac[:, g] * group_factor[g]``, with
  ``group_factor = sqrt(F / F_g)``, ``F_g`` the group's pixel count over all rows and
  ``F`` all groups' (inverse square-root frequency; the rarest group counts most).

Per-set arrays: ``group_names``, ``group_px`` / ``group_rows`` / ``group_rows_ge1pct`` /
``group_rows_ge10pct`` ``[G]`` (pixels; rows with any, >= 1 %, >= 10 % of the window),
``group_factor`` ``[G]``, ``code_group`` ``[256]`` (group of each CDL code, -1 = none),
``cdl_code_px`` / ``cdl_code_rows`` ``[256]`` (pixels / rows with any, per CDL code over
the rows where CDL is present); metadata ``build_id`` (checked by the loader),
``num_rows``, ``stats_version``.

Usage::

    python scripts/fast_recipe/compact_rarecrop_stats.py \
        --compact-dir /weka/dfive-default/josiah/fast_recipe/datasets/fr_c32
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from olmoearth_pretrain.data.row_weights import (
    RARE_CROP_GROUPS,
    RARE_STATS_NAME,
    RowSampler,
    RowWeightScheme,
    rare_code_groups,
    rare_repeats,
)

STATS_VERSION = 1
# Rows of the CDL layer read at a time (1 KiB each).
CHUNK_ROWS = 16384


def compute(compact_dir: str, chunk_rows: int = CHUNK_ROWS) -> dict[str, np.ndarray]:
    """Every row's rare-crop statistics, in stored-row order, plus per-set arrays."""
    with open(os.path.join(compact_dir, "meta.json")) as f:
        meta = json.load(f)
    order = [m["name"] for m in meta["modalities"]]
    num_rows = int(meta["num_rows"])
    present = np.load(os.path.join(compact_dir, "index", "present.npy"), mmap_mode="r")
    cdl_present = np.asarray(present[:, order.index("cdl")], dtype=bool)
    cdl = np.load(os.path.join(compact_dir, "cdl.npy"), mmap_mode="r")
    lut = rare_code_groups()
    num_groups = len(RARE_CROP_GROUPS)
    group_count = np.zeros((num_rows, num_groups), dtype=np.int32)
    code_px = np.zeros(256, dtype=np.int64)
    code_rows = np.zeros(256, dtype=np.int64)
    px = None
    rows = np.flatnonzero(cdl_present)
    for a in range(0, len(rows), chunk_rows):
        idx = rows[a : a + chunk_rows]
        codes = np.asarray(cdl[idx]).reshape(len(idx), -1).astype(np.int64)
        px = codes.shape[1]
        offsets = (np.arange(len(idx))[:, None] * 256 + codes).ravel()
        counts = np.bincount(offsets, minlength=len(idx) * 256).reshape(len(idx), 256)
        code_px += counts.sum(axis=0)
        code_rows += (counts > 0).sum(axis=0)
        for g in range(num_groups):
            group_count[idx, g] = counts[:, lut == g].sum(axis=1)
    if px is None:  # no CDL row: the stored window size from the array
        px = int(np.prod(cdl.shape[1:]))
    group_px = group_count.sum(axis=0).astype(np.int64)
    total = max(int(group_px.sum()), 1)
    # A group with no pixel never contributes; give it the largest finite factor.
    factor = np.sqrt(total / np.maximum(group_px, 1)).astype(np.float32)
    group_frac = (group_count / px).astype(np.float32)
    return {
        "rare_group_frac": group_frac,
        "rare_frac": (group_count.sum(axis=1) / px).astype(np.float32),
        "rare_score": (group_frac * factor).sum(axis=1).astype(np.float32),
        "group_names": np.array(list(RARE_CROP_GROUPS)),
        "group_px": group_px,
        "group_rows": (group_count > 0).sum(axis=0).astype(np.int64),
        "group_rows_ge1pct": (group_count >= 0.01 * px).sum(axis=0).astype(np.int64),
        "group_rows_ge10pct": (group_count >= 0.1 * px).sum(axis=0).astype(np.int64),
        "group_factor": factor,
        "code_group": lut,
        "cdl_code_px": code_px,
        "cdl_code_rows": code_rows,
        "cdl_rows": np.array(len(rows)),
        "window_px": np.array(px),
        "stats_version": np.array(STATS_VERSION),
        "build_id": np.array(str(meta.get("build_id"))),
        "num_rows": np.array(num_rows),
    }


def scheme_expectation(
    score: np.ndarray, rare_frac: np.ndarray, repeat: int, saturation: float
) -> dict:
    """What ``rarecrop<repeat>`` does over these rows (one epoch, exact)."""
    repeats = rare_repeats(score, repeat, saturation)
    sampler = RowSampler(
        RowWeightScheme(f"rarecrop{repeat}", rare_repeat=repeat),
        rare_frac,
        threshold=saturation,
        batch_size=1,
        repeats=repeats,
    )
    share, mean = sampler.expected()
    any_rare = rare_frac > 0
    return {
        "upweighted_rows": int((repeats > 1).sum()),
        "rows_by_draws": {
            str(k): int(v) for k, v in enumerate(np.bincount(repeats)) if k and v
        },
        "epoch_rows": sampler.epoch_rows,
        "share_of_draws_upweighted_rows": round(share, 5),
        "share_of_draws_any_rare_rows": round(
            float(repeats[any_rare].sum() / repeats.sum()), 5
        ),
        "mean_rare_frac_of_draws": round(mean, 6),
    }


def summarize(stats: dict[str, np.ndarray], prefix: int | None = None) -> dict:
    """Counts over the first ``prefix`` rows (None: all)."""
    sl = slice(None) if prefix is None else slice(0, prefix)
    group_frac = stats["rare_group_frac"][sl]
    rare_frac = stats["rare_frac"][sl]
    score = stats["rare_score"][sl]
    n = len(rare_frac)
    groups = {}
    for g, name in enumerate(stats["group_names"]):
        f = group_frac[:, g]
        groups[str(name)] = {
            "rows_any": int((f > 0).sum()),
            "rows_any_pct": round(100 * float((f > 0).mean()), 4),
            "rows_ge1pct": int((f >= 0.01).sum()),
            "rows_ge10pct": int((f >= 0.1).sum()),
            "rows_ge10pct_pct": round(100 * float((f >= 0.1).mean()), 4),
            "pixel_share_of_all_pct": round(100 * float(f.mean()), 5),
            "full_row_equivalents": round(float(f.sum()), 1),
            "group_factor": round(float(stats["group_factor"][g]), 3),
        }
    return {
        "rows": n,
        "any_rare": {
            "rows_any": int((rare_frac > 0).sum()),
            "rows_any_pct": round(100 * float((rare_frac > 0).mean()), 4),
            "rows_ge1pct": int((rare_frac >= 0.01).sum()),
            "rows_ge10pct": int((rare_frac >= 0.1).sum()),
            "rows_ge10pct_pct": round(100 * float((rare_frac >= 0.1).mean()), 4),
            "pixel_share_of_all_pct": round(100 * float(rare_frac.mean()), 5),
        },
        "groups": groups,
        "rarecrop_schemes_saturation_0.1": {
            f"rarecrop{k}": scheme_expectation(score, rare_frac, k, 0.1)
            for k in (2, 4, 8, 16)
        },
    }


def main() -> None:
    """Compute, save and summarize."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--compact-dir", required=True)
    parser.add_argument(
        "--out", default=None, help=f"default: <dir>/stats/{RARE_STATS_NAME}"
    )
    parser.add_argument("--prefix", type=int, default=200_000)
    args = parser.parse_args()
    out = args.out or os.path.join(args.compact_dir, "stats", RARE_STATS_NAME)
    start = time.monotonic()
    stats = compute(args.compact_dir)
    elapsed = time.monotonic() - start
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[: -len(".npz")] + ".tmp.npz"
    np.savez(tmp, **stats)
    os.replace(tmp, out)
    code_px = stats["cdl_code_px"]
    summary = {
        "compact_dir": args.compact_dir,
        "out": out,
        "seconds": round(elapsed, 1),
        "cdl_rows": int(stats["cdl_rows"]),
        "cdl_pixels": int(code_px.sum()),
        "cdl_code_pixel_share_pct": {
            str(c): round(100 * float(code_px[c] / max(code_px.sum(), 1)), 5)
            for c in np.argsort(-code_px)
            if code_px[c]
        },
        "cdl_code_rows": {
            str(c): int(stats["cdl_code_rows"][c])
            for c in np.argsort(-code_px)
            if code_px[c]
        },
        f"first_{args.prefix}": summarize(stats, args.prefix),
        "all": summarize(stats),
    }
    summary_path = out[: -len(".npz")] + "_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("out", "seconds", "all")}, indent=1))


if __name__ == "__main__":
    main()
