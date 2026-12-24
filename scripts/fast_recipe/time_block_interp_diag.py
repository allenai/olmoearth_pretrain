"""CPU diagnostic: how well does linear interpolation in time fill the decoded months?

For ``FR_LEAN_TIME_BLOCK`` (``research/crop_temporal_levers.md`` #4). In time mode the
``random_time_with_decode`` masking encodes a random ``ceil(n_t / 2)`` of a sample's
months and decodes the rest, so decoded months sit between visible ones. This reads
rows of the compact crop set and, per multitemporal modality, predicts each decoded
month of every pixel by linear interpolation in time of the same pixel's visible months
(constant extrapolation past the first/last visible month, as ``np.interp``), for:

* ``random``: the current interleaved random split;
* ``block<k>``: the decoded months as alternating blocks of ``k`` months with a random
  phase, clipped at the timeline's ends, with the same split counts (the rule of
  ``GpuBatchAssembler._time_block_keys``).

Each modality is split on its own months with data (12 monthly slots per row). Values
are normalized as the lean GPU assembly normalizes them (per band, ``(x - lo) / (hi -
lo)``). Two variants:

* ``all``: every decoded pixel-month, interpolated from every visible one;
* ``clear``: optical pixel-months with blue surface reflectance above 0.2 (Sentinel-2
  B02 > 2000; Landsat B2 > 14545 in Collection 2 DN) count as cloud/snow and are left
  out, both as inputs and as targets (Sentinel-1: the same as ``all``).

Scores, per modality (and per S1 band), at pixel level and on 4x4-pixel means (a
4x4 cell is clear if all its pixels are):

* ``r2``: ``1 - SSE / SST`` over the decoded values, SST around each band's mean of the
  decoded values (between-sample variance included);
* ``r2_anom``: ``1 - SSE / sum (x - the pixel's mean over all its months)^2``: the share
  of the within-pixel temporal variation at the decoded months that interpolation
  explains;
* ``skill_vs_mean``: ``1 - SSE / SSE(the mean of the pixel's visible months)``.

Usage: ``python time_block_interp_diag.py --rows 3000 --out <json>``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.train.lean.gpu_batch import normalization_bounds

COMPACT = "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32"
MODALITIES = ("sentinel2_l2a", "sentinel1", "landsat")
# Blue band and its raw value at 0.2 surface reflectance (cloud/snow test).
BRIGHT = {"sentinel2_l2a": ("B02", 2000.0), "landsat": ("B2", (0.2 + 0.2) / 2.75e-5)}


def random_split(valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """[N, T] encode mask: a random ceil(n/2) of each row's valid months."""
    keys = np.where(valid, rng.random(valid.shape), 2.0)
    rank = keys.argsort(1).argsort(1)
    n_enc = np.ceil(valid.sum(1) * 0.5).astype(int)
    return valid & (rank < n_enc[:, None])


def block_split(valid: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """[N, T] encode mask: decode alternating k-month blocks (random phase), same counts.

    Mirrors ``GpuBatchAssembler._time_block_keys``: phase ``(t + off) mod 2k`` with
    ``off`` uniform in ``[0, 2k)``; phases ``>= k`` are decode blocks. The ``n_enc``
    lowest keys encode; within a class the order is by position in the block (decode
    blocks give up their last months first; the months right after a decode block are
    the first encode months to be decoded), ties by a uniform draw.
    """
    n, t = valid.shape
    u = rng.random((n, t))
    off = np.floor(rng.random(n) * 2 * k).astype(int)
    phase = (np.arange(t)[None, :] + off[:, None]) % (2 * k)
    dec_block = phase >= k
    pos = np.where(dec_block, phase - k, phase)
    keys = (dec_block + (k - 1 - pos + u) / k) / 2
    keys = np.where(valid, keys, 2.0)
    rank = keys.argsort(1).argsort(1)
    n_enc = np.ceil(valid.sum(1) * 0.5).astype(int)
    return valid & (rank < n_enc[:, None])


def interpolate(x: np.ndarray, vis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation in time of ``x`` [N, P, T, C] from the ``vis`` [N, P, T] months.

    Returns the prediction for every month and whether the pixel has any visible month.
    """
    t = vis.shape[-1]
    idx = np.arange(t)
    prev = np.maximum.accumulate(np.where(vis, idx, -1), axis=-1)
    nxt = np.minimum.accumulate(np.where(vis, idx, t)[..., ::-1], axis=-1)[..., ::-1]
    has_prev, has_next = prev >= 0, nxt < t
    p = np.clip(prev, 0, t - 1)
    q = np.clip(nxt, 0, t - 1)
    xp = np.take_along_axis(x, p[..., None], axis=2)
    xq = np.take_along_axis(x, q[..., None], axis=2)
    span = np.maximum(q - p, 1)
    f = np.where(has_prev & has_next, (idx - p) / span, np.where(has_prev, 0.0, 1.0))
    pred = (1 - f[..., None]) * xp + f[..., None] * xq
    return pred.astype(np.float32), vis.any(-1)


class Acc:
    """Running sums for the three scores, per band."""

    def __init__(self, c: int) -> None:
        """Start empty for ``c`` bands."""
        self.sse = np.zeros(c)
        self.sse_anom = np.zeros(c)
        self.sse_const = np.zeros(c)
        self.n = 0.0
        self.s1 = np.zeros(c)
        self.s2 = np.zeros(c)

    def add(self, x: np.ndarray, vis: np.ndarray, target: np.ndarray, ok: np.ndarray):
        """``x`` [N, P, T, C]; ``vis``/``target``/``ok`` (usable months) [N, P, T]."""
        pred, any_vis = interpolate(x, vis)
        target = target & any_vis[..., None]
        v = vis[..., None].astype(np.float32)
        o = ok[..., None].astype(np.float32)
        vis_mean = (x * v).sum(2, keepdims=True) / np.maximum(
            v.sum(2, keepdims=True), 1
        )
        all_mean = (x * o).sum(2, keepdims=True) / np.maximum(
            o.sum(2, keepdims=True), 1
        )
        d = target[..., None].astype(np.float64)
        self.sse += (((pred - x) ** 2) * d).sum((0, 1, 2))
        self.sse_anom += (((x - all_mean) ** 2) * d).sum((0, 1, 2))
        self.sse_const += (((vis_mean - x) ** 2) * d).sum((0, 1, 2))
        self.n += float(target.sum())
        self.s1 += (x * d).sum((0, 1, 2))
        self.s2 += ((x.astype(np.float64) ** 2) * d).sum((0, 1, 2))

    def scores(self, bands: slice | None = None) -> dict[str, float]:
        """The pooled scores (over ``bands``, default all)."""
        sl = bands if bands is not None else slice(None)
        sst = (self.s2 - self.s1**2 / max(self.n, 1))[sl].sum()
        sse = self.sse[sl].sum()
        return {
            "r2": float(1 - sse / sst),
            "r2_anom": float(1 - sse / self.sse_anom[sl].sum()),
            "skill_vs_mean": float(1 - sse / self.sse_const[sl].sum()),
            "decoded_pixel_months": self.n,
        }


def gap_lengths(decode: np.ndarray) -> list[int]:
    """Lengths of the runs of consecutive decoded months, over the rows of ``decode``."""
    gaps = []
    for row in decode:
        run = 0
        for v in row:
            if v:
                run += 1
            elif run:
                gaps.append(run)
                run = 0
        if run:
            gaps.append(run)
    return gaps


def main() -> None:
    """Run the diagnostic and write a JSON of the scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--chunk", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blocks", default="1,2,3,4,6")
    parser.add_argument("--stride", type=int, default=2, help="pixel subsampling")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    index = Path(COMPACT) / "index"
    filled = np.load(index / "filled.npy", mmap_mode="r")
    has_mask = np.load(index / "has_mask.npy", mmap_mode="r")
    present = np.load(index / "present.npy", mmap_mode="r")
    meta = json.loads((Path(COMPACT) / "meta.json").read_text())
    names = [m["name"] for m in meta["modalities"]]
    rows = np.sort(rng.choice(filled.shape[0], size=args.rows, replace=False))
    blocks = [int(b) for b in args.blocks.split(",") if b]
    schemes = ["random"] + [f"block{k}" for k in blocks]
    arrays = {m: np.load(Path(COMPACT) / f"{m}.npy", mmap_mode="r") for m in MODALITIES}
    acc: dict[tuple[str, str, str, str], Acc] = {}
    gaps: dict[str, list[int]] = {s: [] for s in schemes}
    bright_frac: dict[str, list[float]] = {m: [] for m in BRIGHT}
    start = time.time()
    for c0 in range(0, len(rows), args.chunk):
        chunk = rows[c0 : c0 + args.chunk]
        for j, m in enumerate(MODALITIES):
            pres = present[chunk, names.index(m)]
            fill = np.where(has_mask[chunk, j][:, None], filled[chunk, j], True)
            valid = pres[:, None] & fill  # [N, T]
            keep = valid.sum(1) >= 2
            if not keep.any():
                continue
            valid = valid[keep]
            raw = np.stack([np.asarray(arrays[m][r]) for r in chunk[keep]])
            raw = raw.astype(np.float32)  # [N, 32, 32, T, C]
            lo, hi = normalization_bounds(m)
            x = ((raw - lo) / (hi - lo)).astype(np.float32)
            n, h, w, t, c = x.shape
            if m in BRIGHT:
                band, level = BRIGHT[m]
                clear = raw[..., Modality.get(m).band_order.index(band)] <= level
                dark = (~clear & valid[:, None, None, :]).sum()
                bright_frac[m].append(float(dark / (valid.sum() * h * w)))
            else:
                clear = np.ones((n, h, w, t), dtype=bool)
            s = args.stride
            pix = x[:, ::s, ::s].reshape(n, -1, t, c)
            pix_clear = clear[:, ::s, ::s].reshape(n, -1, t)
            patch = (
                x.reshape(n, h // 4, 4, w // 4, 4, t, c)
                .mean((2, 4))
                .reshape(n, -1, t, c)
            )
            patch_clear = clear.reshape(n, h // 4, 4, w // 4, 4, t).all((2, 4))
            patch_clear = patch_clear.reshape(n, -1, t)
            for si, scheme in enumerate(schemes):
                srng = np.random.default_rng([args.seed, c0, j, si])
                if scheme == "random":
                    encode = random_split(valid, srng)
                else:
                    encode = block_split(valid, int(scheme[5:]), srng)
                decode = valid & ~encode
                if j == 0:
                    gaps[scheme] += gap_lengths(decode)
                for level_name, values, cl in (
                    ("pixel", pix, pix_clear),
                    ("patch4", patch, patch_clear),
                ):
                    p = values.shape[1]
                    enc_p = np.broadcast_to(encode[:, None], (n, p, t))
                    dec_p = np.broadcast_to(decode[:, None], (n, p, t))
                    ok_p = np.broadcast_to(valid[:, None], (n, p, t))
                    for variant in ("all", "clear"):
                        if variant == "clear" and m not in BRIGHT:
                            continue
                        mask = cl if variant == "clear" else True
                        key = (m, level_name, variant, scheme)
                        if key not in acc:
                            acc[key] = Acc(c)
                        acc[key].add(values, enc_p & mask, dec_p & mask, ok_p & mask)
        print(f"{c0 + len(chunk)} rows, {time.time() - start:.0f} s", flush=True)
    out: dict[str, dict] = {}
    for (m, level_name, variant, scheme), a in acc.items():
        entry = out.setdefault(m, {}).setdefault(level_name, {}).setdefault(variant, {})
        entry[scheme] = a.scores()
        if m == "sentinel1":
            entry[scheme]["vv"] = a.scores(slice(0, 1))
            entry[scheme]["vh"] = a.scores(slice(1, 2))
    out["_gaps"] = {
        s: {
            "mean_run_months": float(np.mean(g)),
            "run_hist": np.bincount(g).tolist(),
        }
        for s, g in gaps.items()
    }
    out["_meta"] = {
        "rows": int(len(rows)),
        "seed": args.seed,
        "stride": args.stride,
        "compact": COMPACT,
        "bright_fraction": {m: float(np.mean(v)) for m, v in bright_frac.items() if v},
        "seconds": round(time.time() - start, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for m in MODALITIES:
        for level_name in ("pixel", "patch4"):
            for variant, entry in out[m][level_name].items():
                cells = [
                    f"{s} {v['r2']:.3f}/{v['r2_anom']:.3f}/{v['skill_vs_mean']:.3f}"
                    for s, v in entry.items()
                ]
                print(f"{m} {level_name} {variant}: " + " | ".join(cells))
    print(json.dumps(out["_gaps"]))
    print(json.dumps(out["_meta"]))


if __name__ == "__main__":
    main()
