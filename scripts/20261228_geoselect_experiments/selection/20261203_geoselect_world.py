"""GeoSelect (Astruc et al., arXiv 2611.41412) over the whole world, from the OlmoEarth v1.3
320 m UTM pyramid, at the granularity of our pretraining export windows.

Our export windows are 256 px x 10 m = 2,560 m on the UTM grid, and the store/pyramid grid
origin (x=0, y=9,502,720) is a whole number of windows from it, so every candidate window is
exactly an 8x8 block of 320 m pyramid cells. A candidate = (zone, window row, window col, year).

STAGE=eps       per-feature eps_d = median over windows of the per-window std of that feature
                (GeoSelect Eq. 2), from a sample of zones/years.
STAGE=features  per window-year: f = L2-normalised mean over its valid cells (first DIMS dims),
                L = 1/2 sum_d log(1 + var_d / eps_d^2) across the window's cells (Eq. 3),
                n_valid; windows with < MIN_VALID of 64 cells are dropped.
STAGE=select    k-means on f (K = N / PER_CLUSTER); SemDeDup budgets (Eq. 7-8): within each
                cluster order by decreasing distance to centroid, m_i = max cos to predecessors,
                one global threshold so sum_c B_c = BUDGET; within each cluster keep the B_c
                largest S_i = log G_i / IQR(log G) + L_i / IQR(L), G_i = 1 - max cos to members
                with larger L (2 if none) (Eqs. 4-6). Also a uniform-random control of equal size.
STAGE=compare   map current pretraining windows (h5 latlon = window centre; 4 quadrant files
                per window) onto candidate windows by (zone, row, col, year) and compare
                current vs GeoSelect vs random on latitude, year, cluster shares, L, redundancy.
Env: PYR (pyramid root), OUT, ZONES (e.g. "37" or "1-60"), YEARS, DIMS (64), MIN_VALID (48),
     BUDGET (or BUDGET_FRAC), PER_CLUSTER (400), CUR_SCORES (current-set id/lat/lon/year parquet).
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

PYR = os.environ.get("PYR", "/weka/dfive-default/gabrielt/olmoearth_pyramid")
OUT = os.environ["OUT"]
STAGE = os.environ["STAGE"]
DIMS = int(os.environ.get("DIMS", "64"))
MIN_VALID = int(os.environ.get("MIN_VALID", "48"))
PER_CLUSTER = int(os.environ.get("PER_CLUSTER", "400"))
CELLS = 8  # 320 m cells per 2,560 m window side
SHARD = int(
    os.environ.get("SHARD", "2048")
)  # pyramid shard edge, in cells (override only for tests)
Y0 = 9502720.0
WIN_M = 2560.0
CUR_SCORES = os.environ.get(
    "CUR_SCORES",
    "/weka/dfive-default/gabrielt/coverage_diag/diversity_analysis/scores_compact.parquet",
)


def parse_range(s, lo, hi):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [x for x in out if lo <= x <= hi]


ZONES = parse_range(os.environ.get("ZONES", "1-60"), 1, 60)
YEARS = parse_range(os.environ.get("YEARS", "2017-2025"), 2017, 2025)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def open_level(year: int, zone: int):
    import zarr

    p = os.path.join(PYR, str(year), "utm.zarr")
    try:
        return zarr.open_group(p, mode="r")[f"utm{zone:02d}"]["emb_320m"]
    except Exception:  # noqa: BLE001
        return None


def dequant(q: np.ndarray) -> np.ndarray:
    v = q.astype(np.float32)
    return (np.abs(v) / 127.5) ** 2.0 * np.sign(v)


def iter_window_blocks(year: int, zone: int):
    """Yield (row0_win, col0_win, valid[nr,nc,64], vals[nr,nc,64,DIMS]) per present shard."""
    arr = open_level(year, zone)
    if arr is None:
        return
    _, _, H, W = arr.shape
    shard_dir = os.path.join(
        PYR, str(year), "utm.zarr", f"utm{zone:02d}", "emb_320m", "c", "0", "0"
    )
    for sy in range(0, H, SHARD):
        for sx in range(0, W, SHARD):
            if not os.path.exists(
                os.path.join(shard_dir, str(sy // SHARD), str(sx // SHARD))
            ):
                continue  # ocean-only shard, never written
            q = np.asarray(
                arr[0, 0:DIMS, sy : sy + SHARD, sx : sx + SHARD]
            )  # (D, h, w) int8
            D, h, w = q.shape
            h8, w8 = h // CELLS * CELLS, w // CELLS * CELLS
            q = q[:, :h8, :w8]
            valid = ~(q == -128).any(0)  # cell valid iff all dims present
            nr, nc = h8 // CELLS, w8 // CELLS
            vb = (
                valid.reshape(nr, CELLS, nc, CELLS)
                .transpose(0, 2, 1, 3)
                .reshape(nr, nc, CELLS * CELLS)
            )
            keep = vb.sum(-1) >= MIN_VALID
            if not keep.any():
                continue
            v = (
                dequant(q)
                .reshape(D, nr, CELLS, nc, CELLS)
                .transpose(1, 3, 2, 4, 0)
                .reshape(nr, nc, CELLS * CELLS, D)
            )
            yield sy // CELLS, sx // CELLS, vb, v, keep


def window_stats(vb, v, keep):
    rr, cc = np.nonzero(keep)
    m = vb[rr, cc][..., None]  # (n, 64, 1)
    x = v[rr, cc]  # (n, 64, D)
    n = m.sum(1)  # (n, 1)
    mean = (x * m).sum(1) / n
    var = (((x - mean[:, None, :]) ** 2) * m).sum(1) / n
    return rr, cc, n[:, 0], mean, var


def zone_latlon(zone, rows, cols):
    from pyproj import Transformer

    x = cols * WIN_M + WIN_M / 2
    y = Y0 - (rows * WIN_M + WIN_M / 2)
    lon, lat = Transformer.from_crs(
        f"EPSG:326{zone:02d}", 4326, always_xy=True
    ).transform(x, y)
    return np.asarray(lat), np.asarray(lon)


def stage_eps():
    rng = np.random.default_rng(0)
    stds = []
    for zone in ZONES:
        for year in YEARS:
            for _, _, vb, v, keep in iter_window_blocks(year, zone):
                rr, cc, n, mean, var = window_stats(vb, v, keep)
                take = rng.choice(len(rr), size=min(len(rr), 2000), replace=False)
                stds.append(np.sqrt(var[take]))
        log(f"eps: zone {zone} done, {sum(len(s) for s in stds)} windows sampled")
    eps = np.median(np.concatenate(stds), axis=0)
    np.save(os.path.join(OUT, "eps.npy"), eps)
    log("eps saved; median eps", float(np.median(eps)))


def stage_features():
    eps = np.load(os.path.join(OUT, "eps.npy"))
    os.makedirs(os.path.join(OUT, "features"), exist_ok=True)
    for zone in ZONES:
        for year in YEARS:
            path = os.path.join(OUT, "features", f"utm{zone:02d}_{year}.parquet")
            if os.path.exists(path):
                continue
            t0, parts = time.time(), []
            for r0, c0, vb, v, keep in iter_window_blocks(year, zone):
                rr, cc, n, mean, var = window_stats(vb, v, keep)
                L = 0.5 * np.log1p(var / (eps[None, :] ** 2)).sum(1)
                f = mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-8)
                parts.append(
                    pd.DataFrame(
                        {
                            "zone": zone,
                            "year": year,
                            "row": (rr + r0).astype(np.int32),
                            "col": (cc + c0).astype(np.int32),
                            "n_valid": n.astype(np.int16),
                            "L": L.astype(np.float32),
                            "f": [b.tobytes() for b in f.astype(np.float16)],
                        }
                    )
                )
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            if len(df):
                df["lat"], df["lon"] = zone_latlon(
                    zone, df.row.values, df["col"].values
                )
                # zone groups overlap their neighbours; keep each window only in its nominal
                # 6-degree band so overlap windows are not candidates twice
                lo = (zone - 1) * 6 - 180
                df = df[(df.lon >= lo) & (df.lon < lo + 6)].reset_index(drop=True)
            df.to_parquet(path + ".part")
            os.replace(path + ".part", path)
            log(
                f"features utm{zone:02d} {year}: {len(df)} windows, {time.time() - t0:.0f}s"
            )


def load_features():
    """Metadata frame + float16 feature matrix, filled file by file (global scale: ~210M rows)."""
    import pyarrow.parquet as pq

    paths = [
        os.path.join(OUT, "features", f"utm{z:02d}_{y}.parquet")
        for z in ZONES
        for y in YEARS
    ]
    paths = [p for p in paths if os.path.exists(p)]
    sizes = [pq.ParquetFile(p).metadata.num_rows for p in paths]
    N = int(sum(sizes))
    F = np.empty((N, DIMS), np.float16)
    metas, o = [], 0
    for p, n in zip(paths, sizes):
        if n == 0:
            continue
        d = pd.read_parquet(p)
        F[o : o + n] = np.frombuffer(b"".join(d.f.values), dtype=np.float16).reshape(
            n, DIMS
        )
        metas.append(d.drop(columns="f"))
        o += n
    log(f"loaded {N} window-years from {len(paths)} files")
    return pd.concat(metas, ignore_index=True), F


def geoselect(F, L, budget, seed=42):
    N, D = F.shape
    # Every cluster keeps at least its first member, so K must be well below the budget or
    # the method degenerates to one-per-cluster. The paper runs ~4 slots per cluster
    # (22k picks / 5,786 clusters at 1%), so K defaults to budget / SLOTS_PER_CLUSTER.
    K = max(1, budget // int(os.environ.get("SLOTS_PER_CLUSTER", "4")))
    train_per = int(os.environ.get("TRAIN_PER_CENTROID", "128"))
    rng = np.random.default_rng(seed)
    tr = (
        rng.choice(N, size=min(N, K * train_per), replace=False)
        if N > K * train_per
        else np.arange(N)
    )
    try:
        import torch

        use_torch = (
            torch.cuda.is_available() or os.environ.get("GEOSELECT_TORCH_CPU") == "1"
        )  # CPU: tests only
    except ImportError:
        use_torch = False
    log(
        f"k-means: N={N} D={D} K={K} train={len(tr)} backend={('torch-' + ('cuda' if torch.cuda.is_available() else 'cpu')) if use_torch else 'faiss-cpu'}"
    )
    if use_torch:
        # Chunked spherical k-means in torch. pip faiss-gpu aborted on 2026-12-03 with a CUDA
        # assertion in runL2Norm on the jupiter GPUs; torch ships a CUDA build that matches the image.
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X = torch.from_numpy(np.ascontiguousarray(F[tr])).to(dev, torch.float16)
        X = torch.nn.functional.normalize(X.float(), dim=1).half()
        g = torch.Generator(device="cpu").manual_seed(seed)
        C = X[torch.randperm(len(X), generator=g)[:K].to(dev)].float()
        CH = 65536

        def nearest(Xb, Cn):
            return (Xb @ Cn.half().T).argmax(1)

        for it in range(20):
            Cn = torch.nn.functional.normalize(C, dim=1)
            sums = torch.zeros(K, D, device=dev)
            cnt = torch.zeros(K, device=dev)
            for s0 in range(0, len(X), CH):
                a = nearest(X[s0 : s0 + CH], Cn)
                sums.index_add_(0, a, X[s0 : s0 + CH].float())
                cnt.index_add_(0, a, torch.ones(len(a), device=dev))
            empty = cnt == 0
            C = torch.where(empty[:, None], C, sums / cnt.clamp(min=1)[:, None])
            if empty.any():  # re-seed empty clusters from random training points
                C[empty] = X[
                    torch.randint(0, len(X), (int(empty.sum()),), generator=g).to(dev)
                ].float()
            if it % 5 == 4:
                log(f"  k-means iter {it + 1}/20, empty clusters {int(empty.sum())}")
        Cn = torch.nn.functional.normalize(C, dim=1)
        cent = Cn.cpu().numpy()
        del X
        assign = np.empty(N, np.int64)
        for s0 in range(0, N, 4_000_000):
            Xb = torch.from_numpy(np.ascontiguousarray(F[s0 : s0 + 4_000_000])).to(
                dev, torch.float16
            )
            out = [nearest(Xb[c0 : c0 + CH], Cn) for c0 in range(0, len(Xb), CH)]
            assign[s0 : s0 + 4_000_000] = torch.cat(out).cpu().numpy()
    else:
        import faiss

        km = faiss.Kmeans(
            D,
            K,
            niter=20,
            seed=seed,
            spherical=True,
            verbose=False,
            max_points_per_centroid=train_per,
        )
        km.train(np.ascontiguousarray(F[tr], dtype=np.float32))
        cent = km.centroids / np.maximum(
            np.linalg.norm(km.centroids, axis=1, keepdims=True), 1e-8
        )
        index = faiss.IndexFlatIP(D)
        index.add(cent.astype(np.float32))
        assign = np.empty(N, np.int64)
        for s0 in range(
            0, N, 5_000_000
        ):  # chunked so a float32 copy of F is never materialised
            _, a = index.search(
                np.ascontiguousarray(F[s0 : s0 + 5_000_000], dtype=np.float32), 1
            )
            assign[s0 : s0 + 5_000_000] = a[:, 0]
    log("assignment done")
    m = np.zeros(N, np.float32)  # SemDeDup redundancy
    G = np.full(N, 2.0, np.float32)  # GeoSelect global diversity
    order = np.argsort(assign, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(assign, minlength=K))]
    for c in range(K):
        idx = order[bounds[c] : bounds[c + 1]]
        if len(idx) == 0:
            continue
        X = F[idx].astype(np.float32)
        Lc = L[idx]
        o = np.argsort(
            X @ cent[c]
        )  # ascending similarity == decreasing distance to centroid
        Xo = X[o]
        n = len(idx)
        mm = np.empty(n, np.float32)
        gm = np.empty(n, np.float32)
        # row-chunked so one huge cluster (e.g. a sand sea) cannot exhaust memory
        for s0 in range(0, n, 2048):
            s1 = min(n, s0 + 2048)
            so = (
                Xo[s0:s1] @ Xo.T
            )  # m_i: max cos to predecessors in centroid-distance order
            pred = np.arange(n)[None, :] < np.arange(s0, s1)[:, None]
            mm[s0:s1] = np.where(pred, so, -np.inf).max(1)
            sg = X[s0:s1] @ X.T  # G_i: max cos to members with strictly larger L
            gm[s0:s1] = np.where(Lc[None, :] > Lc[s0:s1, None], sg, -np.inf).max(1)
        mm[0] = -1.0
        m[idx[o]] = mm
        G[idx] = np.where(np.isfinite(gm), 1 - gm, 2.0)
    tau = np.sort(m)[min(budget, N) - 1]
    Bc = np.bincount(assign[m <= tau], minlength=K)
    logG = np.log(np.maximum(G, 1e-6))

    def iqr(x):
        q1, q3 = np.percentile(x, [25, 75])
        return max(q3 - q1, 1e-8)

    S = logG / iqr(logG) + L / iqr(L)
    sel = []
    for c in range(K):
        if Bc[c] == 0:
            continue
        idx = order[bounds[c] : bounds[c + 1]]
        sel.append(idx[np.argsort(-S[idx])[: Bc[c]]])
    sel = np.concatenate(sel)
    return sel, assign, Bc, m, G, S


def stage_select():
    df, F = load_features()
    N = len(df)
    budget = int(os.environ.get("BUDGET", "0")) or int(
        N * float(os.environ.get("BUDGET_FRAC", "0.01"))
    )
    sel, assign, Bc, m, G, S = geoselect(F, df.L.values.astype(np.float32), budget)
    df["cluster"], df["m"], df["G"], df["S"] = assign, m, G, S
    df["geoselect"] = False
    df.loc[sel, "geoselect"] = True
    rnd = np.random.default_rng(0).choice(N, size=len(sel), replace=False)
    df["random"] = False
    df.loc[rnd, "random"] = True
    df.to_parquet(os.path.join(OUT, "candidates_selected.parquet"))
    df.loc[
        df.geoselect, ["zone", "row", "col", "year", "lat", "lon", "L", "cluster", "S"]
    ].to_parquet(os.path.join(OUT, "geoselect_windows.parquet"))  # the export list
    log(
        f"selected {len(sel)} of {N} window-years ({len(sel) / N:.2%}); clusters with budget: "
        f"{(Bc > 0).sum()}/{len(Bc)}, single-slot: {(Bc == 1).sum()}, "
        f"top10% clusters hold {np.sort(Bc)[::-1][: max(1, len(Bc) // 10)].sum() / max(Bc.sum(), 1):.1%} of budget"
    )


def window_key(zone, row, col, year):
    """One int64 per candidate window-year (row < 8192 and col < 512 windows per zone)."""
    return (
        (np.asarray(zone, np.int64) * 8192 + np.asarray(row, np.int64)) * 512
        + np.asarray(col, np.int64)
    ) * 16 + (np.asarray(year, np.int64) - 2017)


def map_tiles_to_rows(df, tiles):
    """Row of df (candidate table) for each pretraining tile (id, lat, lon, year); -1 if none.

    h5 latlon is the export window's centre and all 4 quadrant tiles share it, so a tile
    maps to its parent window. Years before 2017 (no embeddings) map to 2017.
    """
    from pyproj import Transformer

    t = tiles.copy()
    t["zone"] = ((t.lon + 180) // 6).astype(int) + 1
    t["year_c"] = t.year.clip(2017, 2025)
    rows = np.full(len(t), -1, np.int64)
    dkey = window_key(df.zone.values, df.row.values, df["col"].values, df.year.values)
    order = np.argsort(dkey)
    sk = dkey[order]
    for z, g in t.groupby("zone"):
        x, y = Transformer.from_crs(4326, f"EPSG:326{z:02d}", always_xy=True).transform(
            g.lon.values, g.lat.values
        )
        k = window_key(
            z,
            np.floor((Y0 - np.asarray(y)) / WIN_M),
            np.floor(np.asarray(x) / WIN_M),
            g.year_c.values,
        )
        pos = np.clip(np.searchsorted(sk, k), 0, len(sk) - 1)
        hit = sk[pos] == k
        rows[t.index.get_indexer(g.index)[hit]] = order[pos[hit]]
    return rows


def scorecard(mask, df, F, world_share, rng_seed=0):
    """Dataset metrics for the windows in `mask`, in the candidate embedding space."""
    rng = np.random.default_rng(rng_seed)
    idx = np.flatnonzero(mask)
    out = {"n_windows": int(len(idx))}
    if len(idx) < 2:
        return out
    cl = df.cluster.values[idx]
    present = np.unique(cl)
    out["clusters_covered"] = float(len(present) / len(world_share))
    out["covered_world_mass"] = float(world_share[present].sum())
    h = np.bincount(cl, minlength=len(world_share)) / len(idx)
    m = 0.5 * (h + world_share)
    kl = lambda p, q: float(
        np.sum(
            np.where(
                p > 0, p * np.log(np.where(p > 0, p, 1) / np.where(q > 0, q, 1)), 0
            )
        )
    )  # noqa: E731
    out["js_to_world"] = 0.5 * kl(h, m) + 0.5 * kl(world_share, m)
    X = F[idx]

    def nn_dist(Q, R, exclude_self=None):
        best = np.full(len(Q), -np.inf, np.float32)
        for s0 in range(0, len(Q), 500):
            q = Q[s0 : s0 + 500].astype(np.float32)
            for r0 in range(0, len(R), 100_000):
                sim = q @ R[r0 : r0 + 100_000].astype(np.float32).T
                if exclude_self is not None:
                    hit = (exclude_self[s0 : s0 + 500, None] - r0) == np.arange(
                        sim.shape[1]
                    )[None, :]
                    sim[hit] = -np.inf
                best[s0 : s0 + 500] = np.maximum(best[s0 : s0 + 500], sim.max(1))
        return 1 - best

    w = rng.choice(len(df), size=min(20000, len(df)), replace=False)
    d = nn_dist(F[w], X)
    out["world_to_set_p50"], out["world_to_set_p90"] = (
        float(np.median(d)),
        float(np.percentile(d, 90)),
    )
    q = rng.choice(len(idx), size=min(2000, len(idx)), replace=False)
    out["within_set_nn_p50"] = float(np.median(nn_dist(X[q], X, exclude_self=q)))
    v = X[rng.choice(len(idx), size=min(4000, len(idx)), replace=False)].astype(
        np.float64
    )
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(v @ v.T / len(v)), 0, None)
    ev = ev[ev > 0] / ev.sum()
    out["vendi"] = float(np.exp(-(ev * np.log(ev)).sum()))
    cells = np.floor(df.lat.values[idx]).astype(int) * 1000 + np.floor(
        df.lon.values[idx]
    ).astype(int)
    pc = np.unique(cells, return_counts=True)[1] / len(idx)
    out["eff_regions_1deg"] = float(np.exp(-(pc * np.log(pc)).sum()))
    py = np.unique(df.year.values[idx], return_counts=True)[1] / len(idx)
    out["eff_years"] = float(np.exp(-(py * np.log(py)).sum()))
    L = df.L.values[idx]
    out["L_p10"], out["L_p50"], out["L_p90"] = (
        float(x) for x in np.percentile(L, [10, 50, 90])
    )
    return out


def stage_calibrate():
    """Scorecards for the old pretraining subsets that have trained models (calibration)."""
    df = pd.read_parquet(
        os.path.join(OUT, "candidates_selected.parquet"),
        columns=["zone", "row", "col", "year", "lat", "lon", "L", "cluster"],
    )
    _, F = load_features()
    assert len(F) == len(df)
    world_share = np.bincount(df.cluster.values) / len(df)
    tiles = pd.read_parquet(CUR_SCORES, columns=["id", "lat", "lon", "year"]).set_index(
        "id", drop=False
    )
    rows = pd.Series(
        map_tiles_to_rows(df, tiles.reset_index(drop=True)), index=tiles.id.values
    )
    log(f"tiles mapped to candidate windows: {(rows >= 0).mean():.3%} of {len(rows)}")
    rng = np.random.default_rng(0)
    all_ids = tiles.id.values
    subsets = {"full": all_ids}
    # random-size sweep: uniform tile draws at the runs' dataset_percentage (distribution-equivalent)
    for name, pct in (("rand5k", 0.0175), ("rand14k", 0.05), ("rand71k", 0.25)):
        subsets[name] = rng.choice(all_ids, size=int(len(all_ids) * pct), replace=False)
    old = os.environ.get("OLD_DIR", "/weka/dfive-default/gabrielt/helios")
    for f, name in (
        ("filtered_combined_10k.npy", "ent10k"),
        ("filtered_combined_20k.npy", "ent20k"),
        ("filtered_combined_50k.npy", "ent50k"),
        ("filtered_combined_100k.npy", "ent100k"),
        ("weighted_filtering_10k.npy", "went10k"),
        ("filtered_wc_1_s2_33_22841.npy", "entwc22k"),
    ):
        p = os.path.join(old, f)
        if os.path.exists(p):
            subsets[name] = np.load(p)
    res = []
    for name, ids in subsets.items():
        r = rows.reindex(ids).dropna().astype(np.int64)
        r = r[r >= 0]
        mask = np.zeros(len(df), bool)
        mask[r.values] = True
        sc = scorecard(mask, df, F, world_share)
        sc.update(subset=name, n_tiles=int(len(ids)), tiles_matched=int(len(r)))
        res.append(sc)
        log(f"{name}: {sc}")
    pd.DataFrame(res).to_csv(
        os.path.join(OUT, "calibration_scorecards.csv"), index=False
    )


def stage_compare():
    from pyproj import Transformer

    df = pd.read_parquet(os.path.join(OUT, "candidates_selected.parquet"))
    _, F = load_features()  # same file order as select, so rows align with df
    assert len(F) == len(df), (len(F), len(df))
    cur = pd.read_parquet(CUR_SCORES, columns=["id", "lat", "lon", "year"])
    cur = cur.drop_duplicates(
        ["lat", "lon", "year"]
    )  # 4 quadrant files share one window centre
    cur["zone"] = ((cur.lon + 180) // 6).astype(int) + 1
    cur = cur[cur.zone.isin(ZONES)]
    rows = []
    for z, g in cur.groupby("zone"):
        x, y = Transformer.from_crs(4326, f"EPSG:326{z:02d}", always_xy=True).transform(
            g.lon.values, g.lat.values
        )
        rows.append(
            pd.DataFrame(
                {
                    "zone": z,
                    "row": np.floor((Y0 - np.asarray(y)) / WIN_M).astype(np.int32),
                    "col": np.floor(np.asarray(x) / WIN_M).astype(np.int32),
                    "year": g.year.clip(2017, 2025).values,
                    "cur_year_raw": g.year.values,
                }
            )
        )
    cw = pd.concat(rows, ignore_index=True)
    key = ["zone", "row", "col", "year"]
    df["current"] = df.set_index(key).index.isin(cw.set_index(key).index)
    matched = int(df.current.sum())
    log(
        f"current-set windows in these zones: {len(cw)} (2016 clipped to 2017: {(cw.cur_year_raw < 2017).sum()}); "
        f"matched to land candidates: {matched}"
    )
    pd.set_option("display.width", 250)
    sets = {
        "world": np.ones(len(df), bool),
        "current": df.current.values,
        "geoselect": df.geoselect.values,
        "random": df.random.values,
    }
    print("\n== set sizes:", {k: int(v.sum()) for k, v in sets.items()})
    bands = [-60, -30, -10, 10, 30, 50, 85]
    lat = pd.DataFrame(
        {
            k: pd.cut(df.lat[v], bands).value_counts(normalize=True).sort_index()
            for k, v in sets.items()
        }
    )
    print("\n== latitude bands\n", lat.round(3).to_string())
    yr = pd.DataFrame(
        {
            k: df.year[v].value_counts(normalize=True).sort_index()
            for k, v in sets.items()
        }
    )
    print("\n== years\n", yr.round(3).to_string())
    Lq = pd.DataFrame({k: df.L[v].quantile([0.1, 0.5, 0.9]) for k, v in sets.items()})
    print("\n== local diversity L (quantiles)\n", Lq.round(2).to_string())
    # semantic composition: share of each set falling in clusters ranked by world share
    wsh = df.cluster.value_counts(normalize=True)
    deciles = pd.qcut(wsh.rank(method="first", ascending=False), 10, labels=False)
    dec = df.cluster.map(deciles)
    comp = pd.DataFrame(
        {k: dec[v].value_counts(normalize=True).sort_index() for k, v in sets.items()}
    )
    comp.index = [
        f"clusters ranked {10 * i}-{10 * i + 10}% by world size" for i in comp.index
    ]
    print(
        "\n== share of each set in world-size deciles of clusters (decile 0 = largest clusters)\n",
        comp.round(3).to_string(),
    )
    print(
        "\n== clusters touched:",
        {k: int(df.cluster[v].nunique()) for k, v in sets.items()},
        "of",
        df.cluster.nunique(),
    )
    # redundancy: median cosine distance to nearest other member of the same set (sample)
    rng = np.random.default_rng(0)
    red = {}
    for k, v in sets.items():
        idx = np.flatnonzero(v)
        if len(idx) < 2 or k == "world":
            continue
        q = rng.choice(idx, size=min(2000, len(idx)), replace=False)
        sim = F[q].astype(np.float32) @ F[idx].astype(np.float32).T
        sim[np.arange(len(q)), np.searchsorted(idx, q)] = -np.inf
        red[k] = float(np.median(1 - sim.max(1)))
    print(
        "\n== median cosine distance to nearest other member of the same set (higher = less redundant):",
        {k: round(v * 1e3, 2) for k, v in red.items()},
        "(x1e-3)",
    )
    # macro-regions (coarse lon/lat boxes) and 1-degree density grids for maps
    reg = np.select(
        [
            (df.lon < -30) & (df.lat >= 12),
            (df.lon < -30) & (df.lat < 12),
            (df.lon >= -30) & (df.lon < 60) & (df.lat >= 35),
            (df.lon >= -30)
            & (df.lon < 60)
            & (df.lat < 35)
            & (df.lat >= -40)
            & ~((df.lon >= 34) & (df.lat >= 12)),
            (df.lon >= 34) & (df.lon < 60) & (df.lat >= 12) & (df.lat < 35),
            (df.lon >= 60) & (df.lat >= 35),
            (df.lon >= 60) & (df.lat < 35) & (df.lat >= -10),
            (df.lon >= 100) & (df.lat < -10),
        ],
        [
            "North America",
            "Central & South America",
            "Europe & W. Russia",
            "Africa",
            "Middle East",
            "N. & Central Asia",
            "S. & SE Asia",
            "Oceania",
        ],
        default="Other",
    )
    df["region"] = reg
    regt = pd.DataFrame(
        {k: df.region[v].value_counts(normalize=True) for k, v in sets.items()}
    ).fillna(0)
    print(
        "\n== macro-regions\n",
        regt.sort_values("world", ascending=False).round(3).to_string(),
    )
    df["lat1"], df["lon1"] = np.floor(df.lat).astype(int), np.floor(df.lon).astype(int)
    grid = (
        pd.concat(
            {k: df[v].groupby(["lat1", "lon1"]).size() for k, v in sets.items()}, axis=1
        )
        .fillna(0)
        .astype(int)
    )
    grid.reset_index().to_parquet(os.path.join(OUT, "grid_1deg_counts.parquet"))
    yr.to_csv(os.path.join(OUT, "year_shares.csv"))
    lat.to_csv(os.path.join(OUT, "lat_shares.csv"))
    regt.to_csv(os.path.join(OUT, "region_shares.csv"))
    world_share = np.bincount(df.cluster.values) / len(df)
    cards = {
        k: scorecard(sets[k], df, F, world_share)
        for k in ("current", "geoselect", "random")
    }
    sc = pd.DataFrame(cards)
    sc.to_csv(os.path.join(OUT, "scorecards.csv"))
    print("\n== dataset scorecards\n", sc.round(4).to_string())
    df[
        [
            "zone",
            "row",
            "col",
            "year",
            "lat",
            "lon",
            "L",
            "cluster",
            "region",
            "current",
            "geoselect",
            "random",
        ]
    ].to_parquet(os.path.join(OUT, "compare_table.parquet"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {
        "eps": stage_eps,
        "features": stage_features,
        "select": stage_select,
        "compare": stage_compare,
        "calibrate": stage_calibrate,
    }[STAGE]()
    sys.stdout.flush()
