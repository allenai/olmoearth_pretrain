"""Effective spectrum of the whitened target projection (the C1 check before a launch).

Target patch whitening (``FR_PATCH_WHITEN=target``) only helps as far as it actually
whitens the frozen target. This prints, per encodable band set and per eps, the
covariance spectrum of the target the training run will see (normalized to its largest
eigenvalue), three ways:

* ``map``: the stats' patch-whitening map applied to a constant base patch (a ps=1
  pixel, ``research/innovation_round1.md`` C1), on the covariance of raw pixels from
  ``--rows`` random compact-set rows (every 4th pixel, months with data); with
  ``--mode pixel`` the per-pixel channel whitening ``W_c`` (``FR_PATCH_WHITEN_MODE=pixel``);
* ``module``: the same pixels as 1x1 images at ``patch_size=1`` through the model's
  actual target patch embedding, built by the recipe (``apply_model_options``: per-pixel
  MLP, ``rest_scale`` default init, the same frames), in float32 and, with ``--bf16``,
  under bfloat16 autocast as the GPU step runs it;
* ``real`` (``--real-steps N``): tokens of N lean-loader batches (``--preset``
  buckets, normalized by the GPU batch assembler on the CPU, no band dropout) through
  that target, per patch size.

"eff rank" is sum / max of the top-C eigenvalues (C = the band set's channels; 12 if all
C directions are equally strong). ``ev[8]/ev[0]`` >= ~0.3 is the C1 gate. ``max`` is
the largest eigenvalue (1 = unit variance; above 1 a direction is amplified).

Usage::

    PYTHONPATH=. python scripts/fast_recipe/patch_whiten_spectrum.py \
        --stats .../fr_c32/stats/patch_whiten_nodrop.npz --eps 0.1 0.01 0.001 [--bf16] \
        [--real-steps 20] [--mode pixel] [--rest-scale 0.1]
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

COMPACT = "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32"
# Column of each multitemporal modality in the compact set's index/filled.npy.
FILLED_COL = {"sentinel2_l2a": 0, "sentinel1": 1, "landsat": 2}
OPTICAL = ("sentinel2_l2a", "landsat", "sentinel1")


def spectrum(cov: np.ndarray, c: int) -> dict[str, float | list[float]]:
    """Top-``c`` eigenvalues of ``cov`` (normalized), sum/max, ev[8]/ev[0] and the max."""
    ev = np.sort(np.linalg.eigvalsh((cov + cov.T) / 2))[::-1][:c]
    j = min(8, c - 1)
    return {
        "norm": np.round(ev / ev[0], 3).tolist(),
        "eff_rank": float(ev.sum() / ev[0]),
        "ev8": float(ev[j] / ev[0]),
        "max": float(ev[0]),
    }


def fmt(tag: str, s: dict) -> str:
    """One line of output."""
    return (
        f"  {tag:<22} eff rank {s['eff_rank']:5.2f}  ev[8]/ev[0] {s['ev8']:.3f}  "
        f"max {s['max']:.3g}  spectrum/max {s['norm']}"
    )


def raw_pixels(name: str, rows: np.ndarray) -> np.ndarray:
    """Normalized ``[N, C]`` pixels (every 4th row/column) of the months with data."""
    from olmoearth_pretrain.train.lean.gpu_batch import normalization_bounds

    arr = np.load(f"{COMPACT}/{name}.npy", mmap_mode="r")
    filled = np.load(f"{COMPACT}/index/filled.npy", mmap_mode="r")
    lo, hi = normalization_bounds(name)
    c = arr.shape[-1]
    out = []
    for r in rows:
        raw = np.asarray(arr[r, ::4, ::4]).astype(np.float64).reshape(-1, 12, c)
        ok = filled[r, FILLED_COL[name]] & (np.abs(raw).sum((0, 2)) > 0)
        out.append(((raw - lo) / (hi - lo))[:, ok].reshape(-1, c))
    return np.concatenate(out)


def map_spectrum(st, sigma: np.ndarray, k: int, eps: float, mode: str) -> dict:
    """The stats' whitening map on a constant patch: spectrum of ``M sigma M^T``."""
    c, p = st.num_channels, st.patch_size
    if mode == "pixel":
        r = min(k, c)
        scales = 1 / np.sqrt(st.pixel_evals[:r] + eps * st.pixel_evals.mean())
        m = scales[:, None] * st.pixel_evecs[:, :r].T
        return spectrum(m @ sigma @ m.T, c)
    k = min(k, len(st.patch_evals))
    scales = 1 / np.sqrt(st.patch_evals[:k] + eps * st.patch_evals.mean())
    m = (scales[:, None] * st.patch_evecs[:, :k].T) @ np.tile(np.eye(c), (p * p, 1))
    return spectrum(m @ sigma @ m.T, c)


def target_embeddings(
    common, stats: str | None, eps: float, k: int, mode: str, rest: float | None
):
    """The recipe's ViT-S target patch embeddings, whitened as a run with these env."""
    import recipe_common as rc

    env = {"FR_PATCH_WHITEN": "target" if stats else "0"}
    if stats:
        env.update(
            FR_PATCH_WHITEN_STATS=stats,
            FR_PATCH_WHITEN_EPS=str(eps),
            FR_PATCH_WHITEN_K=str(k),
            FR_PATCH_WHITEN_MODE=mode,
        )
        if rest is not None:
            env["FR_PATCH_WHITEN_REST"] = str(rest)
    old = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        torch.manual_seed(0)
        model = rc.build_v13_sized_model_config(
            common, "small_shallow_decoder", 384
        ).build()
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    pe = model.target_encoder.patch_embeddings
    pe.eval()
    return pe


def embed(pe, name: str, x: torch.Tensor, patch_size: int, bf16: bool) -> torch.Tensor:
    """Target tokens ``[..., D]`` (float64) of band set 0 of ``name`` for ``x [b, h, w, (t), C]``."""
    module = pe.per_modality_embeddings[name][pe._get_embedding_module_name(name, 0)]
    with (
        torch.no_grad(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16),
    ):
        return module(x, patch_size).double()


def main() -> None:
    """Print the spectra."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stats", required=True)
    p.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    p.add_argument("--k", type=int, default=128)
    p.add_argument("--rows", type=int, default=300)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--real-steps", type=int, default=0)
    p.add_argument("--preset", default="v13_like_wide2")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--mode", choices=("patch", "pixel"), default="patch")
    p.add_argument("--rest-scale", type=float, default=None)
    a = p.parse_args()

    os.environ["FR_LEAN_BUCKETS"] = a.preset
    os.environ["FR_LEAN_RAM_ROWS"] = "0"
    import lean_bench

    from olmoearth_pretrain.nn.patch_whitening import load_stats

    common = lean_bench.common_components("patch_whiten_spectrum")
    stats = load_stats(a.stats)
    rows = np.sort(np.random.default_rng(a.seed).choice(650000, a.rows, replace=False))
    pixels = {name: raw_pixels(name, rows) for name in OPTICAL}
    targets = {None: target_embeddings(common, None, 0.0, a.k, a.mode, None)}
    for eps in a.eps:
        targets[eps] = target_embeddings(
            common, a.stats, eps, a.k, a.mode, a.rest_scale
        )

    print(
        f"stats {a.stats}, mode {a.mode}, k {a.k}, rest {a.rest_scale}, {a.rows} rows"
    )
    for name in OPTICAL:
        st = stats[f"{name}__0"]
        c = st.num_channels
        x = pixels[name]
        sigma = np.cov(x.T)
        print(f"{name}: {x.shape[0]} pixel-months")
        print(fmt("raw pixels", spectrum(sigma, c)))
        ones = torch.from_numpy(x).float()[:, None, None, :]  # [N, 1, 1, C]
        for eps, pe in targets.items():
            tag = "unwhitened" if eps is None else f"eps {eps}"
            if eps is not None:
                print(fmt(f"{tag} map", map_spectrum(st, sigma, a.k, eps, a.mode)))
            for bf16 in (False, True) if a.bf16 else (False,):
                tokens = embed(pe, name, ones, 1, bf16).reshape(len(x), -1)
                s = spectrum(np.cov(tokens.numpy().T), c)
                print(fmt(f"{tag} module{' bf16' if bf16 else ''}", s))
    if a.real_steps > 0:
        real(a, common, targets, stats)


def real(a, common, targets, stats) -> None:
    """Spectra of real-batch target tokens per patch size."""
    import lean_common as lc

    from olmoearth_pretrain.nn.patch_whitening import Moments
    from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts

    dl_config = lc.build_dataloader_config(common, a.batch)
    dl_config.work_dir = os.path.join(tempfile.gettempdir(), "patch_whiten_spectrum")
    dl_config.seed = a.seed
    source = lc.build_dataset_config(common).build()
    loader = dl_config.build(source)
    loader.reshuffle(1)
    strategy = loader.masking_strategy
    layouts = build_layouts(
        source.training_modalities,
        source.multitemporal,
        list(strategy.only_decode_modalities),
        strategy.tokenization_config,
        source.unsigned16,
    )
    assembler = GpuBatchAssembler(
        layouts, strategy.encode_ratio, strategy.decode_ratio, strategy.random_ratio
    )
    any_pe = next(iter(targets.values()))
    moments: dict[tuple, Moments] = {}
    gen = torch.Generator().manual_seed(a.seed)
    batches = iter(loader)
    for _ in range(a.real_steps):
        data = next(batches).data
        bucket = data.bucket
        x_all, valid = assembler.assemble(
            data.raw,
            data.col0,
            data.slots,
            data.valid_mt,
            data.present,
            pixels=bucket.pixels,
        )
        for name in OPTICAL:
            bands = getattr(any_pe, any_pe._get_buffer_name(name, 0))
            x = torch.index_select(x_all[name], -1, bands)
            ok = valid[name]  # [B, T]
            for eps, pe in targets.items():
                for bf16 in (False, True) if a.bf16 else (False,):
                    tok = embed(pe, name, x, bucket.patch_size, bf16)  # [B,h,w,T,D]
                    tok = tok.permute(0, 3, 1, 2, 4)[ok].reshape(-1, tok.shape[-1])
                    keep = torch.randperm(tok.shape[0], generator=gen)[:4096]
                    key = (name, bucket.patch_size, eps, bf16)
                    if key not in moments:
                        moments[key] = Moments(tok.shape[-1])
                    moments[key].update(tok[keep])
    print(f"real batches: {a.real_steps} steps of {a.batch} ({a.preset})")
    for name in OPTICAL:
        c = stats[f"{name}__0"].num_channels
        for (n, ps, eps, bf16), mom in sorted(
            moments.items(), key=lambda kv: (kv[0][1], str(kv[0][2]), kv[0][3])
        ):
            if n != name or mom.n < 2:
                continue
            tag = "unwhitened" if eps is None else f"eps {eps}"
            _, cov = mom.mean_cov()
            label = f"{name} ps{ps} {tag}{' bf16' if bf16 else ''}"
            print(fmt(label, spectrum(cov, c)) + f"  ({mom.n} tokens)")


if __name__ == "__main__":
    main()
