"""GPU inference throughput of the sandwich (ps4/ps8) encoder vs plain ps4 / ps8 (speed gate).

FT-style forward of the encoder only (``fast_pass``, per-pixel location queries, bf16
autocast, no_grad; the linear FT head is negligible) on synthetic, fully visible
inputs, at the largest power-of-two batch that fits. Random init: speed only.

    python scripts/tools/bench_sandwich.py --out bench.json \
        --rc_config <released OlmoEarth-v1_3-Base config.json> \
        [--configs v13_ps4,v13_ps8,S]

Configs: ``v13_ps4`` / ``v13_ps8`` = the released v1.3 model at patch size 4 / 8;
``S`` = the released model at a native patch size 4 with the sandwich block schedule
(blocks 1-3, 5-7, 9-11 on the 2x2-merged grid, ``nn/sandwich.py``); ``S<ids>`` takes
other coarse blocks, e.g. ``S1-2-3-4-5-6-7-9-10-11`` (dash-separated ids), and a
``_w<k>`` suffix windows the fine blocks' attention to k x k tokens (``S_w4``). A ``_pd<N>`` suffix overrides the attention
pooler depth (e.g. ``A_ps8_pd1``).
``P2_f<f>`` = the released model at a native patch size 4 with ALGM cell merging after
block 0 at merge fraction f (``nn/algm.py``), e.g. ``P2_f0.75``. ``W_ps4`` / ``WTM_f<f>`` = the ``--w_config`` model (e.g. round-4 W384) at ps4, without / with
temporal merging at fraction f. ``TM_f<f>`` = the same with
temporal merging (``nn/tmerge.py``) removing a fraction f of the tokens, e.g. ``TM_f0.5``. Each row also reports ``pooler_frac``, the share of
forward time spent in the attention pooler (CUDA events around it, separate timed pass).
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample

# name: (window px, timesteps, {modality: bands})
PRESETS = {
    "s2s1_32": (32, 12, {"sentinel2_l2a": 12, "sentinel1": 2}),
    "pastis": (32, 12, {"sentinel2_l2a": 12, "sentinel1": 2, "landsat": 11}),
    "s2s1_64": (64, 12, {"sentinel2_l2a": 12, "sentinel1": 2}),
    "solar": (64, 4, {"sentinel2_l2a": 12, "sentinel1": 2}),
}
DEFAULT_COARSE = [1, 2, 3, 5, 6, 7, 9, 10, 11]


def build_encoder(
    model_cfg: dict,
    patch_size: int,
    coarse: list[int] | None,
    pooler_depth: int | None = None,
    window: int | None = None,
    algm: bool = False,
    tmerge: bool = False,
):
    """Encoder of ``model_cfg`` at a native patch size, optionally a sandwich."""
    cfg = copy.deepcopy(model_cfg)
    enc = cfg["encoder_config"]
    if pooler_depth is not None:
        enc["attention_pooler_config"]["pooler_depth"] = pooler_depth
    enc["max_patch_size"] = patch_size
    enc["min_patch_size"] = patch_size
    if coarse is not None:
        enc["sandwich_config"] = {
            "_CLASS_": "olmoearth_pretrain.nn.sandwich.SandwichConfig",
            "coarse_block_ids": coarse,
            "factor": 2,
            "fine_window": window,
        }
    if algm:
        enc["algm_config"] = {
            "_CLASS_": "olmoearth_pretrain.nn.algm.AlgmConfig",
            "merge_after_block": 0,
            "factor": 2,
        }
    if tmerge:
        enc["tmerge_config"] = {
            "_CLASS_": "olmoearth_pretrain.nn.tmerge.TmergeConfig",
            "merge_after_block": 0,
        }
    for k in ("max_patch_size", "min_patch_size"):
        if k in cfg.get("decoder_config", {}):
            cfg["decoder_config"][k] = patch_size
    model = Config.from_dict(cfg).build()
    return model.encoder


def make_batch(b: int, size: int, t: int, mods: dict[str, int], device):
    """Fully visible synthetic sample."""
    kw = {
        "timestamps": torch.tensor(
            [[15, m % 12, 2021] for m in range(t)], device=device
        )
        .unsqueeze(0)
        .expand(b, -1, -1)
        .contiguous()
    }
    for name, c in mods.items():
        x = torch.rand(b, size, size, t, c, device=device, dtype=torch.bfloat16)
        kw[name] = x
        kw[f"{name}_mask"] = torch.zeros_like(x)
    return MaskedOlmoEarthSample(**kw)


def timed(fn, iters: int) -> float:
    """Mean seconds per call after one warmup."""
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters


def pooler_fraction(enc, fn, iters: int) -> float:
    """Share of ``fn``'s GPU time spent inside ``enc.attention_pooler``."""
    events: list = []

    def pre(*_):
        events.append(torch.cuda.Event(enable_timing=True))
        events[-1].record()

    def post(*_):
        events.append(torch.cuda.Event(enable_timing=True))
        events[-1].record()

    hooks = [
        enc.attention_pooler.register_forward_pre_hook(pre),
        enc.attention_pooler.register_forward_hook(post),
    ]
    try:
        fn()
        events.clear()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
    finally:
        for h in hooks:
            h.remove()
    pooled = sum(
        events[i].elapsed_time(events[i + 1]) for i in range(0, len(events), 2)
    )
    return pooled / start.elapsed_time(end)


def main() -> None:
    """Run the grid and write JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rc_config", required=True)
    ap.add_argument("--a_config", default=None)
    ap.add_argument(
        "--w_config",
        default=None,
        help="model config JSON for the W_ps4 / WTM_f<f> rows (e.g. round-4 W384)",
    )
    ap.add_argument("--presets", default="s2s1_32,pastis,s2s1_64,solar")
    ap.add_argument("--configs", default="v13_ps4,v13_ps8,S")
    ap.add_argument("--max_batch", type=int, default=512)
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    rc_model = json.load(open(a.rc_config))["model"]
    a_model = json.load(open(a.a_config))["model"] if a.a_config else None
    w_model = json.load(open(a.w_config))["model"] if a.w_config else None
    results = []
    for cname in a.configs.split(","):
        base, _, pd = cname.partition("_pd")
        pdepth = int(pd) if pd else None
        if base == "A_ps8":
            if a_model is None:
                continue
            enc, ps = build_encoder(a_model, 8, None, pdepth), 8
        elif base.startswith("P2_f"):
            enc, ps = build_encoder(rc_model, 4, None, pdepth, algm=True), 4
            enc.algm.fraction_override = float(base[len("P2_f") :])
        elif base == "W_ps4" or base.startswith("WTM_f"):
            if w_model is None:
                continue
            tm = base.startswith("WTM_f")
            enc, ps = build_encoder(w_model, 4, None, pdepth, tmerge=tm), 4
            if tm:
                enc.tmerge.fraction_override = float(base[len("WTM_f") :])
        elif base.startswith("TM_f"):
            enc, ps = build_encoder(rc_model, 4, None, pdepth, tmerge=True), 4
            enc.tmerge.fraction_override = float(base[len("TM_f") :])
        elif base in ("v13_ps4", "v13_ps8"):
            ps = int(base[-1])
            enc = build_encoder(rc_model, ps, None, pdepth)
        else:
            base, _, win = base.partition("_w")
            ids = [int(v) for v in base[1:].split("-")] if base[1:] else DEFAULT_COARSE
            window = int(win) if win else None
            enc, ps = build_encoder(rc_model, 4, ids, pdepth, window), 4
        enc = enc.to(device).eval()
        for pname in a.presets.split(","):
            size, t, mods = PRESETS[pname]
            row = {"config": cname, "preset": pname, "patch_size": ps}
            best = None
            b = 1
            while b <= a.max_batch:
                try:
                    batch = make_batch(b, size, t, mods, device)

                    def infer(batch=batch, enc=enc, ps=ps):
                        with (
                            torch.no_grad(),
                            torch.autocast("cuda", dtype=torch.bfloat16),
                        ):
                            return enc(
                                batch,
                                patch_size=ps,
                                fast_pass=True,
                                location_query_patch_size=1,
                            )["location_tokens"]

                    infer()
                    torch.cuda.synchronize()
                    best = (b, infer)
                except torch.OutOfMemoryError:
                    break
                finally:
                    torch.cuda.empty_cache()
                b *= 2
            if best is not None:
                b, infer = best
                torch.cuda.reset_peak_memory_stats()
                dt = timed(infer, a.iters)
                row.update(
                    batch=b,
                    s=dt,
                    kpx_s=b * size * size / dt / 1e3,
                    mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                    pooler_depth=enc.attention_pooler_config.pooler_depth,
                    pooler_frac=pooler_fraction(enc, infer, a.iters),
                )
                del best, infer
                torch.cuda.empty_cache()
            print(json.dumps(row), flush=True)
            results.append(row)
        del enc
        torch.cuda.empty_cache()
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
