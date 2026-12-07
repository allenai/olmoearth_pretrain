"""Break down the mixed-res inference overhead on GPU (v1.3, PASTIS-like batch, encoder + pooler, lqps 1).

python scripts/tools/prof_mixres.py --out prof.json
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.model_loader import load_pretrain_checkpoint
from olmoearth_pretrain.nn import mixres


def make_batch(b, size, t, mods, device):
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
        nbs = {"sentinel2_l2a": 1, "landsat": 1}.get(name, 1)
        kw[f"{name}_mask"] = torch.zeros(b, size, size, t, nbs, device=device)
    return MaskedOlmoEarthSample(**kw)


def timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--ckpt", default="/weka/dfive-default/favyen/strata/ckpts/oe_v1_3_base"
    )
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    dev = torch.device("cuda")
    enc = load_pretrain_checkpoint(a.ckpt).encoder.to(dev).eval()
    presets = {
        "pastis": (32, 12, {"sentinel2_l2a": 12, "sentinel1": 2, "landsat": 11}),
        "solar": (64, 4, {"sentinel2_l2a": 12, "sentinel1": 2}),
    }
    rows = []
    for pname, (size, t, mods) in presets.items():
        x = make_batch(a.batch, size, t, mods, dev)
        px = a.batch * size * size

        def run(ps, frac=None, fast=True, split=None):
            def f():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    if split is not None:
                        return mixres.mixres_apply_attn(
                            enc,
                            x,
                            ps,
                            10,
                            0.0,
                            location_query_patch_size=1,
                            split=split,
                        )
                    enc.mixres_fraction = frac
                    return enc(
                        x, patch_size=ps, fast_pass=fast, location_query_patch_size=1
                    )

            return f

        def embed(ps):
            def f():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return enc.patch_embeddings.forward(x, ps)

            return f

        h = size // 8
        cases = {
            "ps8_fast": run(8),
            "ps8_masked": run(8, fast=False),
            "ps4_fast": run(4),
            "embed_ps8": embed(8),
            "embed_ps4": embed(4),
            "mr_path_nosplit": run(
                8, split=torch.zeros(a.batch, h, h, dtype=torch.bool, device=dev)
            ),
        }
        for frac in (0.1, 0.25, 0.5):
            cases[f"mr{int(frac * 100)}"] = run(8, frac)
        for name, fn in cases.items():
            for drop in (True, False):
                if not (name.startswith("mr")) and not drop:
                    continue
                mixres.DROP_MASK_WHEN_UNPADDED = drop
                dt = timed(fn, a.iters)
                row = {
                    "preset": pname,
                    "case": name,
                    "drop_mask": drop,
                    "s": dt,
                    "kpx_s": px / dt / 1e3,
                }
                print(json.dumps(row), flush=True)
                rows.append(row)
        mixres.DROP_MASK_WHEN_UNPADDED = True
        enc.mixres_fraction = 0.1
        from torch.profiler import ProfilerActivity, profile

        f = run(8, 0.1)
        f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            f()
            torch.cuda.synchronize()
        print(
            prof.key_averages().table(sort_by="cuda_time_total", row_limit=25),
            flush=True,
        )
        enc.mixres_fraction = None
        f = run(8)
        f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            f()
            torch.cuda.synchronize()
        print(
            "--- ps8 fast ---\n",
            prof.key_averages().table(sort_by="cuda_time_total", row_limit=15),
            flush=True,
        )
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
