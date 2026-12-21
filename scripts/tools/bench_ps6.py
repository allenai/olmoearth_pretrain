"""FT-path inference throughput for fixed patch sizes that do not divide the window.

Same measurement as the earlier ft_efficient benches (encoder only, ``fast_pass``,
per-pixel location queries, bf16 autocast, no_grad, synthetic fully visible inputs,
largest power-of-two batch that fits, random init), but the forward goes through the
eval wrapper's padding: a window that is not a multiple of the patch size is
reflect-padded (``reflect_pad_to_patch_multiple``) and the location queries cover
only the original window (``location_query_window``). kpx/s counts the original
window's pixels.

    python scripts/tools/bench_ps6.py --out bench.json \
        --model name=<config.json>:<patch size>[:full] [--model ...]

``:full`` runs the location queries on the whole padded grid and crops afterwards.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.evals.eval_wrapper import reflect_pad_to_patch_multiple
from olmoearth_pretrain.internal.all_evals import patch_legacy_encoder_config
from olmoearth_pretrain.train.train_module.train_module import _strip_unknown_fields

# name: (window px, timesteps, {modality: bands})
PRESETS = {
    "s2s1_32": (32, 12, {"sentinel2_l2a": 12, "sentinel1": 2}),
    "pastis": (32, 12, {"sentinel2_l2a": 12, "sentinel1": 2, "landsat": 11}),
    "s2s1_64": (64, 12, {"sentinel2_l2a": 12, "sentinel1": 2}),
    "solar": (64, 4, {"sentinel2_l2a": 12, "sentinel1": 2}),
}


def make_batch(
    b: int, size: int, t: int, mods: dict[str, int], device: torch.device
) -> MaskedOlmoEarthSample:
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


def timed(fn, iters: int) -> float:  # type: ignore[no-untyped-def]
    """Mean seconds per call after one warmup."""
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters


def main() -> None:
    """Run the grid and write JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--presets", default="s2s1_32,pastis,s2s1_64,solar")
    ap.add_argument("--max_batch", type=int, default=512)
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    results = []
    for spec in a.model:
        cname, _, rest = spec.partition("=")
        path, ps, *flags = rest.split(":")
        ps = int(ps)
        full = "full" in flags
        cfg = json.load(open(path))
        cfg = _strip_unknown_fields(patch_legacy_encoder_config(cfg)["model"])
        for part in ("encoder_config", "decoder_config"):
            for k in ("max_patch_size", "min_patch_size"):
                if k in cfg.get(part, {}):
                    cfg[part][k] = ps
        enc = Config.from_dict(cfg).build().encoder.to(device).eval()
        for pname in a.presets.split(","):
            size, t, mods = PRESETS[pname]
            row = {"config": cname, "preset": pname, "patch_size": ps, "full": full}
            best = None
            b = 1
            while b <= a.max_batch:
                try:
                    batch = make_batch(b, size, t, mods, device)

                    def infer(batch=batch, enc=enc):  # type: ignore[no-untyped-def]
                        with (
                            torch.no_grad(),
                            torch.autocast("cuda", dtype=torch.bfloat16),
                        ):
                            padded, window = reflect_pad_to_patch_multiple(batch, ps)
                            kwargs = {}
                            if window is not None and not full:
                                kwargs["location_query_window"] = window
                            out = enc(
                                padded,
                                patch_size=ps,
                                fast_pass=True,
                                location_query_patch_size=1,
                                **kwargs,
                            )["location_tokens"]
                            if window is not None and full:
                                r, c, h, w = window
                                out = out[:, r : r + h, c : c + w]
                            assert out.shape[1:3] == (size, size), out.shape
                            return out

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
