"""GPU throughput of FT configs: encoder + readout + head, inference and train step.

Synthetic inputs shaped like the fast FT suite's tasks (all inputs present, so the
encoder takes its fast pass), bf16 autocast, one GPU. For each (input preset, patch
size, location-query patch size, head) it times

- infer: forward under no_grad at the largest power-of-two batch that fits (up to
  --max_batch) -> output pixels/s;
- train: forward + backward (every parameter trainable) at the task's FT batch size ->
  seconds per step and pixels/s.

    python scripts/tools/bench_ft_throughput.py --out bench.json \
        [--ckpt /weka/dfive-default/favyen/strata/ckpts/oe_v1_3_base] [--configs ps2,ps4,ps8,ps8skip]

``--ckpt`` is any directory ``load_pretrain_checkpoint`` accepts (flat release copy or a
training step dir).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.evals.datasets.configs import TaskType
from olmoearth_pretrain.evals.finetune.evaluate import _seg_logits_to_pixel
from olmoearth_pretrain.evals.finetune.model import BackboneWithHead
from olmoearth_pretrain.model_loader import load_pretrain_checkpoint
from olmoearth_pretrain.nn.token_merging import ToMeSettings

# name: (window px, timesteps, {modality: bands}, FT batch size, classes)
PRESETS = {
    "pastis": (32, 12, {"sentinel2_l2a": 12, "sentinel1": 2, "landsat": 11}, 16, 19),
    "solar": (64, 4, {"sentinel2_l2a": 12, "sentinel1": 2}, 16, 2),
    "s2_32": (32, 12, {"sentinel2_l2a": 12}, 16, 13),
    "mm64": (64, 12, {"sentinel2_l2a": 12, "sentinel1": 2, "landsat": 11}, 8, 10),
}
# name: (patch_size, location_query_patch_size, head)
CONFIGS = {
    "ps2": (2, 1, "linear"),
    "ps4": (4, 1, "linear"),
    "ps8": (8, 1, "linear"),
    "ps8skip": (8, 1, "convskip"),
    "ps8q8": (8, 8, "linear"),
    "ps8skipq8": (8, 8, "convskip"),
}


def parse_config(name: str) -> tuple[int, int, str, ToMeSettings | None, float]:
    """CONFIGS entry plus ToMe / mixed-res suffixes: ``<base>[_tm<pct>x<layers>[np]][_mr<pct>]``.

    e.g. ps4_tm25x4 = ps4 merging 25% of the tokens before each of the first 4 blocks
    (proportional attention; suffix ``np`` turns it off, suffix ``pm`` makes the pooler
    read the merged tokens: ps4_tm25x4pm, ps4_tm25x4nppm); ps8_mr25 = ps8 with the 25%
    most heterogeneous cells split into ps4 tokens (nn/mixres.py).
    """
    mixres = 0.0
    if "_mr" in name:
        name, pct = name.split("_mr")
        mixres = int(pct) / 100
    if "_tm" not in name:
        return (*CONFIGS[name], None, mixres)
    base, spec = name.split("_tm")
    pm = spec.endswith("pm")
    spec = spec.removesuffix("pm")
    prop = not spec.endswith("np")
    pct, layers = spec.removesuffix("np").split("x")
    return (*CONFIGS[base], ToMeSettings(int(pct) / 100, int(layers), prop, pm), mixres)


def make_batch(
    b: int, size: int, t: int, mods: dict[str, int], device
) -> MaskedOlmoEarthSample:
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
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters


def main() -> None:
    """Run the benchmark grid and write JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--ckpt", default="/weka/dfive-default/favyen/strata/ckpts/oe_v1_3_base"
    )
    ap.add_argument("--presets", default="pastis,solar,s2_32,mm64")
    ap.add_argument("--configs", default="ps2,ps4,ps8,ps8skip")
    ap.add_argument("--max_batch", type=int, default=256)
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_pretrain_checkpoint(a.ckpt)
    # The FT harness fine-tunes the encoder (DownstreamEvaluator._val_finetune).
    model = getattr(model, "encoder", model).to(device)
    results = []
    for pname in a.presets.split(","):
        size, t, mods, ft_bs, ncls = PRESETS[pname]
        for cname in a.configs.split(","):
            ps, lqps, head, tome, mixres = parse_config(cname)
            ft = BackboneWithHead(
                model,
                TaskType.SEGMENTATION,
                patch_size=ps,
                pooling_type="mean",
                num_classes=ncls,
                head_type=head,  # type: ignore[arg-type]
                location_query_patch_size=lqps,
                linear_head_fix=True,
                tome=tome,
                mixres_fraction=mixres,
            ).to(device)
            labels = torch.zeros(ft_bs, size, size, dtype=torch.long, device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ft(make_batch(2, size, t, mods, device), labels[:2])  # init head
            row: dict = {
                "preset": pname,
                "config": cname,
                "patch_size": ps,
                "lqps": lqps,
                "head": head,
            }
            if mixres:
                row.update(mixres_fraction=mixres)
            if tome is not None:
                row.update(
                    tome_ratio=tome.ratio,
                    tome_layers=tome.layers,
                    tome_proportional=tome.proportional,
                    tome_pooler_merged=tome.pooler_merged,
                )
            # inference
            best = None
            b = 1
            while b <= a.max_batch:
                try:
                    batch = make_batch(b, size, t, mods, device)
                    lab = torch.zeros(b, size, size, dtype=torch.long, device=device)

                    def infer(batch=batch, lab=lab):
                        with (
                            torch.no_grad(),
                            torch.autocast("cuda", dtype=torch.bfloat16),
                        ):
                            return ft(batch, lab, is_train=False)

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
                    infer_batch=b,
                    infer_s=dt,
                    infer_px_s=b * size * size / dt,
                    infer_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                )
                del best, infer
                torch.cuda.empty_cache()
            # train step at the FT batch size
            try:
                batch = make_batch(ft_bs, size, t, mods, device)
                opt = torch.optim.AdamW(ft.parameters(), lr=1e-5)

                def step():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out, lab = ft(batch, labels)
                        px = _seg_logits_to_pixel(
                            out, lab, ft.pixel_space_output, ncls, ft.logit_patch
                        )
                        loss = torch.nn.functional.cross_entropy(px.float(), lab)
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)

                torch.cuda.reset_peak_memory_stats()
                dt = timed(step, a.iters)
                row.update(
                    train_batch=ft_bs,
                    train_s_per_step=dt,
                    train_px_s=ft_bs * size * size / dt,
                    train_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                )
                del opt
            except torch.OutOfMemoryError:
                row.update(train_batch=ft_bs, train_s_per_step=None, train_oom=True)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(json.dumps(row), flush=True)
            results.append(row)
    with open(a.out, "w") as f:
        json.dump(
            {"gpu": torch.cuda.get_device_name(0), "ckpt": a.ckpt, "results": results},
            f,
            indent=1,
        )


if __name__ == "__main__":
    main()
