"""Patch-whitening statistics (``FR_PATCH_WHITEN``) from the lean training data.

For each encodable band set (sentinel2_l2a, sentinel1, landsat), the mean and covariance
eigendecomposition of single pixels and of base-size (8x8 px) patches exactly as the
online encoder's patch embedding sees them: batches drawn by the lean loader from the
compact sets (the ``FR_LEAN_BUCKETS`` preset's buckets, so its mixture of patch sizes,
grids and timesteps, the 64 px set included for the wide buckets), normalized by the
GPU batch assembler (run on the CPU), the encoder's band set selected, its random band
dropout applied (S2 and Landsat), and resized to the base patch size by the patch
embedding's own resize (:meth:`FlexiPatchEmbed._to_base_patch_size`). Missing timesteps
are left out (the compact sets hold no ``MISSING_VALUE`` pixel inside a present
timestep, so every accumulated pixel-month is valid). Writes
:func:`olmoearth_pretrain.nn.patch_whitening.save_stats` output.

``FR_LEAN_EXTRA_ROWS`` (as in training): the steps read those sets' rows at the
training shares (``lean_common.build_dataloader_config``; recorded in the metadata).

``--no-band-dropout``: skip the band dropout, i.e. the statistics of the inputs as the
frozen target projection sees them (it runs in eval mode, so never drops bands). Use
these for target whitening (``FR_PATCH_WHITEN=target``): statistics built with the
dropout have every S2/Landsat channel direction inflated by the zeroed bands (a floor
under the minor eigenvalues), so whitening the target with them leaves its minor
spectral directions damped whatever the eps.

No model weights are involved (the project's rules allow data statistics).

Usage::

    PYTHONPATH=. python scripts/fast_recipe/patch_whiten_stats.py \
        [--out .../fr_c32/stats/patch_whiten.npz] [--steps 160] [--batch 64] \
        [--patches-per-step 4096] [--preset v13_like_wide] [--no-band-dropout]
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_OUT = (
    "/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32/stats/patch_whiten.npz"
)


def main() -> None:
    """Compute and save the statistics."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--patches-per-step", type=int, default=4096)
    p.add_argument("--preset", default="v13_like_wide")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--no-band-dropout",
        action="store_true",
        help="skip the online encoder's band dropout (target-path statistics)",
    )
    a = p.parse_args()

    # The lean builders read these: the bucket preset, and pread instead of a RAM load.
    os.environ["FR_LEAN_BUCKETS"] = a.preset
    os.environ["FR_LEAN_RAM_ROWS"] = "0"
    import lean_bench
    import lean_common as lc
    import recipe_common as rc

    from olmoearth_pretrain.nn.flexi_vit import MultiModalPatchEmbeddings
    from olmoearth_pretrain.nn.patch_whitening import (
        Moments,
        save_stats,
        stats_from_moments,
    )
    from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    common = lean_bench.common_components("patch_whiten_stats")
    dl_config = lc.build_dataloader_config(common, a.batch)
    dl_config.work_dir = os.path.join(tempfile.gettempdir(), "patch_whiten_stats")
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
    # The encoder's patch embedding settings (band sets, base patch size, band dropout).
    enc = rc.build_v13_sized_model_config(
        common, "small_shallow_decoder", 384
    ).encoder_config
    embed = MultiModalPatchEmbeddings(
        enc.supported_modality_names,
        enc.max_patch_size,
        8,
        tokenization_config=enc.tokenization_config,
        band_dropout_rate=enc.band_dropout_rate,
        random_band_dropout=enc.random_band_dropout,
        band_dropout_modalities=enc.band_dropout_modalities,
        patch_embed_hidden_sizes=enc.patch_embed_hidden_sizes,
        per_patch_resize=enc.per_patch_resize,
    )
    encodable = [m for m in layouts if not m.decode_only]
    base = enc.max_patch_size
    moments: dict[str, tuple[Moments, Moments]] = {}
    for m in encodable:
        for idx in range(m.num_bandsets):
            c = len(embed.tokenization_config.get_bandset_indices(m.name)[idx])
            moments[f"{m.name}__{idx}"] = (Moments(c), Moments(base * base * c))
    bucket_counts: dict[str, int] = {}
    start = time.monotonic()
    batches = iter(loader)
    for step in range(a.steps):
        batch = next(batches)
        data = batch.data
        bucket = data.bucket
        bucket_counts[str(bucket)] = bucket_counts.get(str(bucket), 0) + 1
        with torch.no_grad():
            x_all, valid = assembler.assemble(
                data.raw,
                data.col0,
                data.slots,
                data.valid_mt,
                data.present,
                pixels=bucket.pixels,
            )
            for m in encodable:
                x = x_all[m.name]  # [B, P, P, T, C]
                ok = valid[m.name].reshape(-1)  # [(B T)]
                if not ok.any():
                    continue
                dropout = not a.no_band_dropout and (
                    embed.band_dropout_modalities is None
                    or m.name in embed.band_dropout_modalities
                )
                for idx in range(m.num_bandsets):
                    key = f"{m.name}__{idx}"
                    bands = getattr(embed, embed._get_buffer_name(m.name, idx))
                    inp = torch.index_select(x, -1, bands)
                    # MultiModalPatchEmbeddings.apply_embedding_to_modality's dropout.
                    if dropout and embed.band_dropout_rate > 0 and inp.shape[-1] > 1:
                        rate = torch.rand(1) * embed.band_dropout_rate
                        inp = embed._apply_band_dropout(inp, rate)
                    module = embed.per_modality_embeddings[m.name][
                        embed._get_embedding_module_name(m.name, idx)
                    ]
                    img = module._to_base_patch_size(inp, bucket.patch_size)
                    patches = rearrange(
                        img, "n c (h p1) (w p2) -> n (h w) (p1 p2 c)", p1=base, p2=base
                    )[ok].reshape(-1, base * base * inp.shape[-1])
                    take = torch.randperm(patches.shape[0], generator=gen)
                    patches = patches[take[: a.patches_per_step]]
                    pixel_m, patch_m = moments[key]
                    patch_m.update(patches)
                    pixel_m.update(patches.reshape(-1, inp.shape[-1]))
        if (step + 1) % 20 == 0:
            n = {k: v[1].n for k, v in moments.items()}
            print(f"step {step + 1}/{a.steps} {time.monotonic() - start:.0f}s {n}")
    stats = {
        key: stats_from_moments(pix, pat, base) for key, (pix, pat) in moments.items()
    }
    meta = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compact_dir": lc.COMPACT_DIR,
        "compact_dir_wide": lc.COMPACT_DIR_WIDE,
        "preset": a.preset,
        "extra_rows": os.environ.get("FR_LEAN_EXTRA_ROWS", ""),
        "steps": a.steps,
        "batch": a.batch,
        "seed": a.seed,
        "patches_per_step": a.patches_per_step,
        "num_patches": {k: v[1].n for k, v in moments.items()},
        "num_pixels": {k: v[0].n for k, v in moments.items()},
        "bucket_counts": bucket_counts,
        "base_patch_size": base,
        "patch_layout": "(p1, p2, c), c in the band set's order",
        "band_dropout": not a.no_band_dropout,
        "input": "GpuBatchAssembler-normalized, band set selected, "
        + (
            "no band dropout (as the frozen target sees it)"
            if a.no_band_dropout
            else "band dropout as the online encoder (S2, Landsat)"
        )
        + ", resized by FlexiPatchEmbed to the base size",
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    save_stats(a.out, stats, meta)
    print(json.dumps(meta, indent=1))
    for key, st in stats.items():
        cum = np.cumsum(st.patch_evals) / st.patch_evals.sum()
        ks = [int(np.searchsorted(cum, q)) + 1 for q in (0.9, 0.99, 0.999)]
        print(
            f"{key}: pixel evals {np.round(st.pixel_evals, 5).tolist()}\n"
            f"  patch evals top {np.round(st.patch_evals[:6], 4).tolist()}, "
            f"mean {st.patch_evals.mean():.4g}, k for 90/99/99.9% variance {ks}"
        )
    print(f"wrote {a.out} in {time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
