"""Per-feature statistics of the lean phenology targets (``FR_PHENO_TARGET``) on a compact set.

Usage::

    python scripts/fast_recipe/pheno_stats.py [--compact-dir DIR] [--rows 4096]
        [--batch 32] [--out PATH] [--cloud cloud_snow] [--min-months 6]

Builds the lean loader over the set (``timeline_inputs`` on) with one bucket that covers
each whole stored crop (patch size 1, the crop's pixels, 12 timesteps, per-pixel
queries), and for every batch computes each pixel's unscaled features with the train
module's code (``GpuBatchAssembler.timeline_pixels`` +
``PhenologyTargets.pixel_features``). Accumulates per feature the count, mean and
variance of its valid values (float64), and writes ``--out`` (default
``<compact-dir>/stats/pheno_stats.npz``: ``features``, ``mean``, ``std``, ``count``,
``valid_frac`` and the settings) with a ``.json`` summary next to it (also the share of
cloud/snow-flagged optical observations and the distribution of valid calendar months per
pixel). Model-free preprocessing; CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402
from recipe_common import v13  # noqa: E402

from olmoearth_pretrain.data.lean_loader import (  # noqa: E402
    CompactSourceConfig,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket  # noqa: E402
from olmoearth_pretrain.train.lean.gpu_batch import (  # noqa: E402
    SENTINEL2,
    GpuBatchAssembler,
    build_layouts,
    cloud_snow_flags,
)
from olmoearth_pretrain.train.lean.phenology import (  # noqa: E402
    DEFAULT_MIN_MONTHS,
    MONTHS,
    PHENO_DIM,
    PHENO_FEATURES,
    S2_BANDS,
    S2_REFLECTANCE_SCALE,
    PhenologyTargets,
    calendar_bins,
)

SENTINEL1 = "sentinel1"


def main() -> None:
    """Accumulate the statistics and write them."""
    p = argparse.ArgumentParser()
    p.add_argument("--compact-dir", default=rc.COMPACT_C32)
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", default=None)
    p.add_argument("--cloud", default="cloud_snow")
    p.add_argument("--min-months", type=int, default=DEFAULT_MIN_MONTHS)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    out = Path(a.out or Path(a.compact_dir) / "stats" / "pheno_stats.npz")
    torch.set_num_threads(a.threads)
    common = lean_bench.common_components("pheno_stats")
    base = v13.build_dataloader_config(common)
    source = CompactSourceConfig(
        compact_dir=a.compact_dir,
        training_modalities=common.training_modalities,
        num_samples=None,
        in_memory=False,
    ).build()
    source.prepare()
    crop = source.crop_px
    bucket = LeanBucket(1, crop, MONTHS, 1)
    loader = LeanDataLoaderConfig(
        work_dir=tempfile.mkdtemp(prefix="pheno_stats_"),
        global_batch_size=a.batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=a.seed,
        masking_config=base.masking_config,
        tokenization_config=base.tokenization_config,
        buckets=[bucket],
        num_io_threads=a.threads,
        prefetch_batches=4,
        timeline_inputs=True,
    ).build(source)
    loader.reshuffle(1)
    assert base.masking_config is not None
    strategy = base.masking_config.build()
    layouts = build_layouts(
        source.training_modalities,
        source.multitemporal,
        list(strategy.only_decode_modalities),
        strategy.tokenization_config,
        source.unsigned16,
    )
    assembler = GpuBatchAssembler(layouts, 0.5, 0.5, 0.5)
    phenology = PhenologyTargets(None, a.cloud, a.min_months)
    j2 = assembler.multitemporal.index(SENTINEL2)
    j1 = assembler.multitemporal.index(SENTINEL1)
    count = np.zeros(PHENO_DIM, np.float64)
    total = np.zeros(PHENO_DIM, np.float64)
    total_sq = np.zeros(PHENO_DIM, np.float64)
    pixels = 0
    flagged = observed = 0.0
    month_hist = np.zeros(MONTHS + 1, np.int64)
    start = time.monotonic()
    steps = -(-a.rows // a.batch)
    for i, batch in enumerate(loader):
        if i >= steps:
            break
        data = batch.data
        raw = data.raw
        with torch.no_grad():
            s2 = assembler.timeline_pixels(
                raw, data.col0, SENTINEL2, crop, phenology.s2_bands
            ).flatten(1, 2)
            s1 = assembler.timeline_pixels(raw, data.col0, SENTINEL1, crop).flatten(
                1, 2
            )
            assert data.timeline_valid is not None
            assert data.timeline_month is not None
            valid_t, month_t = data.timeline_valid, data.timeline_month
            feats, valid = phenology.pixel_features(
                s2, s1, valid_t[:, j2], valid_t[:, j1], month_t[:, j2], month_t[:, j1]
            )
            # Diagnostics: the flagged share and valid calendar months per pixel.
            slot_valid = valid_t[:, j2][:, None, :].expand(-1, s2.shape[1], -1)
            refl = s2 * S2_REFLECTANCE_SCALE
            band = {name: i for i, name in enumerate(S2_BANDS)}
            flags = cloud_snow_flags(
                refl[..., band["B02"]],
                refl[..., band["B03"]],
                refl[..., band["B08"]],
                refl[..., band["B11"]],
                slot_valid,
                snow=a.cloud == "cloud_snow",
            )
            if a.cloud != "off":
                flagged += float(flags.sum())
            observed += float(slot_valid.sum())
            ok = slot_valid & ~flags if a.cloud != "off" else slot_valid
            _, months = calendar_bins(s2[..., :1], ok, month_t[:, j2])
            month_hist += np.bincount(
                (months > 0).sum(-1).flatten().numpy(), minlength=MONTHS + 1
            )
        f = feats.double().numpy().reshape(-1, PHENO_DIM)
        v = valid.numpy().reshape(-1, PHENO_DIM)
        fv = np.where(v, f, 0.0)
        count += v.sum(0)
        total += fv.sum(0)
        total_sq += (fv**2).sum(0)
        pixels += f.shape[0]
        if i % 16 == 0:
            print(
                f"{(i + 1) * a.batch} rows, {pixels} px, {time.monotonic() - start:.0f}s",
                flush=True,
            )
    mean = total / np.maximum(count, 1)
    var = np.maximum(total_sq / np.maximum(count, 1) - mean**2, 0.0)
    std = np.sqrt(var)
    valid_frac = count / max(pixels, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        features=np.array(PHENO_FEATURES),
        mean=mean,
        std=std,
        count=count,
        valid_frac=valid_frac,
        rows=np.int64(min(steps, i + 1) * a.batch),
        pixels=np.int64(pixels),
        cloud=np.array(a.cloud),
        min_months=np.int64(a.min_months),
        compact_dir=np.array(a.compact_dir),
        build_id=np.array(str(source.meta.get("build_id"))),
    )
    summary = {
        "out": str(out),
        "compact_dir": a.compact_dir,
        "rows": int(min(steps, i + 1) * a.batch),
        "pixels": int(pixels),
        "cloud": a.cloud,
        "min_months": a.min_months,
        "flagged_share_of_optical_obs": flagged / max(observed, 1.0),
        "valid_calendar_months_per_pixel_hist": month_hist.tolist(),
        "features": {
            name: {
                "mean": float(mean[k]),
                "std": float(std[k]),
                "valid_frac": float(valid_frac[k]),
            }
            for k, name in enumerate(PHENO_FEATURES)
        },
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=1))
    print(f"wrote {out} in {time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
