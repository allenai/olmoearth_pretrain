"""Check a compact crop set against its H5 source, sample by sample.

For random rows of the set and random v1.3-style crop arguments (patch size, grid,
token budget, target timesteps, decode-only maps excluded from the budget), draw the
crop with CompactCropDataset, then read the same window of the same H5 sample with
OlmoEarthDataset(read_crop_only=True) and compare the normalized arrays. Every array
must match exactly except sentinel1 when it is stored as float16, whose largest
normalized difference is reported.

    python scripts/fast_recipe/verify_compact_crops.py --compact DIR --rows 300
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
from upath import UPath

import olmoearth_pretrain.data.compact_dataset as compact_module
import olmoearth_pretrain.data.dataset as dataset_module
from olmoearth_pretrain.data.compact_dataset import CompactCropDataset
from olmoearth_pretrain.data.dataset import GetItemArgs, OlmoEarthDataset

V13_MODALITIES = [
    "sentinel2_l2a",
    "sentinel1",
    "landsat",
    "worldcover",
    "srtm",
    "openstreetmap_raster",
    "wri_canopy_height_map",
    "cdl",
    "worldcereal",
]
DECODE_ONLY = frozenset(V13_MODALITIES[3:])


def compare_row(
    compact: CompactCropDataset,
    h5: OlmoEarthDataset,
    position: int,
    args: GetItemArgs,
    seed: int,
) -> dict[str, float]:
    """Max abs difference per modality between the two readers for one draw."""
    real_choose = compact_module._choose_default_crop
    recorded: dict[str, Any] = {}

    def record(*a: Any, **kw: Any) -> tuple[int, int, int, int]:
        out = real_choose(*a, **kw)
        recorded["args"], recorded["kwargs"], recorded["out"] = a, kw, out
        return out

    def replay(*a: Any, **kw: Any) -> tuple[int, int, int, int]:
        # Same inputs as the compact draw, apart from the tile size.
        ra, rk = recorded["args"], recorded["kwargs"]
        assert set(a[0]) == set(ra[0]), (a[0], ra[0])
        assert a[3] == ra[3], (a[3], ra[3])
        for key in ("current_length", "sampled_hw_p", "target_t", "patch_size"):
            assert kw[key] == rk[key], (key, kw[key], rk[key])
        assert (
            kw["missing_timesteps_masks"].keys() == rk["missing_timesteps_masks"].keys()
        )
        for name, mask in kw["missing_timesteps_masks"].items():
            assert np.array_equal(mask, rk["missing_timesteps_masks"][name]), name
        start_t, max_t, start_h, start_w = recorded["out"]
        crop_h, crop_w = (int(v) for v in compact.index["crop_hw"][row])
        return start_t, max_t, crop_h + start_h, crop_w + start_w

    row = int(compact.sample_indices[position])  # type: ignore[index]
    source = int(compact.index["source_index"][row])
    compact_module._choose_default_crop = record  # type: ignore[assignment]
    try:
        np.random.seed(seed)
        _, got = compact[args]
    finally:
        compact_module._choose_default_crop = real_choose  # type: ignore[assignment]
    real_h5_choose = dataset_module._choose_default_crop
    dataset_module._choose_default_crop = replay  # type: ignore[assignment]
    try:
        _, want = h5[args._replace(idx=source)]
    finally:
        dataset_module._choose_default_crop = real_h5_choose  # type: ignore[assignment]
    got_d, want_d = got.as_dict(), want.as_dict()
    assert list(got_d) == list(want_d), (list(got_d), list(want_d))
    diffs = {}
    for name, value in want_d.items():
        other = got_d[name]
        assert other.shape == value.shape, (name, other.shape, value.shape)
        assert other.dtype == value.dtype, (name, other.dtype, value.dtype)
        if np.array_equal(other, value, equal_nan=True):
            diffs[name] = 0.0
        else:
            diffs[name] = float(np.nanmax(np.abs(other.astype(np.float64) - value)))
    return diffs


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", required=True)
    parser.add_argument("--rows", type=int, default=200)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    compact = CompactCropDataset(args.compact, V13_MODALITIES)
    compact.prepare()
    h5 = OlmoEarthDataset(
        h5py_dir=UPath(compact.meta["source"]),
        training_modalities=V13_MODALITIES,
        dtype=np.float32,
        read_crop_only=True,
    )
    rng = np.random.default_rng(args.seed)
    positions = rng.choice(
        len(compact), size=min(args.rows, len(compact)), replace=False
    )
    worst: dict[str, float] = {}
    checked = 0
    for position in positions:
        for draw in range(args.draws):
            patch_size = int(rng.integers(1, 9))
            hw_p = int(rng.integers(1, compact.crop_px // patch_size + 1))
            budget = int(rng.choice([3072, 1500, 600]))
            target_t = int(rng.integers(1, 13)) if rng.random() < 0.7 else None
            item_args = GetItemArgs(
                idx=int(position),
                patch_size=patch_size,
                sampled_hw_p=hw_p,
                token_budget=budget,
                target_t=target_t,
                budget_exclude_modalities=DECODE_ONLY,
            )
            try:
                diffs = compare_row(
                    compact, h5, int(position), item_args, int(rng.integers(1 << 31))
                )
            except ValueError as e:
                if "patch_size too small" in str(e):
                    continue
                raise
            checked += 1
            for name, diff in diffs.items():
                worst[name] = max(worst.get(name, 0.0), diff)
    print(json.dumps({"draws_checked": checked, "max_abs_diff": worst}, indent=1))
    exact = {k: v for k, v in worst.items() if k != "sentinel1"}
    assert all(v == 0.0 for v in exact.values()), exact


if __name__ == "__main__":
    main()
