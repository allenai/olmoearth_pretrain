"""Unit tests for the compact crop set: build_compact_crops and CompactCropDataset."""

import functools
import json
import os
import pickle
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin
import numpy as np
import pandas as pd
import pytest
from upath import UPath

import olmoearth_pretrain.data.compact_dataset as compact_module
import olmoearth_pretrain.data.dataset as dataset_module
from olmoearth_pretrain.data.collate import collate_single_masked_batched
from olmoearth_pretrain.data.compact_dataset import (
    INDEX_ARRAYS,
    INDEX_DIRNAME,
    CompactCropDataset,
    _npy_data_offset,
    modality_fname,
)
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataloader import OlmoEarthDataLoader
from olmoearth_pretrain.data.dataset import (
    GetItemArgs,
    OlmoEarthDataset,
    OlmoEarthDatasetConfig,
)
from olmoearth_pretrain.dataset import build_compact_crops
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py
from olmoearth_pretrain.train.masking import MaskingConfig

TILE_PX = 32
CROP_PX = 16
S2, S1, LANDSAT = "sentinel2_l2a", "sentinel1", "landsat"
WORLDCOVER, SRTM, WORLDCEREAL = "worldcover", "srtm", "worldcereal"
BUILD_MODALITIES = [S2, S1, LANDSAT, WORLDCOVER, SRTM, WORLDCEREAL]
TRAINING_MODALITIES = [
    S2,
    S1,
    LANDSAT,
    WORLDCOVER,
    Modality.WORLDCOVER_ONEHOT.name,
    SRTM,
    WORLDCEREAL,
    Modality.LATLON.name,
]
DECODE_ONLY = frozenset({WORLDCOVER, SRTM, WORLDCEREAL})

# Per sample: number of timestamps, then per multitemporal modality its mask (None: the
# modality is stored without a mask) and number of stored timesteps; then which static
# maps it has. Modalities left out are absent.
SAMPLES: list[dict[str, Any]] = [
    {
        "timestamps": 12,
        S2: ([True] * 12, 12),
        S1: ([True, False] * 6, 6),
        LANDSAT: ([False, True, True] * 4, 8),
        "static": [WORLDCOVER, SRTM, WORLDCEREAL],
    },
    {
        "timestamps": 12,
        S2: ([False] * 2 + [True] * 10, 10),
        S1: ([False] * 3 + [True] * 9, 9),
        "static": [SRTM],
    },
    {
        "timestamps": 6,
        S2: ([True] * 6, 6),
        LANDSAT: ([True, False, False, True, True, False], 3),
        "static": [WORLDCOVER, WORLDCEREAL],
    },
    {
        # sentinel2 without a mask: the H5 reader does not shift it, though the
        # sentinel1 mask drops the first four timestamps.
        "timestamps": 12,
        S2: (None, 12),
        S1: ([False] * 4 + [True] * 8, 8),
        "static": [WORLDCOVER, SRTM],
    },
    {
        # Invalid: a full mask but 11 timesteps stored.
        "timestamps": 12,
        S2: ([True] * 12, 11),
        "static": [WORLDCOVER],
    },
    {
        # No multitemporal modality: built, but dropped by prepare().
        "timestamps": 12,
        "static": [WORLDCOVER, SRTM],
    },
    {
        "timestamps": 12,
        S2: ([False] * 5 + [True] * 4 + [False] * 3, 4),
        LANDSAT: ([True] * 12, 12),
        S1: ([True] * 7 + [False] * 5, 7),
        "static": [WORLDCOVER, SRTM, WORLDCEREAL],
    },
]


def _write_h5_samples(h5py_dir: Path) -> None:
    """Write SAMPLES as spatially chunked zstd H5 files plus the metadata csv."""
    rng = np.random.default_rng(0)
    rows = []
    for index, sample in enumerate(SAMPLES):
        path = h5py_dir / ConvertToH5py.sample_file_pattern.format(index=index)
        with h5py.File(path, "w") as h5file:

            def put(name: str, data: np.ndarray) -> None:
                chunks = (8, 8, *data.shape[2:])
                h5file.create_dataset(
                    name, data=data, chunks=chunks, **hdf5plugin.Zstd()
                )

            num_timestamps = sample["timestamps"]
            h5file.create_dataset(
                "timestamps",
                data=np.stack(
                    [
                        rng.integers(1, 28, num_timestamps),
                        np.arange(num_timestamps),
                        np.full(num_timestamps, 2021),
                    ],
                    axis=1,
                ).astype(np.int32),
            )
            h5file.create_dataset(
                "latlon", data=rng.uniform(-60, 60, 2).astype(np.float32)
            )
            masks = h5file.create_group(ConvertToH5py.missing_timesteps_mask_group_name)
            for name in (S2, S1, LANDSAT):
                if name not in sample:
                    continue
                mask, steps = sample[name]
                shape = (TILE_PX, TILE_PX, steps, Modality.get(name).num_bands)
                if name == S1:
                    data = rng.normal(-12, 5, shape).astype(np.float32)
                else:
                    data = rng.integers(1, 10000, shape).astype(np.uint16)
                put(name, data)
                if mask is not None:
                    masks.create_dataset(name, data=np.array(mask))
            static = sample["static"]
            if WORLDCOVER in static:
                codes = np.array(
                    [0, 10, 20, 30, 40, 50, 60, 80, 95, 100], dtype=np.uint8
                )
                put(WORLDCOVER, rng.choice(codes, (TILE_PX, TILE_PX, 1, 1)))
            if SRTM in static:
                put(
                    SRTM,
                    rng.integers(-50, 3000, (TILE_PX, TILE_PX, 1, 1)).astype(np.int32),
                )
            if WORLDCEREAL in static:
                values = np.array([-1.0, 0.0, 100.0], dtype=np.float32)
                put(WORLDCEREAL, rng.choice(values, (TILE_PX, TILE_PX, 1, 8)))
        rows.append({"sample_index": index})
    pd.DataFrame(rows).to_csv(
        h5py_dir / ConvertToH5py.sample_metadata_fname, index=False
    )


@pytest.fixture(scope="module")
def h5_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """H5 source samples."""
    path = tmp_path_factory.mktemp("h5")
    _write_h5_samples(path)
    return path


def _build(h5_dir: Path, out: Path, *extra: str) -> Path:
    build_compact_crops.main(
        [
            "--source",
            str(h5_dir),
            "--out",
            str(out),
            "--crop-px",
            str(CROP_PX),
            "--tile-px",
            str(TILE_PX),
            "--workers",
            "2",
            "--chunk-rows",
            "2",
            "--modalities",
            *BUILD_MODALITIES,
            *extra,
        ]
    )
    return out


@pytest.fixture(scope="module")
def compact_f32(h5_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A compact set with sentinel1 kept in float32 (every array exact)."""
    return _build(
        h5_dir, tmp_path_factory.mktemp("c_f32"), "--storage-dtype", "sentinel1=float32"
    )


@pytest.fixture(scope="module")
def compact_default(h5_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A compact set with the default stored dtypes (sentinel1 in float16)."""
    return _build(h5_dir, tmp_path_factory.mktemp("c_default"))


def _compare(
    compact: CompactCropDataset,
    h5: OlmoEarthDataset,
    args: GetItemArgs,
    seed: int,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, float]:
    """Draw a crop with the compact set; read the same window from H5; diff them."""
    real_choose = dataset_module._choose_default_crop
    recorded: dict[str, Any] = {}

    def record(*a: Any, **kw: Any) -> tuple[int, int, int, int]:
        out = real_choose(*a, **kw)
        recorded.update(args=a, kwargs=kw, out=out)
        return out

    row = int(compact.sample_indices[args.idx])  # type: ignore[index]

    def replay(*a: Any, **kw: Any) -> tuple[int, int, int, int]:
        ra, rk = recorded["args"], recorded["kwargs"]
        assert set(a[0]) == set(ra[0])
        assert a[3] == ra[3]
        for key in ("current_length", "sampled_hw_p", "target_t", "patch_size"):
            assert kw[key] == rk[key], key
        masks, compact_masks = (
            kw["missing_timesteps_masks"],
            rk["missing_timesteps_masks"],
        )
        assert masks.keys() == compact_masks.keys()
        for name, mask in masks.items():
            assert np.array_equal(mask, compact_masks[name]), name
        start_t, max_t, start_h, start_w = recorded["out"]
        crop_h, crop_w = (int(v) for v in compact.index["crop_hw"][row])
        return start_t, max_t, crop_h + start_h, crop_w + start_w

    with monkeypatch.context() as m:
        m.setattr(compact_module, "_choose_default_crop", record)
        np.random.seed(seed)
        _, got = compact[args]
    source = int(compact.index["source_index"][row])
    with monkeypatch.context() as m:
        m.setattr(dataset_module, "_choose_default_crop", replay)
        _, want = h5[args._replace(idx=source)]
    got_d, want_d = got.as_dict(), want.as_dict()
    assert list(got_d) == list(want_d)
    diffs = {}
    for name, value in want_d.items():
        other = got_d[name]
        assert value is not None and other is not None
        assert other.shape == value.shape, name
        assert other.dtype == value.dtype, name
        diffs[name] = float(np.abs(other.astype(np.float64) - value).max())
    return diffs


# (patch_size, sampled_hw_p, token_budget, target_t)
SHAPES = [
    (1, 16, 3072, None),
    (2, 8, 3072, 12),
    (4, 4, 600, 5),
    (1, 6, 800, None),
    (1, 3, 400, 2),
    (8, 2, 3072, 7),
    (16, 1, 300, None),
]


@pytest.mark.parametrize("normalize", [True, False])
def test_matches_h5_read_crop_only(
    h5_dir: Path,
    compact_f32: Path,
    normalize: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same arrays as the H5 reader for the same window, crop draw and normalization."""
    compact = CompactCropDataset(compact_f32, TRAINING_MODALITIES, normalize=normalize)
    compact.prepare()
    h5 = OlmoEarthDataset(
        h5py_dir=UPath(h5_dir),
        training_modalities=TRAINING_MODALITIES,
        dtype=np.float32,
        normalize=normalize,
        read_crop_only=True,
    )
    for idx in range(len(compact)):
        for patch_size, hw_p, budget, target_t in SHAPES:
            args = GetItemArgs(
                idx,
                patch_size,
                hw_p,
                budget,
                target_t=target_t,
                budget_exclude_modalities=DECODE_ONLY,
            )
            for seed in range(3):
                diffs = _compare(compact, h5, args, seed, monkeypatch)
                assert all(d == 0 for d in diffs.values()), (idx, args, diffs)


def test_float16_sentinel1_is_close(
    h5_dir: Path, compact_default: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sentinel1 stored as float16 is within float16 rounding; the rest is exact."""
    compact = CompactCropDataset(compact_default, TRAINING_MODALITIES)
    compact.prepare()
    assert compact.meta["checks"]["float16_max_abs_err_raw"] > 0
    h5 = OlmoEarthDataset(
        h5py_dir=UPath(h5_dir),
        training_modalities=TRAINING_MODALITIES,
        dtype=np.float32,
        read_crop_only=True,
    )
    for idx in range(len(compact)):
        args = GetItemArgs(idx, 2, 8, 3072, budget_exclude_modalities=DECODE_ONLY)
        diffs = _compare(compact, h5, args, idx, monkeypatch)
        assert diffs.pop(S1) < 1e-3
        assert all(d == 0 for d in diffs.values()), diffs


def test_two_windows_per_sample(
    h5_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--windows-per-sample 2: every sample twice, each row matches the H5 reader."""
    out = _build(h5_dir, tmp_path / "x2", "--windows-per-sample", "2")
    compact = CompactCropDataset(out, TRAINING_MODALITIES)
    assert compact.num_rows == 2 * len(SAMPLES)
    source_index = np.asarray(compact.index["source_index"])
    assert np.array_equal(np.bincount(source_index), [2] * len(SAMPLES))
    plan = np.load(out / build_compact_crops.PLAN_FNAME)
    assert np.array_equal(plan["pair_index"] // 2, source_index)
    assert compact.meta["windows_per_sample"] == 2
    compact.prepare()
    h5 = OlmoEarthDataset(
        h5py_dir=UPath(h5_dir),
        training_modalities=TRAINING_MODALITIES,
        dtype=np.float32,
        read_crop_only=True,
    )
    for idx in range(len(compact)):
        args = GetItemArgs(idx, 1, 12, 3072, budget_exclude_modalities=DECODE_ONLY)
        diffs = _compare(compact, h5, args, idx, monkeypatch)
        assert diffs.pop(S1) < 1e-3
        assert all(d == 0 for d in diffs.values()), diffs


def test_plan_file_sub_out_and_raw_side(
    h5_dir: Path,
    compact_default: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--plan-file / --sub-out / --raw-side: the planned windows, read once.

    The main set's rows are the H5 reader's at the planned windows; the sub set's rows
    are the main rows' sub windows (same index arrays but crop_hw); the raw side crops
    are the H5 dataset's, absent samples zeros with present False.
    """
    import shutil

    src = tmp_path / "h5"
    shutil.copytree(h5_dir, src)
    raster = {}
    for i in (0, 2, 3):
        values = (
            np.arange(TILE_PX * TILE_PX, dtype=np.uint16).reshape(TILE_PX, TILE_PX)
            + 1000 * i
        )
        raster[i] = values
        path = src / ConvertToH5py.sample_file_pattern.format(index=i)
        with h5py.File(path, "a") as f:
            f.create_dataset("eurocrops", data=values[:, :, None, None])
    rng = np.random.default_rng(4)
    n = len(SAMPLES)
    order = rng.permutation(n)
    crop_hw = rng.integers(0, TILE_PX - CROP_PX + 1, size=(n, 2))
    sub = 8
    sub_hw = crop_hw + rng.integers(0, CROP_PX - sub + 1, size=(n, 2))
    plan_path = tmp_path / "plan.npz"
    np.savez(
        plan_path,
        source_index=order,
        crop_hw=crop_hw,
        sub_crop_hw=sub_hw,
        crop_px=CROP_PX,
        sub_crop_px=sub,
    )
    out, sub_out = tmp_path / "main", tmp_path / "sub"
    _build(
        src,
        out,
        "--plan-file",
        str(plan_path),
        "--sub-out",
        str(sub_out),
        "--sub-crop-px",
        str(sub),
        "--raw-side",
        "eurocrops",
    )
    main_index = {k: np.load(out / INDEX_DIRNAME / f"{k}.npy") for k in INDEX_ARRAYS}
    sub_index = {k: np.load(sub_out / INDEX_DIRNAME / f"{k}.npy") for k in INDEX_ARRAYS}
    assert np.array_equal(main_index["source_index"], order)
    assert np.array_equal(main_index["crop_hw"], crop_hw)
    assert np.array_equal(sub_index["crop_hw"], sub_hw)
    for key in INDEX_ARRAYS:
        if key != "crop_hw":
            assert np.array_equal(main_index[key], sub_index[key]), key
    for name in BUILD_MODALITIES:
        a = np.load(out / modality_fname(name))
        b = np.load(sub_out / modality_fname(name))
        assert b.shape == (n, sub, sub, *a.shape[3:])
        for r in range(n):
            dh, dw = sub_hw[r] - crop_hw[r]
            assert np.array_equal(b[r], a[r, dh : dh + sub, dw : dw + sub]), name
    for root, px, hw in ((out, CROP_PX, crop_hw), (sub_out, sub, sub_hw)):
        raw = np.load(root / "raw_side" / "eurocrops.npy")
        present = np.load(root / "raw_side" / "eurocrops_present.npy")
        assert raw.dtype == np.uint16 and raw.shape == (n, px, px, 1, 1)
        for r, s in enumerate(order):
            h, w = hw[r]
            if s in raster:
                assert present[r]
                want = raster[s][h : h + px, w : w + px]
                assert np.array_equal(raw[r, :, :, 0, 0], want)
            else:
                assert not present[r] and not raw[r].any()
        meta = CompactCropDataset(root, TRAINING_MODALITIES).meta
        assert meta["crop_px"] == px and meta["raw_side"]["eurocrops"]["rows_present"]
    assert CompactCropDataset(sub_out, TRAINING_MODALITIES).meta["sub_of"] == str(out)
    # The main rows are the H5 reader's at the planned windows.
    compact = CompactCropDataset(out, TRAINING_MODALITIES)
    compact.prepare()
    h5 = OlmoEarthDataset(
        h5py_dir=UPath(h5_dir),
        training_modalities=TRAINING_MODALITIES,
        dtype=np.float32,
        read_crop_only=True,
    )
    for idx in range(len(compact)):
        args = GetItemArgs(idx, 2, 8, 3072, budget_exclude_modalities=DECODE_ONLY)
        diffs = _compare(compact, h5, args, idx, monkeypatch)
        assert diffs.pop(S1) < 1e-3
        assert all(d == 0 for d in diffs.values()), diffs
    # Resuming with the same plan finishes; another plan is refused.
    os.remove(out / build_compact_crops.PARTS_DIRNAME / f"{2:09d}.npz")
    _build(src, out, "--plan-file", str(plan_path), "--sub-out", str(sub_out),
           "--sub-crop-px", str(sub), "--raw-side", "eurocrops")  # fmt: skip
    assert np.array_equal(np.load(out / INDEX_DIRNAME / "crop_hw.npy"), crop_hw)
    np.savez(plan_path, source_index=order[::-1], crop_hw=crop_hw, sub_crop_hw=sub_hw)
    with pytest.raises(ValueError, match="another plan"):
        _build(src, out, "--plan-file", str(plan_path), "--sub-out", str(sub_out),
               "--sub-crop-px", str(sub))  # fmt: skip
    bad = tmp_path / "bad.npz"
    np.savez(bad, source_index=order, crop_hw=crop_hw, sub_crop_hw=crop_hw + CROP_PX)
    with pytest.raises(ValueError, match="sub window"):
        _build(src, tmp_path / "x", "--plan-file", str(bad), "--sub-out",
               str(tmp_path / "y"), "--sub-crop-px", str(sub))  # fmt: skip
    with pytest.raises(ValueError, match="needs --plan-file"):
        _build(src, tmp_path / "z", "--sub-out", str(tmp_path / "w"))


def test_plan_file_multi_source(h5_dir: Path, tmp_path: Path) -> None:
    """A plan with source_dirs / source_set reads each row from its own H5 source.

    Two sources (copies of the samples, the second with an ``open_set`` raster and its
    Sentinel-2 values shifted) mixed row by row: every valid row's arrays are its
    source's crop at the planned window, the raw side is present only on the second
    source's rows (uint16), and meta.json / plan.npz record the sources.
    """
    import shutil

    a, b = tmp_path / "a", tmp_path / "b"
    shutil.copytree(h5_dir, a)
    shutil.copytree(h5_dir, b)
    raster = {}
    for i in range(len(SAMPLES)):
        path = b / ConvertToH5py.sample_file_pattern.format(index=i)
        with h5py.File(path, "a") as f:
            values = (
                np.arange(TILE_PX * TILE_PX, dtype=np.uint16).reshape(TILE_PX, TILE_PX)
                + 7 * i
            )
            raster[i] = values
            f.create_dataset("open_set", data=values[:, :, None, None])
            if S2 in f:
                data = f[S2][()]
                del f[S2]
                f.create_dataset(S2, data=data + 1, **hdf5plugin.Zstd())
    rng = np.random.default_rng(5)
    n = 2 * len(SAMPLES)
    source_set = np.repeat([0, 1], len(SAMPLES))[rng.permutation(n)]
    source_index = np.concatenate([rng.permutation(len(SAMPLES))] * 2)
    crop_hw = rng.integers(0, TILE_PX - CROP_PX + 1, size=(n, 2))
    plan_path = tmp_path / "plan.npz"
    np.savez(
        plan_path,
        source_dirs=np.array([str(a), str(b)]),
        source_set=source_set,
        source_index=source_index,
        crop_hw=crop_hw,
        crop_px=CROP_PX,
    )
    out = tmp_path / "multi"
    _build(a, out, "--plan-file", str(plan_path), "--raw-side", "open_set")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["sources"] == [str(a), str(b)]
    assert meta["rows_per_source"] == np.bincount(source_set, minlength=2).tolist()
    assert np.array_equal(
        np.load(out / build_compact_crops.PLAN_FNAME)["source_set"], source_set
    )
    s2 = np.load(out / modality_fname(S2))
    raw = np.load(out / "raw_side" / "open_set.npy")
    present = np.load(out / "raw_side" / "open_set_present.npy")
    valid = np.load(out / INDEX_DIRNAME / "valid.npy")
    assert raw.dtype == np.uint16
    assert not valid.all() and valid.any()  # SAMPLES holds deliberately bad samples
    assert np.array_equal(present[valid], source_set[valid] == 1)
    filled = np.load(out / INDEX_DIRNAME / "filled.npy")
    for r in np.flatnonzero(valid):
        h, w = crop_hw[r]
        src = [a, b][source_set[r]]
        path = src / ConvertToH5py.sample_file_pattern.format(index=source_index[r])
        with h5py.File(path, "r") as f:
            if S2 not in f:
                continue
            want = f[S2][h : h + CROP_PX, w : w + CROP_PX]
        slots = np.flatnonzero(filled[r, 0])
        assert np.array_equal(s2[r][:, :, slots], want[:, :, : len(slots)]), r
        if source_set[r] == 1:
            assert np.array_equal(
                raw[r, :, :, 0, 0],
                raster[source_index[r]][h : h + CROP_PX, w : w + CROP_PX],
            )
    bad = tmp_path / "bad.npz"
    np.savez(bad, source_dirs=np.array([str(b)]), source_set=np.zeros(n, int),
             source_index=source_index, crop_hw=crop_hw)  # fmt: skip
    with pytest.raises(ValueError, match="source_dirs"):
        _build(a, tmp_path / "x", "--plan-file", str(bad))


def test_build_records_invalid_rows_and_prepare_filters(compact_default: Path) -> None:
    """The full-mask-but-short sample is invalid; prepare drops it and map-only rows."""
    compact = CompactCropDataset(compact_default, TRAINING_MODALITIES)
    source_index = np.asarray(compact.index["source_index"])
    valid = np.asarray(compact.index["valid"])
    assert sorted(source_index[~valid]) == [4]
    assert compact.meta["checks"]["invalid_rows"] == 1
    compact.prepare()
    assert compact.sample_indices is not None
    assert sorted(source_index[compact.sample_indices]) == [0, 1, 2, 3, 6]
    assert compact.latlon_distribution is not None
    assert compact.latlon_distribution.shape == (5, 2)
    # Rows are a seeded permutation of the source; each has a crop inside the tile.
    assert sorted(source_index) == list(range(len(SAMPLES)))
    crop_hw = np.asarray(compact.index["crop_hw"])
    assert crop_hw.min() >= 0 and crop_hw.max() <= TILE_PX - CROP_PX


def test_num_samples_and_dataset_percentage(compact_default: Path) -> None:
    """num_samples keeps a prefix of the rows; dataset_percentage subsamples it."""
    full = CompactCropDataset(compact_default, [S2, S1])
    full.prepare()
    prefix = CompactCropDataset(compact_default, [S2, S1], num_samples=4)
    prefix.prepare()
    assert prefix.sample_indices is not None and full.sample_indices is not None
    assert set(prefix.sample_indices) == {r for r in full.sample_indices if r < 4}
    half = CompactCropDataset(compact_default, [S2, S1], dataset_percentage=0.5, seed=3)
    half.prepare()
    assert len(half) == len(full) // 2
    assert prefix.fingerprint != full.fingerprint
    with pytest.raises(ValueError):
        CompactCropDataset(compact_default, [S2], num_samples=100).prepare()


def test_rejects_unstored_modality_and_large_crops(compact_default: Path) -> None:
    """Modalities not in the set and crops larger than the stored crop are errors."""
    with pytest.raises(ValueError, match="not stored"):
        CompactCropDataset(compact_default, [S2, "openstreetmap_raster"])
    compact = CompactCropDataset(compact_default, [S2, S1])
    compact.prepare()
    with pytest.raises(ValueError, match="tile_size"):
        compact[GetItemArgs(0, 2, CROP_PX // 2 + 1, 3072)]


def test_pickles_without_open_files(compact_default: Path) -> None:
    """Workers get a small pickle and reopen the files themselves."""
    compact = CompactCropDataset(compact_default, [S2, S1, WORLDCOVER])
    compact.prepare()
    np.random.seed(0)
    _, before = compact[GetItemArgs(0, 1, 8, 3072)]
    payload = pickle.dumps(compact)
    assert len(payload) < 100_000
    clone = pickle.loads(payload)
    np.random.seed(0)
    _, after = clone[GetItemArgs(0, 1, 8, 3072)]
    for name, value in before.as_dict().items():
        assert np.array_equal(value, after.as_dict()[name])


def test_resume_rebuilds_missing_chunks(
    h5_dir: Path, compact_default: Path, tmp_path: Path
) -> None:
    """A build interrupted after some chunks resumes to the same arrays."""
    out = _build(h5_dir, tmp_path / "resumed")
    # Lose the part file of rows 2-3 and clobber their data.
    os.remove(out / build_compact_crops.PARTS_DIRNAME / f"{2:09d}.npz")
    offset, shape, dtype = _npy_data_offset(str(out / modality_fname(S2)))
    row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
    with open(out / modality_fname(S2), "r+b") as f:
        f.seek(offset + 2 * row_bytes)
        f.write(b"\xff" * 2 * row_bytes)
    _build(h5_dir, out)
    for name in INDEX_ARRAYS:
        a = np.load(out / INDEX_DIRNAME / f"{name}.npy")
        b = np.load(compact_default / INDEX_DIRNAME / f"{name}.npy")
        assert np.array_equal(a, b), name
    for name in BUILD_MODALITIES:
        a = np.load(out / modality_fname(name), mmap_mode="r")
        b = np.load(compact_default / modality_fname(name), mmap_mode="r")
        assert np.array_equal(a, b), name


def test_read_threads_and_prewarm(compact_default: Path) -> None:
    """Concurrent reads and prewarming give the same samples."""
    plain = CompactCropDataset(compact_default, TRAINING_MODALITIES)
    plain.prepare()
    threaded = CompactCropDataset(
        compact_default, TRAINING_MODALITIES, read_threads=3, prewarm=True
    )
    threaded.prepare()
    for idx in range(len(plain)):
        args = GetItemArgs(idx, 2, 8, 3072, budget_exclude_modalities=DECODE_ONLY)
        np.random.seed(idx)
        _, want = plain[args]
        np.random.seed(idx)
        _, got = threaded[args]
        for name, value in want.as_dict().items():
            assert np.array_equal(got.as_dict()[name], value), name
    assert len(pickle.dumps(threaded)) < 100_000


def test_h5_config_unchanged_without_compact(h5_dir: Path) -> None:
    """Without compact_crop_dir the config builds the H5 dataset, as before."""
    dataset = OlmoEarthDatasetConfig(
        h5py_dir=str(h5_dir), training_modalities=[S2, S1]
    ).build()
    assert isinstance(dataset, OlmoEarthDataset)
    with pytest.raises(ValueError, match="compact_crop_dir"):
        OlmoEarthDatasetConfig(
            h5py_dir=str(h5_dir), training_modalities=[S2], compact_prewarm=True
        ).build()


def test_dataset_config_switch(compact_default: Path) -> None:
    """compact_crop_dir on the H5 dataset config builds a CompactCropDataset."""
    config = OlmoEarthDatasetConfig(
        h5py_dir="/unused",
        training_modalities=[S2, S1],
        compact_crop_dir=str(compact_default),
        compact_num_samples=3,
        compact_read_threads=2,
        read_crop_only=True,
    )
    dataset = config.build()
    assert isinstance(dataset, CompactCropDataset)
    assert dataset.num_samples == 3
    assert dataset.read_threads == 2
    with pytest.raises(ValueError, match="apply_cutmix"):
        OlmoEarthDatasetConfig(
            h5py_dir="/unused",
            training_modalities=[S2],
            compact_crop_dir=str(compact_default),
            apply_cutmix=True,
        ).build()


def _loader(
    dataset: CompactCropDataset, tmp_path: Path, tile_size: int
) -> OlmoEarthDataLoader:
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    return OlmoEarthDataLoader(
        dataset=dataset,
        work_dir=tmp_path,
        global_batch_size=2,
        dp_world_size=1,
        dp_rank=0,
        fs_local_rank=0,
        seed=0,
        shuffle=True,
        num_workers=0,
        collator=functools.partial(
            collate_single_masked_batched,
            transform=None,
            masking_strategy=masking_strategy,
        ),
        target_device_type="cpu",
        token_budget=3072,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=list(range(1, 17)) + [18, 20, 24, 28, 32],
        tile_size=tile_size,
        masking_strategy=masking_strategy,
        num_masked_views=1,
    )


def test_data_loader(compact_default: Path, tmp_path: Path) -> None:
    """The loader iterates the set when tile_size fits the crop, and refuses otherwise."""
    dataset = CompactCropDataset(compact_default, [S2, S1, LANDSAT, WORLDCOVER, SRTM])
    dataset.prepare()
    with pytest.raises(ValueError, match="tile_size"):
        _loader(dataset, tmp_path, tile_size=128)
    loader = _loader(dataset, tmp_path, tile_size=CROP_PX)
    loader.reshuffle(epoch=1)
    batches: list[Any] = list(loader._iter_batches())
    assert len(batches) == len(dataset) // 2
    for patch_size, masked, _ in batches:
        height = masked.sentinel2_l2a.shape[1]
        assert height <= CROP_PX
        assert height % patch_size == 0
