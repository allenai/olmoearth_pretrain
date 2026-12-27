"""Check that an H5 pretraining set is chunked for read_crop_only, and reads the same.

Run from the repository root on a built (or test-built) set:

    python scripts/official/v1_3/verify_chunked_h5.py H5PY_DIR --chunk-px 32

1. Layout, on --n-files random sample files. Every spatial modality array must have
   chunks (min(px*f, H), min(px*f, W), *shape[2:]) with f its image_tile_size_factor;
   other root datasets (latlon, timestamps) one chunk each; the missing-timestep masks
   contiguous; every compressed dataset exactly one filter, zstd at --zstd-level (no
   shuffle).
2. Reads, on --n-samples samples with crop arguments drawn by the v1.3 data loader:
   OlmoEarthDataset with read_crop_only=True must return exactly the full read's
   sample, and the time per sample of both is printed (one process).

Exits non-zero on any layout violation or mismatch.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_data_supply import _loader_args, build_configs  # noqa: E402

from olmoearth_pretrain.data.constants import Modality  # noqa: E402
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py  # noqa: E402

ZSTD_FILTER = 32015


def expected_chunks(name: str, shape: tuple[int, ...], chunk_px: int) -> tuple | None:
    """The chunk shape a spatial modality array should have, else None."""
    try:
        spec = Modality.get(name)
    except Exception:
        return None
    if not spec.is_spatial or len(shape) < 2:
        return None
    size = chunk_px * spec.image_tile_size_factor
    return (min(size, shape[0]), min(size, shape[1]), *shape[2:])


def check_file(path: Path, chunk_px: int, zstd_level: int) -> list[str]:
    """Layout problems in one file."""
    problems = []
    masks_group = ConvertToH5py.missing_timesteps_mask_group_name
    with h5py.File(path, "r") as h5file:

        def visit(name: str, obj: object) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            filters = []
            plist = obj.id.get_create_plist()
            for i in range(plist.get_nfilters()):
                code, _flags, values, _ = plist.get_filter(i)
                filters.append((code, tuple(values)))
            if name.startswith(masks_group + "/"):
                if obj.chunks is not None or filters:
                    problems.append(f"{name}: mask should be contiguous, uncompressed")
                return
            want = expected_chunks(name, obj.shape, chunk_px)
            if want is None:
                want = obj.shape  # one chunk, as the converter writes today
            if obj.chunks != want:
                problems.append(f"{name}: chunks {obj.chunks}, expected {want}")
            codes = [c for c, _ in filters]
            if h5py.h5z.FILTER_SHUFFLE in codes:
                problems.append(f"{name}: has a shuffle filter")
            if codes != [ZSTD_FILTER] or filters[0][1][:1] != (zstd_level,):
                problems.append(
                    f"{name}: filters {filters}, expected zstd {zstd_level}"
                )

        h5file.visititems(visit)
    return problems


def check_layout(h5py_dir: Path, args: argparse.Namespace) -> int:
    """Check --n-files random files; returns the number of files with problems."""
    files = sorted(h5py_dir.glob("sample_*.h5"))
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(files), size=min(args.n_files, len(files)), replace=False)
    bad = 0
    example: dict[str, Path] = {}
    seen_spatial: set[str] = set()
    for i in chosen:
        problems = check_file(files[i], args.chunk_px, args.zstd_level)
        with h5py.File(files[i], "r") as h5file:
            seen_spatial |= {
                k
                for k, v in h5file.items()
                if isinstance(v, h5py.Dataset)
                and expected_chunks(k, v.shape, 1) is not None
            }
        if problems:
            bad += 1
            for p in problems:
                example.setdefault(p.split(":")[0], files[i])
                if bad <= 3:
                    print(f"  {files[i].name}: {p}")
    print(
        f"layout: {len(chosen) - bad} of {len(chosen)} files as expected "
        f"(spatial modalities seen: {', '.join(sorted(seen_spatial))})"
    )
    return bad


def check_reads(h5py_dir: Path, args: argparse.Namespace) -> int:
    """read_crop_only against the full read; returns the number of mismatches."""
    work = tempfile.mkdtemp(prefix="verify_chunked_h5_")
    # Both readers read the build itself, not a node-local cache: the cache is keyed
    # by file name only, so it can hold another build's sample_*.h5 files. The full
    # read is set explicitly because the v1.3 recipe now reads crops by default.
    common = [
        f"--dataset.h5py_dir={h5py_dir}",
        f"--data_loader.work_dir={work}",
        "--data_loader.num_workers=0",
        "--dataset.cache_dir=null",
    ]
    full_config, loader_config = build_configs(
        common + ["--dataset.read_crop_only=false"]
    )
    crop_config, _ = build_configs(common + ["--dataset.read_crop_only=true"])
    # A set smaller than one global batch has no full batch, so the loader would draw
    # no crop arguments; use one batch of the whole set instead.
    probe = full_config.build()
    probe.prepare()
    assert probe.sample_indices is not None
    if len(probe.sample_indices) < loader_config.global_batch_size:
        print(
            f"  {len(probe.sample_indices)} samples, fewer than the global batch "
            f"({loader_config.global_batch_size}): drawing crops for one batch of all"
        )
        loader_config.global_batch_size = len(probe.sample_indices)
    item_args = _loader_args(full_config, loader_config, args.n_samples)
    datasets = {"full read": full_config.build(), "read_crop_only": crop_config.build()}
    for dataset in datasets.values():
        dataset.prepare()
    mismatches = 0
    for i, item in enumerate(item_args):
        np.random.seed(i)
        expected = datasets["full read"][item][1].as_dict()
        np.random.seed(i)
        actual = datasets["read_crop_only"][item][1].as_dict()
        if list(actual) != list(expected) or not all(
            actual[k].dtype == v.dtype and np.array_equal(actual[k], v)
            for k, v in expected.items()
        ):
            mismatches += 1
            print(f"  MISMATCH sample {i} {tuple(item[:4])}")
    print(f"reads: {len(item_args) - mismatches} of {len(item_args)} samples identical")
    for name, dataset in datasets.items():
        start = time.perf_counter()
        for i, item in enumerate(item_args):
            np.random.seed(i)
            dataset[item]
        ms = 1000 * (time.perf_counter() - start) / len(item_args)
        print(f"  {name}: {ms:.1f} ms per sample (one process, files cached by pass 1)")
    return mismatches


def main() -> None:
    """Run the layout and read checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("h5py_dir")
    parser.add_argument("--chunk-px", type=int, default=32)
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument("--n-files", type=int, default=500)
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--skip-reads", action="store_true")
    args = parser.parse_args()
    h5py_dir = Path(args.h5py_dir)
    bad = check_layout(h5py_dir, args)
    mismatches = 0 if args.skip_reads else check_reads(h5py_dir, args)
    if bad or mismatches:
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
