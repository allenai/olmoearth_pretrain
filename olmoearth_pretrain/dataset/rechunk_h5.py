"""Copy pretraining H5 files with each spatial array split into square spatial chunks.

The converter stores every modality as one compressed chunk per 128x128 tile, so a
reader decompresses the whole tile even when it keeps a small crop. With the arrays
chunked in space, OlmoEarthDataset(read_crop_only=True) decompresses only the chunks
its crop touches. The values, dtypes, compression filters, groups and attributes are
unchanged; only the chunk layout of the spatial arrays differs.

Usage:
    python -m olmoearth_pretrain.dataset.rechunk_h5 SRC_DIR DST_DIR \
        [--chunk-px 32] [--indices-file idx.npy] [--workers N]
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
from collections.abc import Iterable
from pathlib import Path

import h5py

# The source files use the zstd filter from hdf5plugin.
import hdf5plugin  # noqa: F401
import numpy as np

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.dataset.convert_to_h5py import ConvertToH5py

logger = logging.getLogger(__name__)


def _spatial_chunks(
    name: str, shape: tuple[int, ...], chunk_px: int
) -> tuple[int, ...] | None:
    """Chunk shape for a modality array, or None to keep its layout.

    Spatial modalities are stored [H, W, ...]; each chunk spans chunk_px pixels at the
    base resolution in H and W (scaled by the modality's tile size factor) and the
    whole of the other axes, so a spatial crop reads every timestep and band of the
    chunks it touches.
    """
    try:
        spec = Modality.get(name)
    except Exception:
        return None
    if not spec.is_spatial or len(shape) < 2:
        return None
    size = chunk_px * spec.image_tile_size_factor
    return (min(size, shape[0]), min(size, shape[1]), *shape[2:])


def _copy_dataset(
    dst_parent: h5py.Group, name: str, src: h5py.Dataset, chunk_px: int
) -> None:
    """Copy one dataset, rechunking it if it is a spatial modality array."""
    data = src[()]
    kwargs: dict = {}
    chunks = _spatial_chunks(name, src.shape, chunk_px) if src.chunks else None
    if chunks is not None or src.chunks is not None:
        kwargs["chunks"] = chunks if chunks is not None else src.chunks
        plist = src.id.get_create_plist()
        for i in range(plist.get_nfilters()):
            code, _flags, values, _name = plist.get_filter(i)
            if code == h5py.h5z.FILTER_SHUFFLE:
                kwargs["shuffle"] = True
            elif code == h5py.h5z.FILTER_FLETCHER32:
                kwargs["fletcher32"] = True
            else:
                if "compression" in kwargs:
                    raise ValueError(f"{name}: more than one compression filter")
                # h5py reads a small integer compression as a gzip level, so the
                # built-in filters go by name.
                if code == h5py.h5z.FILTER_DEFLATE:
                    kwargs["compression"] = "gzip"
                    kwargs["compression_opts"] = values[0]
                elif code == h5py.h5z.FILTER_LZF:
                    kwargs["compression"] = "lzf"
                else:
                    kwargs["compression"] = code
                    kwargs["compression_opts"] = tuple(values)
    dst = dst_parent.create_dataset(name, data=data, **kwargs)
    for key, value in src.attrs.items():
        dst.attrs[key] = value


def _copy_group(src: h5py.Group, dst: h5py.Group, chunk_px: int) -> None:
    for key, value in src.attrs.items():
        dst.attrs[key] = value
    for name, item in src.items():
        if isinstance(item, h5py.Group):
            _copy_group(item, dst.create_group(name), chunk_px)
        else:
            _copy_dataset(dst, name, item, chunk_px)


def rechunk_h5_file(src_path: str | Path, dst_path: str | Path, chunk_px: int) -> None:
    """Write a copy of one H5 file with its spatial arrays chunked chunk_px square.

    The copy is written to a temporary name and renamed, so a partial file is never
    left at dst_path.
    """
    dst_path = Path(dst_path)
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    with h5py.File(src_path, "r") as src, h5py.File(tmp_path, "w") as dst:
        _copy_group(src, dst, chunk_px)
    os.replace(tmp_path, dst_path)


def _rechunk_one(args: tuple[str, str, int]) -> int:
    src_path, dst_path, chunk_px = args
    if os.path.exists(dst_path):
        return 0
    rechunk_h5_file(src_path, dst_path, chunk_px)
    return 1


def rechunk_h5_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    indices: Iterable[int],
    chunk_px: int = 32,
    workers: int | None = None,
) -> int:
    """Rechunk the sample files with the given indices; returns how many were written.

    Files already in dst_dir are skipped, so an interrupted run can be resumed.
    """
    os.makedirs(dst_dir, exist_ok=True)
    pattern = ConvertToH5py.sample_file_pattern
    jobs = [
        (
            os.path.join(src_dir, pattern.format(index=int(i))),
            os.path.join(dst_dir, pattern.format(index=int(i))),
            chunk_px,
        )
        for i in indices
    ]
    workers = workers or os.cpu_count() or 1
    written = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for count in pool.imap_unordered(_rechunk_one, jobs, chunksize=16):
            written += count
    return written


def main() -> None:
    """Rechunk the sample files of an H5 dataset directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src_dir")
    parser.add_argument("dst_dir")
    parser.add_argument("--chunk-px", type=int, default=32)
    parser.add_argument(
        "--indices-file",
        help="A .npy array of sample indices; default is every sample_*.h5 in src_dir",
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.indices_file:
        indices = np.load(args.indices_file)
    else:
        indices = sorted(
            int(p.stem.split("_")[1]) for p in Path(args.src_dir).glob("sample_*.h5")
        )
    written = rechunk_h5_dir(
        args.src_dir, args.dst_dir, indices, args.chunk_px, args.workers
    )
    logger.info(f"Wrote {written} of {len(indices)} files to {args.dst_dir}")


if __name__ == "__main__":
    main()
