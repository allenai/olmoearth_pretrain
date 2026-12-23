"""Raw read throughput of a compact crop set: random whole samples, and sequential.

Random: N threads each pread one random row of every modality array (a whole stored
sample, ~658 KB for fr_c32), after the files are dropped from the page cache, so the
reads come from the file system (Weka). Sequential: N threads read consecutive 64 MB
blocks of the start of the largest array (what copying a prefix of the set to local
disk or RAM costs). Prints one JSON line per measurement.

    python scripts/fast_recipe/bench_compact_reads.py --compact /weka/.../fr_c32
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time

import numpy as np

from olmoearth_pretrain.data.compact_dataset import (
    _npy_data_offset,
    modality_fname,
    read_meta,
)


def evict(paths: list[str]) -> None:
    """Drop files from the page cache."""
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def random_rows(
    paths: list[str], num_rows: int, threads: int, seconds: float, seed: int
) -> dict:
    """Whole random samples per second with this many reader threads."""
    layout = []
    for path in paths:
        offset, shape, dtype = _npy_data_offset(path)
        layout.append((path, offset, int(np.prod(shape[1:])) * dtype.itemsize))
    stop = time.time() + seconds
    counts = [0] * threads

    def worker(i: int) -> None:
        rng = np.random.default_rng(seed * 1000 + i)
        fds = [os.open(path, os.O_RDONLY) for path, _, _ in layout]
        try:
            while time.time() < stop:
                row = int(rng.integers(num_rows))
                for fd, (_, offset, row_bytes) in zip(fds, layout):
                    os.pread(fd, row_bytes, offset + row * row_bytes)
                counts[i] += 1
        finally:
            for fd in fds:
                os.close(fd)

    started = time.time()
    pool = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    elapsed = time.time() - started
    sample_bytes = sum(row_bytes for _, _, row_bytes in layout)
    samples = sum(counts)
    return {
        "test": "random_samples",
        "threads": threads,
        "samples_per_s": samples / elapsed,
        "GB_per_s": samples * sample_bytes / elapsed / 1e9,
        "sample_bytes": sample_bytes,
        "seconds": elapsed,
    }


def sequential(path: str, total_bytes: int, threads: int) -> dict:
    """GB/s reading the first total_bytes of a file in 64 MB blocks."""
    block = 64 << 20
    offset, _, _ = _npy_data_offset(path)
    fd = os.open(path, os.O_RDONLY)

    def read(i: int) -> int:
        return len(os.pread(fd, block, offset + i * block))

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
        got = sum(pool.map(read, range(total_bytes // block)))
    elapsed = time.time() - started
    os.close(fd)
    return {
        "test": "sequential",
        "threads": threads,
        "GB_per_s": got / elapsed / 1e9,
        "bytes": got,
        "seconds": elapsed,
    }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--compact", required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--sequential-gb", type=float, default=20)
    args = parser.parse_args()
    meta = read_meta(args.compact)
    paths = [
        os.path.join(args.compact, modality_fname(m["name"]))
        for m in meta["modalities"]
    ]
    for i, threads in enumerate(args.threads):
        evict(paths)
        result = random_rows(paths, meta["num_rows"], threads, args.seconds, seed=i)
        print(json.dumps(result), flush=True)
    largest = max(paths, key=os.path.getsize)
    for threads in (8, 32):
        evict([largest])
        result = sequential(largest, int(args.sequential_gb * 1e9), threads)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
