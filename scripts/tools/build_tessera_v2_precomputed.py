r"""Build the ``tessera_v2`` precomputed store for a pretraining H5 dataset.

Reads per-sample TESSERA v2 embeddings (``<cache_dir>/<sid // 1000:03d>/<sid>_e128.npy``,
``[H, W, 128]`` float16, NaN = no observation) and writes the layout
:class:`olmoearth_pretrain.data.precomputed.PrecomputedModalityConfig` reads:

* ``idx.npy``: sorted H5 sample indices that have an embedding, ``[M]`` int64;
* ``values.npy``: their embeddings stacked, ``[M, H, W, 128]`` float16, NaN kept (read it
  with ``nodata=float("nan")``);
* ``manifest.json``: inputs and counts.

``sid_map`` maps each H5 sample index to its cache id (-1 = none). The pixel grids must
already match: the cache was computed on the same tiles, quadrants and time windows as
the H5 samples, so no resampling happens here.

The copy runs in chunks that are recorded under ``<out_dir>/.progress`` so an interrupted
run resumes where it stopped::

    python scripts/tools/build_tessera_v2_precomputed.py \
        --cache_dir /weka/dfive-default/favyen/strata/teacher_cache/tessera_v2_large \
        --sid_map .../sid_by_h5_index.npy \
        --out_dir /weka/dfive-default/helios/dataset/osm_sampling/precomputed/tessera_v2_large/1138828
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger("build_tessera_v2_precomputed")

INDEX_FILE = "idx.npy"
VALUES_FILE = "values.npy"
CHUNK = 1000


def cache_path(cache_dir: str, sid: int) -> str:
    """Path of one cached embedding."""
    return f"{cache_dir}/{sid // 1000:03d}/{sid}_e128.npy"


def copy_chunk(args: tuple[str, str, np.ndarray, int]) -> int:
    """Copy one chunk of cache files into rows ``[start, start + len(sids))``."""
    cache_dir, values_path, sids, start = args
    values = np.load(values_path, mmap_mode="r+")
    for k, sid in enumerate(sids):
        values[start + k] = np.load(cache_path(cache_dir, int(sid)))
    values.flush()
    return len(sids)


def main() -> None:
    """Build the store."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--sid_map", required=True, help="[num_samples] int, -1 = none")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="first N samples only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    out = Path(args.out_dir)
    progress = out / ".progress"
    progress.mkdir(parents=True, exist_ok=True)
    values_path = str(out / VALUES_FILE)

    sid_map = np.load(args.sid_map)
    idx = np.flatnonzero(sid_map >= 0)
    exists = np.array(
        [os.path.exists(cache_path(args.cache_dir, int(s))) for s in sid_map[idx]]
    )
    logger.info(f"{len(idx)} mapped samples, {int((~exists).sum())} without a file")
    idx = idx[exists]
    if args.limit is not None:
        idx = idx[: args.limit]
    sids = sid_map[idx]
    shape = np.load(cache_path(args.cache_dir, int(sids[0])), mmap_mode="r").shape

    if (out / INDEX_FILE).exists():
        if not np.array_equal(np.load(out / INDEX_FILE), idx):
            raise ValueError(f"{out / INDEX_FILE} differs from this run's index")
    else:
        np.lib.format.open_memmap(
            values_path, mode="w+", dtype=np.float16, shape=(len(idx), *shape)
        ).flush()
        np.save(out / INDEX_FILE, idx)

    todo = [
        (args.cache_dir, values_path, sids[s : s + CHUNK], s)
        for s in range(0, len(idx), CHUNK)
        if not (progress / f"{s}.done").exists()
    ]
    logger.info(f"{len(idx)} samples of shape {shape}; {len(todo)} chunks to copy")
    t0, n = time.time(), 0
    with mp.Pool(args.workers) as pool:
        for (_, _, _, start), copied in zip(todo, pool.imap(copy_chunk, todo)):
            (progress / f"{start}.done").touch()
            n += copied
            if n % (20 * CHUNK) < CHUNK:
                rate = n / (time.time() - t0)
                logger.info(f"{n} copied, {rate:.0f}/s")

    manifest = {
        "cache_dir": args.cache_dir,
        "sid_map": args.sid_map,
        "num_h5_samples": len(sid_map),
        "num_samples": len(idx),
        "shape": [len(idx), *shape],
        "dtype": "float16",
        "nodata": "nan",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    logger.info(f"done: {manifest}")


if __name__ == "__main__":
    main()
