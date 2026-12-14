r"""Build the ``tessera_v2`` precomputed store for pretraining from the all-captures dataset.

Runs the TESSERA v2 Large pixel student (``evals/models/tessera``) on every sample of the
all-captures S2 + S1 dataset
(``/weka/dfive-default/helios/dataset/osm_allcaptures_full/h5py_data_w_missing_timesteps_zstd_3_128_x_4_tchunk``)
and writes the layout
:class:`olmoearth_pretrain.data.precomputed.PrecomputedModalityConfig` reads, keyed by
the pretraining H5's sample index:

* ``idx.npy``: sorted H5 sample indices, ``[M]`` int64 (every one with an all-captures
  sample);
* ``values.npy``: ``[M, 128, 128, 128]``. int8 (default): ``round(32 * x)`` clipped to
  +-127, -128 = no observation, read with ``scale=1/32, nodata=-128``. float16: NaN = no
  observation, read with ``nodata=float("nan")``.

Inputs, all indexed by the all-captures sample id ``s``:

* ``<s2_dir>/sample_<s>.h5``: ``sentinel2_l2a`` ``[H, W, T, 12]`` and ``sentinel2_scl``,
  every capture in the sample's ~1-year window;
* ``<s1_dir>/sample_<s>.h5``: ``sentinel1`` ``[H, W, T, 2]`` (VV, VH dB; Planetary
  Computer sentinel-1-rtc) and ``timestamps_sentinel1``, every capture;
* ``--s1_captures`` (npz): per window of 4 samples (``first_id``, ``offsets``), the orbit
  of each S1 capture in H5 time order (``orbit``: 0 ascending, 1 descending), and
  ``fetch_failed_first_id``: windows whose S1 fetch failed;
* ``--id_map``: all-captures sample id -> pretraining H5 index (-1 = none).

Preprocessing follows TESSERA's own pipeline (and ``evals/datasets/tessera_v2_export.py``):
S2 in TESSERA band order with the SCL cloud mask, S1 in their int16 dB units, ascending
and descending as separate inputs, day of year per capture. A sample whose S1 fetch
failed is written as no observation rather than embedded from S2 alone.

``init`` starts a new store: it writes ``idx.npy``, an empty ``values.npy`` and
``build.json`` (the inputs), and refuses a directory that already holds a store. ``run``
takes its inputs from ``build.json`` and processes chunks of 1000 sample ids, writing each
row in place and recording them under ``<out_dir>/.progress``, so it resumes after
interruption and several jobs (one GPU each) can fill one store::

    ALLCAP=/weka/dfive-default/helios/dataset/osm_allcaptures_full/h5py_data_w_missing_timesteps_zstd_3_128_x_4_tchunk
    STORE=/weka/dfive-default/helios/dataset/osm_sampling/precomputed/tessera_v2_large_int8/1138828
    ID_MAP=/weka/dfive-default/favyen/olmoearth_compress/s2full_ids/s2full_to_osm_sampling.npy
    python scripts/tools/build_tessera_v2_precomputed.py init --out_dir $STORE \
        --s2_dir $ALLCAP/sentinel2_l2a_sentinel2_scl/1136812 \
        --s1_dir $ALLCAP/sentinel1/1136812 \
        --s1_captures $ALLCAP/sentinel1/1136812/sentinel1_captures.npz \
        --id_map $ID_MAP \
        --ckpt /weka/dfive-default/helios/models/tessera_v2/ckpt/student_large.pt
    python scripts/tools/build_tessera_v2_precomputed.py run --out_dir $STORE
"""

import argparse
import datetime as dt
import json
import logging
import os
import random
import socket
import time
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  (registers the zstd filter)
import numpy as np
import torch
from torch.utils.data import DataLoader

from olmoearth_pretrain.evals.datasets.tessera_v2_export import (
    s1_db_to_tessera_units,
    scl_to_valid_mask,
    unobserved_pixels,
)
from olmoearth_pretrain.evals.models.tessera.tessera_v2_infer import encode_tile
from olmoearth_pretrain.evals.models.tessera.tessera_v2_model import load_model

logger = logging.getLogger("build_tessera_v2_precomputed")

INDEX_FILE = "idx.npy"
VALUES_FILE = "values.npy"
BUILD_FILE = "build.json"
PROGRESS_DIR = ".progress"
# Arguments of init that run reads back from build.json.
INPUT_ARGS = ("id_map", "s2_dir", "s1_dir", "s1_captures", "ckpt", "dtype")
CHUNK = 1000
SHAPE = (128, 128, 128)
INT8_SCALE = 32.0
INT8_NODATA = -128
# OlmoEarth sentinel2_l2a band order -> TESSERA's [B04 B02 B03 B08 B8A B05 B06 B07 B11 B12].
S2_TO_TESSERA = [2, 0, 1, 3, 7, 4, 5, 6, 8, 9]


def day_of_year(timestamps: np.ndarray) -> np.ndarray:
    """``[T, 3]`` (day, month - 1, year) H5 timestamps -> day of year (1..366)."""
    return np.array(
        [
            dt.date(int(y), int(m) + 1, int(d)).timetuple().tm_yday
            for d, m, y in timestamps
        ],
        np.float32,
    )


class S1Captures:
    """Per-capture S1 orbit directions from the all-captures ``sentinel1_captures.npz``."""

    def __init__(self, path: str) -> None:
        """Load the npz."""
        z = np.load(path)
        self.first_id = z["first_id"]
        self.offsets = z["offsets"]
        self.orbit = z["orbit"]
        self.failed = {int(i) for i in z["fetch_failed_first_id"]}

    def _window(self, sample_id: int) -> int | None:
        w = int(np.searchsorted(self.first_id, sample_id, side="right")) - 1
        if w < 0 or sample_id >= self.first_id[w] + 4:
            return None
        return w

    def fetch_failed(self, sample_id: int) -> bool:
        """Whether the S1 fetch failed for this sample's window."""
        return sample_id - sample_id % 4 in self.failed

    def orbits(self, sample_id: int) -> np.ndarray:
        """Orbit (0 ascending, 1 descending) of each capture in the sample's S1 axis."""
        w = self._window(sample_id)
        if w is None:
            return np.zeros((0,), np.int8)
        return self.orbit[self.offsets[w] : self.offsets[w + 1]]


def split_by_orbit(
    s1_units: np.ndarray, doys: np.ndarray, orbits: np.ndarray
) -> dict[str, np.ndarray]:
    """``[T, H, W, 2]`` S1 + per-capture orbits -> TESSERA's ascending/descending inputs."""
    if len(orbits) != len(doys):
        raise ValueError(f"{len(doys)} S1 captures but {len(orbits)} orbit entries")
    out = {}
    for code, name in ((0, "asc"), (1, "desc")):
        keep = orbits == code
        if keep.any():
            out[f"s1_{name}_bands"] = s1_units[keep]
            out[f"s1_{name}_doys"] = doys[keep]
    return out


def read_inputs(
    sample_id: int, s2_dir: str, s1_dir: str, captures: S1Captures
) -> dict[str, np.ndarray] | None:
    """TESSERA inputs for one sample; None if it has no S2 or its S1 fetch failed."""
    s2_path = os.path.join(s2_dir, f"sample_{sample_id}.h5")
    if not os.path.exists(s2_path) or captures.fetch_failed(sample_id):
        return None
    with h5py.File(s2_path, "r") as f:
        if "sentinel2_l2a" not in f:
            return None
        ts2, tscl = f["timestamps_sentinel2_l2a"][:], f["timestamps_sentinel2_scl"][:]
        s2 = f["sentinel2_l2a"][:]
        scl = f["sentinel2_scl"][..., 0]
    if len(ts2) != len(tscl) or not np.array_equal(ts2, tscl):
        # Keep only S2 captures that have an SCL capture on the same date.
        keep = [i for i, t in enumerate(ts2) if any((t == u).all() for u in tscl)]
        scl_idx = [
            next(j for j, u in enumerate(tscl) if (ts2[i] == u).all()) for i in keep
        ]
        s2, ts2, scl = s2[:, :, keep], ts2[keep], scl[:, :, scl_idx]
    valid = scl_to_valid_mask(scl).astype(bool) & (s2[..., :10] > 0).any(-1)
    inputs = {
        "s2_bands": np.ascontiguousarray(
            s2[..., S2_TO_TESSERA].transpose(2, 0, 1, 3)
        ).astype(np.float32),
        "s2_doys": day_of_year(ts2),
        "s2_masks": valid.transpose(2, 0, 1).astype(np.uint8),
    }
    s1_path = os.path.join(s1_dir, f"sample_{sample_id}.h5")
    if os.path.exists(s1_path):
        with h5py.File(s1_path, "r") as f:
            if "sentinel1" in f and len(f["timestamps_sentinel1"]):
                s1 = s1_db_to_tessera_units(f["sentinel1"][:].transpose(2, 0, 1, 3))
                doys = day_of_year(f["timestamps_sentinel1"][:])
                inputs.update(split_by_orbit(s1, doys, captures.orbits(sample_id)))
    return inputs


def encode_row(embedding: np.ndarray, unobserved: np.ndarray, dtype: str) -> bytes:
    """``[H, W, 128]`` float embedding -> one stored row."""
    if dtype == "float16":
        row = embedding.astype(np.float16)
        row[unobserved] = np.nan
    else:
        row = np.clip(np.rint(embedding * INT8_SCALE), -127, 127).astype(np.int8)
        row[unobserved] = INT8_NODATA
    return np.ascontiguousarray(row).tobytes()


def empty_row(dtype: str) -> bytes:
    """A row with no observation."""
    if dtype == "float16":
        return np.full(SHAPE, np.nan, np.float16).tobytes()
    return np.full(SHAPE, INT8_NODATA, np.int8).tobytes()


def cmd_init(args: argparse.Namespace) -> None:
    """Start a new store: idx.npy, an empty values.npy and build.json."""
    out = Path(args.out_dir)
    existing = [
        n
        for n in (INDEX_FILE, VALUES_FILE, BUILD_FILE, PROGRESS_DIR)
        if (out / n).exists()
    ]
    if existing:
        raise FileExistsError(
            f"{out} already holds a store ({', '.join(existing)}); init only starts "
            "a new one"
        )
    inputs = {k: getattr(args, k) for k in INPUT_ARGS}
    missing = [k for k, v in inputs.items() if v is None]
    if missing:
        raise ValueError(f"init needs --{', --'.join(missing)}")
    id_map = np.load(args.id_map)
    h5_indices = id_map[id_map >= 0]
    if len(np.unique(h5_indices)) != len(h5_indices):
        raise ValueError("id map is not one-to-one")
    out.mkdir(parents=True, exist_ok=True)
    idx = np.sort(h5_indices).astype(np.int64)
    np.save(out / INDEX_FILE, idx)
    values = np.lib.format.open_memmap(
        out / VALUES_FILE, mode="w+", dtype=args.dtype, shape=(len(idx), *SHAPE)
    )
    del values
    (out / BUILD_FILE).write_text(json.dumps(inputs, indent=2) + "\n")
    logger.info("%s: %d rows of %s %s", out, len(idx), SHAPE, args.dtype)


def _claim(path: Path, stale_seconds: float) -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            if time.time() - path.stat().st_mtime > stale_seconds:
                os.utime(path)
                return True
        except OSError:
            pass
        return False


class _Samples:
    """Map-style dataset of one chunk's inputs (read in DataLoader workers)."""

    def __init__(self, ids: list[int], inputs: dict[str, str]) -> None:
        self.ids, self.inputs = ids, inputs
        self.captures = S1Captures(inputs["s1_captures"])

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[int, Any]:
        sid = self.ids[i]
        try:
            return sid, read_inputs(
                sid, self.inputs["s2_dir"], self.inputs["s1_dir"], self.captures
            )
        except Exception as e:  # noqa: BLE001  (recorded per chunk; row left empty)
            return sid, repr(e)[:300]


def _first(batch: list[Any]) -> Any:
    """Collate a batch of one sample (a function, so spawned workers can pickle it)."""
    return batch[0]


def cmd_run(args: argparse.Namespace) -> None:
    """Embed chunks of samples until every chunk is done."""
    out = Path(args.out_dir)
    inputs = json.loads((out / BUILD_FILE).read_text())
    claims, done = out / PROGRESS_DIR / "claims", out / PROGRESS_DIR / "done"
    claims.mkdir(parents=True, exist_ok=True)
    done.mkdir(parents=True, exist_ok=True)
    id_map = np.load(inputs["id_map"])
    idx = np.load(out / INDEX_FILE)
    values = np.load(out / VALUES_FILE, mmap_mode="r")
    offset, dtype = values.offset, values.dtype.name
    row_bytes = int(np.prod(SHAPE)) * values.dtype.itemsize
    del values
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(inputs["ckpt"], device)
    fd = os.open(out / VALUES_FILE, os.O_WRONLY)
    chunks = list(range((len(id_map) + CHUNK - 1) // CHUNK))
    random.Random(f"{socket.gethostname()} {os.getpid()} {time.time()}").shuffle(chunks)
    n_done = 0
    for c in chunks:
        if args.limit_chunks and n_done >= args.limit_chunks:
            break
        if (done / f"{c}.json").exists() or not _claim(
            claims / str(c), args.stale_hours * 3600
        ):
            continue
        if (done / f"{c}.json").exists():
            continue
        t0 = time.time()
        ids = [
            s
            for s in range(c * CHUNK, min((c + 1) * CHUNK, len(id_map)))
            if id_map[s] >= 0
        ]
        loader = DataLoader(
            _Samples(ids, inputs),
            batch_size=1,
            num_workers=args.num_workers,
            collate_fn=_first,
            prefetch_factor=4 if args.num_workers else None,
        )
        stats: dict[str, Any] = {"written": 0, "no_input": 0, "errors": []}
        for sid, inputs in loader:
            row = int(np.searchsorted(idx, id_map[sid]))
            if not isinstance(inputs, dict):
                if inputs is None:
                    stats["no_input"] += 1
                else:
                    stats["errors"].append([sid, inputs])
                os.pwrite(fd, empty_row(dtype), offset + row * row_bytes)
                continue
            with torch.no_grad():
                embedding = encode_tile(
                    model, batch_pixels=args.batch_pixels, device=device, **inputs
                )
            unobserved = unobserved_pixels(inputs)
            os.pwrite(
                fd, encode_row(embedding, unobserved, dtype), offset + row * row_bytes
            )
            stats["written"] += 1
        os.fsync(fd)
        stats.update(chunk=c, n=len(ids), seconds=round(time.time() - t0, 1))
        tmp = done / f"{c}.json.tmp"
        tmp.write_text(json.dumps(stats))
        os.replace(tmp, done / f"{c}.json")
        logger.info(
            "chunk %d: %d written, %d no input, %d errors, %.0fs",
            c,
            stats["written"],
            stats["no_input"],
            len(stats["errors"]),
            stats["seconds"],
        )
        n_done += 1
    os.close(fd)


def main() -> None:
    """Parse arguments and run a subcommand."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("cmd", choices=["init", "run"])
    parser.add_argument("--out_dir", required=True)
    # init only; run reads these from build.json.
    parser.add_argument("--id_map")
    parser.add_argument("--s2_dir")
    parser.add_argument("--s1_dir")
    parser.add_argument("--s1_captures")
    parser.add_argument("--ckpt")
    parser.add_argument("--dtype", default="int8", choices=["int8", "float16"])
    parser.add_argument("--batch_pixels", type=int, default=4096)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--limit_chunks", type=int, default=0)
    parser.add_argument("--stale_hours", type=float, default=2.0)
    args = parser.parse_args()
    if args.cmd == "init":
        cmd_init(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
