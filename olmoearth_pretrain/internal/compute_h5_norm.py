"""Compute the normalization stats for a given dataset.

Reads the modality arrays straight from the h5 files, which store only the timesteps
that are present, so samples with missing timesteps still count. Values that are not
data (MISSING_VALUE, non-finite values, and Sentinel-1 values below
SENTINEL1_MIN_VALID_DB) are left out per value rather than per sample. Besides mean and
std, each band gets p1 and p99, read from a histogram whose range is set by a pilot pass
over the first files of the sample.

Example usage:
    python3 olmoearth_pretrain/internal/compute_h5_norm.py --h5py_dir /path/to/h5pydir  --supported_modalities "era5_10,landsat,naip_10,sentinel1,sentinel2_l2a,srtm,worldcover" --estimate_from 100000 --workers 16 --output_path /weka/dfive-default/yawenz/helios/helios/data/norm_configs/computed_20250722.json
"""

import argparse
import datetime
import json
import logging
import random
import subprocess  # nosec B404
from multiprocessing import Pool
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from olmo_core.utils import prepare_cli_environment
from tqdm import tqdm
from upath import UPath

from olmoearth_pretrain.data.constants import (
    MISSING_VALUE,
    SENTINEL1_MIN_VALID_DB,
    Modality,
)

logger = logging.getLogger(__name__)

NUM_HISTOGRAM_BINS = 2000
NUM_PILOT_FILES = 200
PERCENTILES = (1, 99)

# Per-band stats: count, mean, m2 (sum of squared deviations), min, max, and hist, the
# histogram over the pilot range with an underflow bin first and an overflow bin last.
BandStats = dict[str, Any]


def _valid_values(modality: str, values: np.ndarray) -> np.ndarray:
    """Return the values of one band that are data, as float64."""
    values = values.astype(np.float64)
    valid = np.isfinite(values) & (values != MISSING_VALUE)
    if modality == Modality.SENTINEL1.name:
        valid &= values >= SENTINEL1_MIN_VALID_DB
    return values[valid]


def _empty_band_stats(edges: np.ndarray | None) -> BandStats:
    """Return stats for a band that has seen no values."""
    hist = None if edges is None else np.zeros(len(edges) + 1, dtype=np.int64)
    return {
        "count": 0,
        "mean": 0.0,
        "m2": 0.0,
        "min": np.inf,
        "max": -np.inf,
        "hist": hist,
    }


def _merge_band_stats(a: BandStats, b: BandStats) -> BandStats:
    """Merge two band stats (Chan et al. parallel variance)."""
    n = a["count"] + b["count"]
    if n == 0:
        return a
    delta = b["mean"] - a["mean"]
    a["m2"] = a["m2"] + b["m2"] + delta**2 * a["count"] * b["count"] / n
    a["mean"] = a["mean"] + delta * b["count"] / n
    a["count"] = n
    a["min"] = min(a["min"], b["min"])
    a["max"] = max(a["max"], b["max"])
    if a["hist"] is not None and b["hist"] is not None:
        a["hist"] = a["hist"] + b["hist"]
    return a


def _file_stats(
    path: UPath,
    modalities: list[str],
    edges: dict[str, dict[str, np.ndarray]] | None,
) -> dict[str, dict[str, BandStats]]:
    """Compute per-band stats for one h5 file."""
    stats: dict[str, dict[str, BandStats]] = {}
    with path.open("rb") as f, h5py.File(f, "r") as h5file:
        for modality in modalities:
            if modality not in h5file:
                continue
            bands = Modality.get(modality).band_order
            data = h5file[modality][()].reshape(-1, len(bands))
            stats[modality] = {}
            for idx, band in enumerate(bands):
                values = _valid_values(modality, data[:, idx])
                band_edges = None if edges is None else edges[modality][band]
                s = _empty_band_stats(band_edges)
                if values.size > 0:
                    s["count"] = values.size
                    s["mean"] = float(values.mean())
                    s["m2"] = float(((values - s["mean"]) ** 2).sum())
                    s["min"] = float(values.min())
                    s["max"] = float(values.max())
                    if band_edges is not None:
                        bins = np.searchsorted(band_edges, values, side="right")
                        s["hist"] = np.bincount(bins, minlength=len(band_edges) + 1)
                stats[modality][band] = s
    return stats


def _chunk_stats(
    args: tuple[list[UPath], list[str], dict[str, dict[str, np.ndarray]] | None],
) -> dict[str, dict[str, BandStats]]:
    """Compute and merge per-band stats for a chunk of h5 files."""
    paths, modalities, edges = args
    total: dict[str, dict[str, BandStats]] = {}
    for path in paths:
        for modality, bands in _file_stats(path, modalities, edges).items():
            for band, s in bands.items():
                if band in total.setdefault(modality, {}):
                    _merge_band_stats(total[modality][band], s)
                else:
                    total[modality][band] = s
    return total


def _run(
    paths: list[UPath],
    modalities: list[str],
    edges: dict[str, dict[str, np.ndarray]] | None,
    workers: int,
    desc: str,
) -> dict[str, dict[str, BandStats]]:
    """Compute merged per-band stats over the given h5 files."""
    chunk_size = 100
    jobs = [
        (paths[i : i + chunk_size], modalities, edges)
        for i in range(0, len(paths), chunk_size)
    ]
    total: dict[str, dict[str, BandStats]] = {}
    with Pool(workers) as pool:
        for chunk in tqdm(
            pool.imap_unordered(_chunk_stats, jobs), total=len(jobs), desc=desc
        ):
            for modality, bands in chunk.items():
                for band, s in bands.items():
                    if band in total.setdefault(modality, {}):
                        _merge_band_stats(total[modality][band], s)
                    else:
                        total[modality][band] = s
    return total


def _percentile(hist: np.ndarray, edges: np.ndarray, q: float) -> float:
    """Read a percentile from a histogram with underflow and overflow bins."""
    cdf = np.cumsum(hist)
    i = int(np.searchsorted(cdf, q / 100 * cdf[-1]))
    if i == 0:
        return float(edges[0])
    if i >= len(edges):
        return float(edges[-1])
    return float((edges[i - 1] + edges[i]) / 2)


def _git_commit() -> str | None:
    """Return the current git commit, if this runs from a git checkout."""
    try:
        return subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def compute_normalization_values(
    h5py_dir: str,
    modalities: list[str],
    estimate_from: int | None = None,
    workers: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute the normalization values for the h5 files in a directory.

    Args:
        h5py_dir: The directory holding the h5 files.
        modalities: The modalities to compute the normalization values for.
        estimate_from: The number of files to estimate the normalization values from.
        workers: The number of worker processes.
        seed: The seed for sampling files.

    Returns:
        dict: A dictionary containing the normalization values for the dataset.
    """
    paths = sorted(p for p in UPath(h5py_dir).iterdir() if p.name.endswith(".h5"))
    total_n = len(paths)
    if estimate_from is not None and estimate_from < total_n:
        paths = random.Random(seed).sample(paths, k=estimate_from)
    else:
        random.Random(seed).shuffle(paths)

    # Pilot pass: the value range of each band sets its histogram bins.
    pilot = _run(paths[:NUM_PILOT_FILES], modalities, None, workers, "pilot")
    edges: dict[str, dict[str, np.ndarray]] = {}
    for modality, bands in pilot.items():
        edges[modality] = {}
        for band, s in bands.items():
            lo, hi = (s["min"], s["max"]) if s["count"] > 0 else (0.0, 1.0)
            pad = max((hi - lo) * 0.05, 1e-6)
            edges[modality][band] = np.linspace(
                lo - pad, hi + pad, NUM_HISTOGRAM_BINS + 1
            )
    for modality in sorted(set(modalities) - set(edges)):
        logger.warning(f"No data found for {modality} in the pilot files")
    modalities = [m for m in modalities if m in edges]

    total = _run(paths, modalities, edges, workers, "stats")

    norm_dict: dict[str, Any] = {}
    for modality, bands in total.items():
        norm_dict[modality] = {}
        for band, s in bands.items():
            band_dict: dict[str, Any] = {
                "mean": s["mean"],
                "var": s["m2"],
                "std": (s["m2"] / s["count"]) ** 0.5 if s["count"] > 0 else 0.0,
                "count": int(s["count"]),
            }
            for q in PERCENTILES:
                band_dict[f"p{q}"] = _percentile(s["hist"], edges[modality][band], q)
            norm_dict[modality][band] = band_dict

    norm_dict["total_n"] = total_n
    norm_dict["sampled_n"] = len(paths)
    norm_dict["tile_path"] = str(h5py_dir)
    norm_dict["seed"] = seed
    norm_dict["git_commit"] = _git_commit()
    norm_dict["created"] = datetime.date.today().isoformat()
    norm_dict["value_filters"] = {
        Modality.SENTINEL1.name: f">= {SENTINEL1_MIN_VALID_DB} dB",
    }
    return norm_dict


if __name__ == "__main__":
    prepare_cli_environment()
    args = argparse.ArgumentParser()
    args.add_argument("--h5py_dir", type=str, required=True)
    args.add_argument("--supported_modalities", type=str, required=True)
    args.add_argument("--estimate_from", type=int, required=False, default=None)
    args.add_argument("--output_path", type=str, required=True)
    args.add_argument("--workers", type=int, required=False, default=1)
    args.add_argument("--seed", type=int, required=False, default=0)
    args_dict = args.parse_args().__dict__  # type: ignore

    supported_modalities = args_dict["supported_modalities"].split(",")
    logger.info(f"Supported modalities: {supported_modalities}")

    norm_dict = compute_normalization_values(
        h5py_dir=args_dict["h5py_dir"],
        modalities=supported_modalities,
        estimate_from=args_dict["estimate_from"],
        workers=args_dict["workers"],
        seed=args_dict["seed"],
    )
    logger.info(f"Normalization stats: {norm_dict}")

    with open(args_dict["output_path"], "w") as f:
        json.dump(norm_dict, f)
