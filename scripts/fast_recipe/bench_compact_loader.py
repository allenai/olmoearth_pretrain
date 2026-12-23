"""Data loader throughput: compact crop set vs H5 read_crop_only. No model.

Builds the v1.3 recipe's dataset and data loader (scripts/official/v1_3/base.py: shape
sampler, token budget, masking in the collator) with the crops restricted to
``--tile-size`` px, then takes batches as fast as the workers produce them. After a
warm-up it reports samples/s and the CPU time used by the loader process and its
workers. Appends one JSON line per run to ``--out``.

    python scripts/fast_recipe/bench_compact_loader.py --reader compact \
        --compact /weka/.../fr_c32 --workers 22 --out results.jsonl
    python scripts/fast_recipe/bench_compact_loader.py --reader h5 --workers 22 \
        --out results.jsonl

``--evict`` drops the compact set's files from the page cache first (posix_fadvise),
so reads come from Weka, not RAM. ``--prewarm`` with ``--compact-num-samples`` reads
that prefix of the set into the page cache first (the set held in RAM).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import socket
import time
from pathlib import Path

import psutil

RECIPE = Path(__file__).resolve().parents[1] / "official" / "v1_3" / "base.py"
H5_DIR = (
    "/weka/dfive-default/helios/dataset/osm_sampling_h5_20261219/"
    "h5py_data_w_missing_timesteps_zstd_3_128_x_4/"
    "cdl_gse_landsat_openstreetmap_raster_sentinel1_sentinel2_l2a_srtm_worldcereal_"
    "worldcover_worldpop_wri_canopy_height_map/1139100"
)


def build_configs(overrides: list[str]):  # noqa: ANN201
    """The v1.3 recipe's dataset and data loader configs, with overrides."""
    from olmoearth_pretrain.internal.experiment import SubCmd, build_config

    spec = importlib.util.spec_from_file_location("v1_3_base", RECIPE)
    assert spec is not None and spec.loader is not None
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    common = base.build_common_components(
        str(RECIPE), SubCmd.dry_run, "bench_compact_loader", "local", overrides
    )
    config = build_config(
        common,
        base.build_model_config,
        base.build_dataset_config,
        base.build_dataloader_config,
        base.build_trainer_config,
        base.build_train_module_config,
        overrides,
    )
    return config.dataset, config.data_loader


def evict(directory: str) -> None:
    """Drop every file of a directory tree from the page cache."""
    for root, _, files in os.walk(directory):
        for name in files:
            fd = os.open(os.path.join(root, name), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def prewarm(directory: str, num_rows: int) -> float:
    """Read the first num_rows rows of every array into the page cache; seconds."""
    from olmoearth_pretrain.data.compact_dataset import (
        _npy_data_offset,
        modality_fname,
        read_meta,
    )

    block = 64 << 20
    jobs = []
    for modality in read_meta(directory)["modalities"]:
        path = os.path.join(directory, modality_fname(modality["name"]))
        offset, _, _ = _npy_data_offset(path)
        end = offset + num_rows * modality["bytes_per_row"]
        jobs += [
            (path, start, min(block, end - start)) for start in range(0, end, block)
        ]

    def read(job: tuple[str, int, int]) -> None:
        path, start, length = job
        fd = os.open(path, os.O_RDONLY)
        try:
            os.pread(fd, length, start)
        finally:
            os.close(fd)

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        list(pool.map(read, jobs))
    return time.time() - started


def cpu_seconds(proc: psutil.Process) -> float:
    """User + system CPU seconds of a process and its live children."""
    total = 0.0
    for p in [proc, *proc.children(recursive=True)]:
        try:
            t = p.cpu_times()
            total += t.user + t.system
        except psutil.NoSuchProcess:
            pass
    return total


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", choices=["compact", "h5"], required=True)
    parser.add_argument("--compact", default=None)
    parser.add_argument("--compact-num-samples", type=int, default=None)
    parser.add_argument("--read-threads", type=int, default=0)
    parser.add_argument("--h5-dir", default=H5_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--warmup-s", type=float, default=20)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--evict", action="store_true")
    parser.add_argument(
        "--prewarm",
        action="store_true",
        help="read the --compact-num-samples prefix into the page cache first",
    )
    parser.add_argument("--work-dir", required=True, help="for global index files")
    parser.add_argument("--out", required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    overrides = [
        f"--data_loader.tile_size={args.tile_size}",
        f"--data_loader.num_workers={args.workers}",
        f"--data_loader.global_batch_size={args.batch}",
        f"--data_loader.work_dir={args.work_dir}",
    ]
    if args.reader == "compact":
        overrides.append(f"--dataset.compact_crop_dir={args.compact}")
        if args.read_threads:
            overrides.append(f"--dataset.compact_read_threads={args.read_threads}")
        if args.compact_num_samples is not None:
            overrides.append(
                f"--dataset.compact_num_samples={args.compact_num_samples}"
            )
        if args.evict:
            evict(args.compact)
        if args.prewarm:
            assert args.compact_num_samples is not None, "--prewarm needs a prefix"
            prewarm_s = prewarm(args.compact, args.compact_num_samples)
            print(f"prewarmed {args.compact_num_samples} rows in {prewarm_s:.0f} s")
    else:
        overrides += [
            "--dataset.read_crop_only=true",
            f"--dataset.h5py_dir={args.h5_dir}",
        ]
    dataset_config, loader_config = build_configs(overrides)
    dataset = dataset_config.build()
    loader = loader_config.build(dataset)
    epoch = 1
    loader.reshuffle(epoch=epoch)

    def epochs():  # noqa: ANN202
        """Batches across epochs, moving the loader on as the trainer does."""
        nonlocal epoch
        while True:
            yield from loader._iter_batches()
            epoch += 1
            loader.reshuffle(epoch=epoch)

    proc = psutil.Process()
    started = time.time()
    batches = epochs()
    next(batches)
    first_batch_s = time.time() - started
    warm_end = time.time() + args.warmup_s
    while time.time() < warm_end:
        next(batches)
    cpu0, t0, load0 = cpu_seconds(proc), time.time(), os.getloadavg()[0]
    main0 = sum(proc.cpu_times()[:2])
    host_cpu0 = psutil.cpu_times()
    num_batches = 0
    while time.time() - t0 < args.seconds:
        next(batches)
        num_batches += 1
    elapsed = time.time() - t0
    cpu = cpu_seconds(proc) - cpu0
    main_cpu = sum(proc.cpu_times()[:2]) - main0
    host_cpu1 = psutil.cpu_times()
    host_busy = 1 - (host_cpu1.idle - host_cpu0.idle) / max(
        sum(host_cpu1) - sum(host_cpu0), 1e-9
    )
    samples = num_batches * args.batch
    result = {
        "reader": args.reader,
        "workers": args.workers,
        "batch": args.batch,
        "tile_size": args.tile_size,
        "evict": args.evict,
        "prewarm": args.prewarm,
        "compact_num_samples": args.compact_num_samples,
        "read_threads": args.read_threads,
        "epochs": epoch,
        "samples_per_s": samples / elapsed,
        "batches": num_batches,
        "seconds": elapsed,
        "first_batch_s": first_batch_s,
        "loader_cpu_cores": cpu / elapsed,
        "main_process_cpu_cores": main_cpu / elapsed,
        "cpu_ms_per_sample": 1000 * cpu / max(samples, 1),
        "host_cpu_busy": host_busy,
        "host_cpus": psutil.cpu_count(),
        "loadavg_start": load0,
        "loadavg_end": os.getloadavg()[0],
        "host": socket.gethostname(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": args.note,
    }
    print(json.dumps(result), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(result) + "\n")
    # Workers are daemonic; exit without waiting on the iterator.
    os._exit(0)


if __name__ == "__main__":
    main()
