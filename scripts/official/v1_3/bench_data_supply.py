"""How fast can one node's data loaders supply v1.3 batches? No model, just the loader.

Full v1.3 runs are limited by data supply: after each checkpoint save refills the
prefetch queue, the queue drains and steps slow from ~0.16 to ~0.24 s. This script
measures the supply rate directly, for the H5 files as they are and for copies chunked
in space and read with ``read_crop_only``. Run from the repository root:

``prepare``
    Copy a random subset of the training samples from Weka to ``ROOT/orig`` (local
    disk) and write rechunked copies to ``ROOT/c{px}``.
``check``
    On those files, compare ``read_crop_only`` with the full read for real crop
    arguments drawn by the v1.3 loader (must be identical), and time both readers in
    one process.
``supply`` (under ``torchrun --nproc-per-node=8``)
    Each process builds the v1.3 dataset and loader (16 workers, prefetch 4) over the
    subset and takes batches as fast as the workers produce them. Reports batches/s
    per process, samples/s per node, local-disk read GB/s, and CPU busy %, plus
    per-worker read and batch times. ``--cache disk`` evicts each file from the page
    cache after it is read, so every read comes from disk; ``--cache ram`` reads the
    subset into the page cache first. A full run reads ~80% from disk.

Appends one JSON line per supply run to ``ROOT/results.jsonl``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from olmoearth_pretrain.data.dataset import GetItemArgs, OlmoEarthDataset

RECIPE = Path(__file__).resolve().parent / "base.py"

# ---------------------------------------------------------------------------
# Worker-side timing and page-cache eviction. Spawned dataloader workers import this
# module again as __mp_main__, so these patches are active inside them. They are
# switched on by environment variables that the supply command sets.
# ---------------------------------------------------------------------------

_T = {"read": 0.0, "item": 0.0}


def _timed(fn, key):  # noqa: ANN001, ANN202
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _T[key] += time.perf_counter() - start

    return wrapper


def _evicting_getitem(fn):  # noqa: ANN001, ANN202
    """After reading a sample, drop its file from the page cache."""

    @functools.wraps(fn)
    def wrapper(self, args):  # noqa: ANN001, ANN202
        out = fn(self, args)
        index = self.sample_indices[args.idx]
        path = os.path.join(str(self.cache_dir), f"sample_{index}.h5")
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return out

    return wrapper


if os.environ.get("BENCH_TIMING_DIR"):
    import olmoearth_pretrain.data.dataloader as _dl_mod

    OlmoEarthDataset.read_h5_file = _timed(OlmoEarthDataset.read_h5_file, "read")
    OlmoEarthDataset._read_h5_crop = _timed(OlmoEarthDataset._read_h5_crop, "read")
    if os.environ.get("BENCH_EVICT") == "1":
        OlmoEarthDataset.__getitem__ = _evicting_getitem(OlmoEarthDataset.__getitem__)
    OlmoEarthDataset.__getitem__ = _timed(OlmoEarthDataset.__getitem__, "item")

    _orig_wrapper_iter = _dl_mod._IterableDatasetWrapper.__iter__

    def _timed_wrapper_iter(self):  # noqa: ANN001, ANN202
        batches = _orig_wrapper_iter(self)
        info = torch.utils.data.get_worker_info()
        worker_id = info.id if info is not None else 0
        out = Path(os.environ["BENCH_TIMING_DIR"])
        out.mkdir(parents=True, exist_ok=True)
        rank = self.data_loader.dp_rank
        with open(out / f"rank{rank}_worker{worker_id}.csv", "a") as f:
            while True:
                _T["read"] = _T["item"] = 0.0
                start = time.perf_counter()
                try:
                    batch = next(batches)
                except StopIteration:
                    return
                f.write(
                    f"{time.time():.3f},{time.perf_counter() - start:.4f},"
                    f"{_T['read']:.4f},{_T['item']:.4f},{int(batch[0])}\n"
                )
                f.flush()
                yield batch

    _dl_mod._IterableDatasetWrapper.__iter__ = _timed_wrapper_iter


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def build_configs(overrides: list[str]):  # noqa: ANN201
    """The v1.3 recipe's dataset and data loader configs, with overrides."""
    from olmoearth_pretrain.internal.experiment import SubCmd, build_config

    spec = importlib.util.spec_from_file_location("v1_3_base", RECIPE)
    assert spec is not None and spec.loader is not None
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    common = base.build_common_components(
        str(RECIPE), SubCmd.dry_run, "bench_data_supply", "local", overrides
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


def sample_path(directory: Path | str, index: int) -> str:
    """Path of one sample file."""
    return os.path.join(str(directory), f"sample_{int(index)}.h5")


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def prepare(args: argparse.Namespace) -> None:
    """Copy a subset of samples to local disk and write rechunked copies."""
    from olmoearth_pretrain.dataset.rechunk_h5 import rechunk_h5_dir

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    dataset_config, _ = build_configs([])
    dataset = dataset_config.build()
    dataset.prepare()
    assert dataset.sample_indices is not None
    rng = np.random.default_rng(0)
    subset = np.sort(
        rng.choice(dataset.sample_indices, size=args.n_samples, replace=False)
    )
    np.save(root / "subset.npy", subset)
    print(f"subset: {len(subset)} of {len(dataset.sample_indices)} samples", flush=True)

    orig = root / "orig"
    orig.mkdir(exist_ok=True)
    src_dir = dataset_config.h5py_dir

    def copy(index: int) -> int:
        dst = sample_path(orig, index)
        if os.path.exists(dst):
            return os.path.getsize(dst)
        shutil.copyfile(sample_path(src_dir, index), dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        return os.path.getsize(dst)

    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.copy_threads) as pool:
        total = sum(pool.map(copy, subset))
    elapsed = time.time() - start
    print(
        f"copied {total / 1e9:.1f} GB in {elapsed:.0f} s "
        f"({total / 1e9 / max(elapsed, 1e-9):.2f} GB/s)",
        flush=True,
    )
    for px in args.chunk_px:
        start = time.time()
        rechunk_h5_dir(orig, root / f"c{px}", subset, chunk_px=px)
        size = sum(os.path.getsize(sample_path(root / f"c{px}", i)) for i in subset)
        print(
            f"rechunked to {px}x{px}: {size / 1e9:.1f} GB "
            f"({size / total:.3f}x) in {time.time() - start:.0f} s",
            flush=True,
        )


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


def _loader_args(dataset_config, loader_config, n: int) -> list[GetItemArgs]:  # noqa: ANN001
    """The crop arguments the v1.3 loader draws for its first n samples."""
    from olmoearth_pretrain.data.dataloader import _IterableDatasetWrapper

    dataset = dataset_config.build()
    loader = loader_config.build(dataset, dp_process_group=None)
    loader.reshuffle(epoch=1)
    wrapper = _IterableDatasetWrapper(loader)
    indices = list(loader._get_local_instance_indices(loader.get_global_indices()))
    params = wrapper._get_batch_item_params_iterator(
        np.array(indices[:n]),
        loader.patch_sizes,
        loader.sampled_hw_p_list,
        loader.rank_batch_size,
    )
    return [
        GetItemArgs(
            idx=int(idx),
            patch_size=patch_size,
            sampled_hw_p=sampled_hw_p,
            token_budget=loader.token_budget,
            tokenization_config=loader.tokenization_config,
            target_t=target_t,
            budget_exclude_modalities=loader.budget_exclude_modalities,
        )
        for idx, patch_size, sampled_hw_p, target_t, _ in params
    ]


def check(args: argparse.Namespace) -> None:
    """read_crop_only must give the full read's samples; time both readers."""
    root = Path(args.root)
    common = [
        f"--dataset.filter_idx_file={root / 'subset.npy'}",
        f"--data_loader.work_dir={root / 'work_check'}",
        "--data_loader.num_workers=0",
    ]
    arms = {
        # The full read is set explicitly: the v1.3 recipe reads crops by default.
        "full_orig": [
            "--dataset.cache_dir=" + str(root / "orig"),
            "--dataset.read_crop_only=false",
        ],
        "crop_orig": [
            "--dataset.cache_dir=" + str(root / "orig"),
            "--dataset.read_crop_only=true",
        ],
    }
    for px in args.chunk_px:
        arms[f"crop_c{px}"] = [
            f"--dataset.cache_dir={root / f'c{px}'}",
            "--dataset.read_crop_only=true",
        ]
    datasets = {}
    loader_args: list[GetItemArgs] = []
    for name, overrides in arms.items():
        dataset_config, loader_config = build_configs(common + overrides)
        if not loader_args:
            loader_args = _loader_args(dataset_config, loader_config, args.n_samples)
        datasets[name] = dataset_config.build()
        datasets[name].prepare()
    print(f"checking {len(loader_args)} samples", flush=True)

    reference = datasets["full_orig"]
    mismatches = 0
    for i, item_args in enumerate(loader_args):
        np.random.seed(i)
        expected = reference[item_args][1].as_dict()
        for name, dataset in datasets.items():
            if name == "full_orig":
                continue
            np.random.seed(i)
            actual = dataset[item_args][1].as_dict()
            same = list(actual) == list(expected) and all(
                actual[k].dtype == v.dtype and np.array_equal(actual[k], v)
                for k, v in expected.items()
            )
            if not same:
                mismatches += 1
                print(f"MISMATCH {name} sample {i} {item_args[:4]}", flush=True)
    print(f"equivalence: {mismatches} mismatches", flush=True)

    # Single-process time per sample, files already in the page cache.
    for name, dataset in datasets.items():
        start = time.perf_counter()
        for i, item_args in enumerate(loader_args):
            np.random.seed(i)
            dataset[item_args]
        per_sample = (time.perf_counter() - start) / len(loader_args)
        print(
            f"{name}: {per_sample * 1000:.1f} ms per sample (one process)", flush=True
        )
    if mismatches:
        sys.exit(1)


# ---------------------------------------------------------------------------
# supply
# ---------------------------------------------------------------------------


def _md_read_bytes() -> int:
    """Bytes read so far from the local disk: md (RAID) devices, else NVMe disks."""
    md, nvme = 0, 0
    with open("/proc/diskstats") as f:
        for line in f:
            parts = line.split()
            name, read_bytes = parts[2], int(parts[5]) * 512
            if name.startswith("md"):
                md += read_bytes
            elif re.fullmatch(r"nvme\d+n\d+", name):
                nvme += read_bytes
    return md or nvme


def _cpu_times() -> tuple[int, int]:
    """(busy, total) jiffies over all CPUs."""
    with open("/proc/stat") as f:
        values = [int(v) for v in f.readline().split()[1:]]
    idle = values[3] + values[4]
    return sum(values) - idle, sum(values)


def _page_cache(paths: list[str], load: bool) -> None:
    """Read files into the page cache, or evict them from it."""

    def one(path: str) -> None:
        if load:
            with open(path, "rb") as f:
                while f.read(1 << 24):
                    pass
        else:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    with concurrent.futures.ThreadPoolExecutor(64) as pool:
        list(pool.map(one, paths))


def supply(args: argparse.Namespace) -> None:
    """Take batches from the v1.3 loader as fast as its workers make them."""
    import torch.distributed as dist

    root = Path(args.root)
    tag = f"{args.files}_{args.reader}_{args.cache}"
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    subset = np.load(root / "subset.npy")
    files_dir = root / args.files
    if local_rank == 0:
        paths = [sample_path(files_dir, i) for i in subset]
        start = time.time()
        _page_cache(paths, load=args.cache == "ram")
        print(
            f"[{tag}] page cache {args.cache} in {time.time() - start:.0f} s",
            flush=True,
        )
    dist.barrier()

    timing_dir = root / f"timing_{tag}"
    os.environ["BENCH_TIMING_DIR"] = str(timing_dir)
    os.environ["BENCH_EVICT"] = "1" if args.cache == "disk" else "0"
    overrides = [
        f"--dataset.cache_dir={files_dir}",
        f"--dataset.read_crop_only={'true' if args.reader == 'crop' else 'false'}",
        f"--dataset.filter_idx_file={root / 'subset.npy'}",
        f"--data_loader.work_dir={root / f'work_{tag}'}",
        f"--data_loader.num_dataset_repeats_per_epoch={args.repeats}",
    ]
    if args.num_workers is not None:
        overrides.append(f"--data_loader.num_workers={args.num_workers}")
    dataset_config, loader_config = build_configs(overrides)
    dataset = dataset_config.build()
    loader = loader_config.build(dataset)
    loader.reshuffle(epoch=1)
    batches = iter(loader)

    waits = []
    for _ in range(args.warmup):
        start = time.perf_counter()
        next(batches)
        waits.append(time.perf_counter() - start)
    dist.barrier()
    disk0, (busy0, total0) = _md_read_bytes(), _cpu_times()
    window_start = time.perf_counter()
    for _ in range(args.steps):
        start = time.perf_counter()
        next(batches)
        waits.append(time.perf_counter() - start)
    rank_seconds = time.perf_counter() - window_start
    dist.barrier()
    window = time.perf_counter() - window_start
    disk1, (busy1, total1) = _md_read_bytes(), _cpu_times()

    per_rank = torch.tensor([args.steps / rank_seconds], dtype=torch.float64)
    gathered = [torch.zeros_like(per_rank) for _ in range(world)]
    dist.all_gather(gathered, per_rank)
    if rank == 0:
        rates = [float(t) for t in gathered]
        rows = []
        for csv in timing_dir.glob("rank*_worker*.csv"):
            data = np.loadtxt(csv, delimiter=",", ndmin=2)
            rows.append(data[3:])  # skip each worker's first batches
        timing = np.concatenate(rows) if rows else np.zeros((0, 5))
        batch_size = loader_config.global_batch_size // world
        result = {
            "tag": tag,
            "files": args.files,
            "reader": args.reader,
            "cache": args.cache,
            "num_workers": loader_config.num_workers,
            "steps": args.steps,
            "batches_per_s_per_rank_min": min(rates),
            "batches_per_s_per_rank_mean": float(np.mean(rates)),
            "node_batches_per_s": world * args.steps / window,
            "node_samples_per_s": world * args.steps * batch_size / window,
            "step_s_if_supply_bound": window / args.steps,
            "disk_read_GBps": (disk1 - disk0) / window / 1e9,
            "cpu_busy_pct": 100 * (busy1 - busy0) / max(total1 - total0, 1),
            "worker_batch_s_median": float(np.median(timing[:, 1]))
            if len(timing)
            else None,
            "worker_read_s_median": float(np.median(timing[:, 2]))
            if len(timing)
            else None,
            "worker_item_s_median": float(np.median(timing[:, 3]))
            if len(timing)
            else None,
            "rank0_wait_s_mean_window": float(np.mean(waits[args.warmup :])),
            "window_s": window,
        }
        print(json.dumps(result), flush=True)
        with open(root / "results.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")
    dist.barrier()
    # Exit without interpreter teardown: shutting the workers down from here trips the
    # loader's worker-failure check, and some libraries the recipe imports hang in
    # their exit hooks. The workers see their parent exit and stop within ~5 s; the
    # launcher waits for them before the next run.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main() -> None:
    """Parse the subcommand and run it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--root", required=True)
    p.add_argument("--n-samples", type=int, default=80_000)
    p.add_argument("--chunk-px", type=int, nargs="+", default=[32, 16])
    p.add_argument("--copy-threads", type=int, default=64)
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--n-samples", type=int, default=2000)
    c.add_argument("--chunk-px", type=int, nargs="+", default=[32, 16])
    s = sub.add_parser("supply")
    s.add_argument("--root", required=True)
    s.add_argument("--files", required=True, help="orig or c{px}")
    s.add_argument("--reader", choices=["full", "crop"], required=True)
    s.add_argument("--cache", choices=["disk", "ram"], required=True)
    s.add_argument("--warmup", type=int, default=60)
    s.add_argument("--steps", type=int, default=600)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    {"prepare": prepare, "check": check, "supply": supply}[args.cmd](args)


if __name__ == "__main__":
    main()
