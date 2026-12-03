"""Where do data stalls come from? Per-batch timings on both sides of the dataloader.

With ranks balanced, one rank waiting for its next batch holds all eight at the
gradient all-reduce. Stalls of 2-105 s show up in every v1.3 run (every 16 steps in
epoch 1, when one of a rank's 16 workers is slow; occasional large ones later). This
run records, on the RC recipe as configured (cache, shared shapes, reserved cores):

* ``<save_folder>/data_wait/rank{R}.csv`` (training process, one row per batch):
  ``batch_index, unix_time, wait_s`` -- how long ``next()`` on the data loader took.
* ``<save_folder>/data_timing/rank{R}_worker{W}.csv`` (each worker, one row per batch):
  ``unix_time_done, pid, patch_size, height_px, timesteps, batch_s, read_s, fill_s,
  item_s, cache_misses, miss_copy_s, epoch``. ``read_s`` includes ``miss_copy_s`` (the
  Weka-to-NVMe copy on a cache miss); ``batch_s - item_s`` is collation, transform and
  masking.

Plus the per-rank step timing of ``profile_ranks_rc.py``. Match a long ``wait_s`` on
some rank to the worker batch that arrived just after it (by time) to see which phase
was slow. Spawned workers re-run this module's top level, so the worker-side
instrumentation is active inside them.
"""

import functools
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_ranks_rc  # noqa: E402  (per-rank step timing + profile_step instrumentation)
from profile_ranks_rc import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_trainer_config,
    build_visualize_config,
)

import olmoearth_pretrain.data.dataloader as dl_mod  # noqa: E402
from olmoearth_pretrain.data.dataset import OlmoEarthDataset  # noqa: E402
from olmoearth_pretrain.internal.experiment import main  # noqa: E402

# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------

_T = {"read": 0.0, "fill": 0.0, "item": 0.0, "misses": 0, "miss_copy": 0.0}


def _accumulate(fn, key):  # noqa: ANN001, ANN202
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _T[key] += time.perf_counter() - start

    return wrapper


_orig_read = OlmoEarthDataset.read_h5_file


@functools.wraps(_orig_read)
def _timed_read(self, h5_file_path):  # noqa: ANN001, ANN202
    miss = (
        self.cache_dir is not None and not (self.cache_dir / h5_file_path.name).exists()
    )
    start = time.perf_counter()
    try:
        return _orig_read(self, h5_file_path)
    finally:
        elapsed = time.perf_counter() - start
        _T["read"] += elapsed
        if miss:
            _T["misses"] += 1
            _T["miss_copy"] += elapsed


OlmoEarthDataset.read_h5_file = _timed_read
OlmoEarthDataset.fill_sample_with_missing_values = _accumulate(
    OlmoEarthDataset.fill_sample_with_missing_values, "fill"
)
OlmoEarthDataset.__getitem__ = _accumulate(OlmoEarthDataset.__getitem__, "item")

_orig_wrapper_iter = dl_mod._IterableDatasetWrapper.__iter__


def _timed_wrapper_iter(self):  # noqa: ANN001, ANN202
    batches = _orig_wrapper_iter(self)
    info = torch.utils.data.get_worker_info()
    worker_id = info.id if info is not None else 0
    out_dir = Path(str(self.data_loader.work_dir)) / "data_timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"rank{self.data_loader.dp_rank}_worker{worker_id}.csv"
    with open(path, "a") as f:
        while True:
            for key in _T:
                _T[key] = 0
            start = time.perf_counter()
            try:
                batch = next(batches)
            except StopIteration:
                return
            batch_s = time.perf_counter() - start
            s2 = getattr(batch[1], "sentinel2_l2a", None)
            h, t = (int(s2.shape[1]), int(s2.shape[3])) if s2 is not None else (-1, -1)
            f.write(
                f"{time.time():.3f},{os.getpid()},{int(batch[0])},{h},{t},"
                f"{batch_s:.4f},{_T['read']:.4f},{_T['fill']:.4f},{_T['item']:.4f},"
                f"{_T['misses']},{_T['miss_copy']:.4f},{self.data_loader.epoch}\n"
            )
            f.flush()
            yield batch


dl_mod._IterableDatasetWrapper.__iter__ = _timed_wrapper_iter

# ---------------------------------------------------------------------------
# Training-process side: how long each rank waits for its next batch.
# ---------------------------------------------------------------------------

_orig_loader_iter = dl_mod.OlmoEarthDataLoader.__iter__
_WAIT = {"index": 0}


def _timed_loader_iter(self):  # noqa: ANN001, ANN202
    batches = iter(_orig_loader_iter(self))
    out_dir = Path(str(self.work_dir)) / "data_wait"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"rank{self.dp_rank}.csv", "a") as f:
        while True:
            start = time.perf_counter()
            try:
                batch = next(batches)
            except StopIteration:
                return
            wait_s = time.perf_counter() - start
            f.write(f"{_WAIT['index']},{time.time():.3f},{wait_s:.4f}\n")
            f.flush()
            _WAIT["index"] += 1
            yield batch


dl_mod.OlmoEarthDataLoader.__iter__ = _timed_loader_iter

assert profile_ranks_rc is not None  # keep the instrumentation import

if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
