"""Where does v1.3 dataloader time go? Per-batch worker timings under real training.

Runs the v1.3 release training step (shared batch shapes on by default) for
``DATA_PROFILE_STEPS`` steps with no checkpointing or evals, and instruments every
dataloader worker on every rank. For each batch a worker builds it appends one CSV
row to ``<save_folder>/data_timing/rank{R}_worker{W}.csv``:

    patch_size, height_px, width_px, timesteps, batch_s, read_s, fill_s, item_s, epoch

* ``batch_s``: wall time to produce the batch (all samples + collate/masking)
* ``read_s``: inside ``OlmoEarthDataset.read_h5_file`` (open + read + decompress)
* ``fill_s``: inside ``fill_sample_with_missing_values``
* ``item_s``: the whole per-sample ``__getitem__`` (read + fill + subset +
  normalize); ``batch_s - item_s`` is collation, transform and masking.

Near the end rank 0 reads every worker's CSV and logs a summary
("DATA_PROFILE_SUMMARY") grouped by patch size and grid size, plus how fast
the workers can supply batches compared with how fast the step consumes them.

Spawned dataloader workers re-run this module's top-level code (as
``__mp_main__``), so the instrumentation below is active inside them.

Arms are plain CLI overrides, e.g. ``--data_loader.num_workers=32`` or
``--data_loader.shared_batch_shapes=false``.
"""

import functools
import logging
import os
import time
from pathlib import Path

import torch
from base import (
    build_common_components,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from base import build_dataloader_config as _v1_3_build_dataloader_config
from base import build_trainer_config as _v1_3_build_trainer_config
from olmo_core.train.callbacks import Callback
from olmo_core.train.common import Duration, LoadStrategy

import olmoearth_pretrain.data.dataloader as dl_mod
from olmoearth_pretrain.data.dataset import OlmoEarthDataset
from olmoearth_pretrain.internal.experiment import CommonComponents, main

logger = logging.getLogger(__name__)

DATA_PROFILE_STEPS = int(os.environ.get("DATA_PROFILE_STEPS", "1201"))
WANDB_PROJECT = "josiahs_v1_3_profile"

# ---------------------------------------------------------------------------
# Worker-side timers (each worker process has its own copy of this dict).
# ---------------------------------------------------------------------------

_TIMERS = {"read": 0.0, "fill": 0.0, "item": 0.0}


def _accumulate(fn, key):  # noqa: ANN001, ANN202
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _TIMERS[key] += time.perf_counter() - start

    return wrapper


OlmoEarthDataset.read_h5_file = _accumulate(OlmoEarthDataset.read_h5_file, "read")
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
            for key in _TIMERS:
                _TIMERS[key] = 0.0
            start = time.perf_counter()
            try:
                batch = next(batches)
            except StopIteration:
                return
            batch_s = time.perf_counter() - start
            sample = batch[1]
            s2 = getattr(sample, "sentinel2_l2a", None)
            h, w, t = (
                (int(s2.shape[1]), int(s2.shape[2]), int(s2.shape[3]))
                if s2 is not None
                else (-1, -1, -1)
            )
            f.write(
                f"{int(batch[0])},{h},{w},{t},{batch_s:.4f},{_TIMERS['read']:.4f},"
                f"{_TIMERS['fill']:.4f},{_TIMERS['item']:.4f},"
                f"{self.data_loader.epoch}\n"
            )
            f.flush()
            yield batch


dl_mod._IterableDatasetWrapper.__iter__ = _timed_wrapper_iter

# ---------------------------------------------------------------------------
# Rank-0 summary, logged shortly before the run ends.
# ---------------------------------------------------------------------------


class DataProfileSummaryCallback(Callback):
    """Summarize every worker's CSV on rank 0 a few steps before the end."""

    def post_step(self) -> None:
        """Log the summary once, 3 steps before the configured max duration."""
        if self.step != self.trainer.max_steps - 3 or torch.distributed.get_rank() != 0:
            return
        import pandas as pd

        out_dir = Path(str(self.trainer.work_dir)) / "data_timing"
        frames = []
        for path in sorted(out_dir.glob("rank*_worker*.csv")):
            rank = int(path.stem.split("_")[0][4:])
            df = pd.read_csv(
                path,
                header=None,
                names=[
                    "ps",
                    "h",
                    "w",
                    "t",
                    "batch_s",
                    "read_s",
                    "fill_s",
                    "item_s",
                    "epoch",
                ],
            )
            df["rank"] = rank
            frames.append(df)
        if not frames:
            logger.info("DATA_PROFILE_SUMMARY: no worker timing files found")
            return
        df = pd.concat(frames, ignore_index=True)
        df["hw"] = df["h"] // df["ps"]
        df["other_item_s"] = df["item_s"] - df["read_s"] - df["fill_s"]
        df["collate_s"] = df["batch_s"] - df["item_s"]
        cols = ["batch_s", "read_s", "fill_s", "other_item_s", "collate_s"]
        workers = self.trainer.data_loader.num_workers  # type: ignore[attr-defined]
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            overall = df[cols].describe(percentiles=[0.5, 0.9, 0.99]).T
            by_ps = df.groupby("ps")[cols].mean()
            by_ps["batches"] = df.groupby("ps").size()
            by_hw = df.groupby("hw")[cols].mean()
            by_hw["batches"] = df.groupby("hw").size()
            by_rank = df.groupby("rank")["batch_s"].agg(["mean", "max", "count"])
            by_epoch = df.groupby("epoch")[cols].mean()
            by_epoch["batches"] = df.groupby("epoch").size()
            by_epoch["batches_per_s_per_rank"] = workers / by_epoch["batch_s"]
            logger.info(
                "DATA_PROFILE_SUMMARY\n"
                f"workers per rank: {workers}; batches timed: {len(df)}\n"
                f"mean batch production time per worker: {df['batch_s'].mean():.3f} s"
                f" -> each rank can supply ~{workers / df['batch_s'].mean():.2f} batches/s\n"
                f"\n== overall (seconds per batch) ==\n{overall}\n"
                f"\n== by patch size (mean seconds per batch) ==\n{by_ps}\n"
                f"\n== by grid size hw (mean seconds per batch) ==\n{by_hw}\n"
                f"\n== by rank ==\n{by_rank}\n"
                f"\n== by epoch (with cache_dir set, epoch 1 reads Weka and "
                f"fills the cache; later epochs read local disk) ==\n{by_epoch}\n"
            )


def build_dataloader_config(common: CommonComponents):
    """v1.3 dataloader with shared batch shapes on (override to compare)."""
    config = _v1_3_build_dataloader_config(common)
    config.shared_batch_shapes = True
    return config


def build_trainer_config(common: CommonComponents):
    """v1.3 trainer, no checkpoints or evals, plus the data-profile summary."""
    trainer_config = _v1_3_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(DATA_PROFILE_STEPS)
    trainer_config.load_strategy = LoadStrategy.never
    # Disable rather than remove: olmo-core re-adds a default async checkpointer,
    # and an async save on the final step races with shutdown.
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.add_callback("data_profile_summary", DataProfileSummaryCallback())
    return trainer_config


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
