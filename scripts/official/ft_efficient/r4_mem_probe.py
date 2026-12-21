"""Worst-case GPU memory probe for the round-4 F2 / F2warm / PS6 recipes, 1 GPU.

As ``mem_probe.py`` of arms M / O: every rank batch is forced to one of ``SHAPES``
(patch size, grid, timesteps, location-query patch size) and filled with the 64 samples
that have every modality at every timestep (``memfix/full_samples_M.json``), so each
step is the heaviest batch the dataloader can draw at that shape. Each shape runs
``REPEATS`` steps at each chunk limit in ``LIMITS``
(``max_forward_location_queries``); after every step the rank-0 log prints ``MEMPROBE``
with the step's peak allocated / reserved memory and time. An OOM is logged and the
step is skipped. Nothing is loaded or saved (the distillation teacher is loaded).

A run name containing ``all`` instead enumerates every batch shape the dataloader can
draw (each grid at its smallest and largest timestep count, every allowed
location-query patch size), one step each at the recipe's own chunk limit.

The run name picks the recipe: ``*PS6*`` -> r4_ps6, otherwise r4_f2. Launch with one
GPU and a global batch of 64 (= one 64-sample rank batch, as on 8 GPUs at 512):

    python scripts/official/ft_efficient/r4_mem_probe.py launch memprobe_r4_F2 ai2/jupiter \
        --launch.num_gpus=1 --data_loader.global_batch_size=64 ...
"""

import json
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from olmo_core.train.callbacks import Callback  # noqa: E402
from olmo_core.train.common import Duration, LoadStrategy  # noqa: E402

from olmoearth_pretrain.data import dataloader as dataloader_module  # noqa: E402
from olmoearth_pretrain.internal.experiment import main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)

logger = logging.getLogger(__name__)

PS6 = len(sys.argv) > 2 and "PS6" in sys.argv[2]
ALL = len(sys.argv) > 2 and "all" in sys.argv[2]
if PS6:
    import r4_ps6 as recipe  # noqa: E402
else:
    import r4_f2 as recipe  # noqa: E402

SAMPLES_FILE = (
    "/weka/dfive-default/agent/favyen/2026-12-05-favyen-ft-efficient-model/memfix/"
    "full_samples_M.json"
)
# (patch_size, sampled_hw_p, target_t, location_query_patch_size): the shapes with the
# most location queries per sample at the 4096 budget, each at the largest t the
# 3072-token budget allows (6 encoder band sets per timestep), the shapes just under
# the chunk limits, the heaviest distillation shape (32+ px, 12 timesteps), and a
# light control.
if PS6:
    SHAPES = [
        (6, 20, 1, 2),  # 120 px, 3600 queries
        (6, 10, 5, 1),  # 60 px, 3600 queries
        (6, 7, 10, 1),  # 42 px, 1764 queries (unchunked at 2048)
        (6, 15, 2, 2),  # 90 px, 2025 queries (unchunked at 2048)
        (6, 5, 12, 1),  # 30 px, 900 queries, 12 timesteps
        (6, 8, 8, 6),  # control: 64 queries
    ]
    LIMITS = [64 * 2048, 64 * 1024]
else:
    SHAPES = [
        (8, 8, 8, 1),  # 64 px, 4096 queries
        (8, 16, 2, 2),  # 128 px, 4096 queries
        (8, 11, 4, 2),  # 88 px, 1936 queries (unchunked at 2048)
        (8, 5, 12, 1),  # 40 px, 1600 queries, 12 timesteps
        (8, 4, 12, 1),  # 32 px, 1024 queries, 12 timesteps (unchunked at 1024)
        (8, 11, 4, 4),  # 88 px, 484 queries (unchunked at 512)
        (8, 8, 8, 8),  # control: 64 queries
    ]
    LIMITS = [64 * 2048, 64 * 1024, 64 * 512, 64 * 256]
REPEATS = 2
if ALL:
    LIMITS = [
        recipe.r4_best.MAX_FORWARD_LOCATION_QUERIES
        if PS6
        else recipe.MAX_FORWARD_LOCATION_QUERIES
    ]
    REPEATS = 1
    SHAPES = []  # filled from the dataloader on the first batch
STEPS_PER_SHAPE = REPEATS * len(LIMITS)


def _all_shapes(dl, patch_size: int, hw_p_to_sample) -> list[tuple[int, int, int, int]]:
    """Every (patch size, grid, t, location-query patch size) the dataloader can draw, t at both ends."""
    shapes = []
    for hw in sorted(
        {int(h) for h in hw_p_to_sample if 0 < h <= dl.tile_size // patch_size}
    ):
        fixed = dl._space_only_bandsets * hw * hw + dl._static_bandsets
        per_t = dl._space_time_bandsets * hw * hw + dl._time_bandsets
        max_t = int(min(dl.max_timesteps, (dl.token_budget - fixed) // per_t))
        min_t = 1
        if dl.min_tokens_per_instance > fixed:
            min_t = int(max(1, -(-(dl.min_tokens_per_instance - fixed) // per_t)))
        if max_t < min_t:
            continue
        for t in sorted({min_t, max_t}):
            for lqps in range(1, patch_size + 1):
                if patch_size % lqps == 0 and (
                    lqps == patch_size
                    or (hw * patch_size // lqps) ** 2 <= dl.max_location_queries
                ):
                    shapes.append((patch_size, hw, t, lqps))
    return shapes


def _forced_batch_params(
    self, indices, patch_size_list, hw_p_to_sample, rank_batch_size
):
    """Yield the forced shapes on the full samples, ``STEPS_PER_SHAPE`` rank batches per shape."""
    full = json.load(open(SAMPLES_FILE))["indices"]
    if ALL and not SHAPES:
        SHAPES.extend(
            _all_shapes(self.data_loader, int(patch_size_list[0]), hw_p_to_sample)
        )
        logger.info(f"MEMPROBE enumerating {len(SHAPES)} shapes")
    batch = 0
    while True:
        shape = SHAPES[(batch // STEPS_PER_SHAPE) % len(SHAPES)]
        for i in range(rank_batch_size):
            yield (full[i % len(full)], *shape)
        batch += 1


dataloader_module._IterableDatasetWrapper._get_batch_item_params_iterator = (
    _forced_batch_params
)

_train_batch = LatentMIMTrainModule.train_batch
_calls = [0]


def _train_batch_oom_tolerant(self, batch, dry_run: bool = False):
    self.max_forward_location_queries = LIMITS[(_calls[0] // REPEATS) % len(LIMITS)]
    _calls[0] += 1
    try:
        return _train_batch(self, batch, dry_run=dry_run)
    except torch.OutOfMemoryError as e:
        logger.warning(
            f"MEMPROBE {_describe(batch)} limit={self.max_forward_location_queries} "
            f"OOM: {str(e)[:200]}"
        )
        if self.weight_caster is not None:
            self.weight_caster.end_step()
        self.zero_grads()
        torch.cuda.empty_cache()


LatentMIMTrainModule.train_batch = _train_batch_oom_tolerant


def _describe(batch) -> str:
    patch_size, sample = batch[0], batch[1]
    lqps = batch[-1] if len(batch) > 2 else None
    s2 = sample.sentinel2_l2a
    b, h, w, t = s2.shape[:4]
    queries = (h // (lqps or patch_size)) * (w // (lqps or patch_size))
    return (
        f"ps={patch_size} crop={h}x{w} t={t} lqps={lqps} B={b} queries/sample={queries}"
    )


class PeakMemoryCallback(Callback):
    """Log each step's peak allocated / reserved CUDA memory with its batch shape."""

    def pre_step(self, batch):
        """Reset the peak counters and remember the batch shape."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self._desc = _describe(batch)
        self._start = time.perf_counter()

    def post_train_batch(self):
        """Log the step's peaks (forward + backward, before the optimizer step)."""
        torch.cuda.synchronize()
        seconds = time.perf_counter() - self._start
        alloc = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        limit = LIMITS[((_calls[0] - 1) // REPEATS) % len(LIMITS)]
        logger.info(
            f"MEMPROBE step={self.step} {self._desc} limit={limit} "
            f"peak_alloc_gib={alloc:.2f} peak_reserved_gib={reserved:.2f} "
            f"train_batch_s={seconds:.3f}"
        )
        if ALL and _calls[0] >= len(SHAPES) * STEPS_PER_SHAPE:
            logger.info("MEMPROBE DONE")
            self.trainer.cancel_run("all shapes probed")


def build_dataloader_config(common):
    """The recipe's dataloader, loading in the main process (the forced shapes live here)."""
    config = recipe.build_dataloader_config(common)
    config.num_workers = 0
    config.prefetch_factor = None
    return config


def build_dataset_config(common):
    """The recipe's dataset, read straight from WEKA (no NVMe cache)."""
    config = recipe.build_dataset_config(common)
    for c in getattr(config, "dataset_configs", [config]):
        c.cache_dir = None
    return config


def build_trainer_config(common):
    """The recipe's trainer, without checkpoints or W&B, for one pass over the shapes."""
    config = recipe.build_trainer_config(common)
    config.max_duration = Duration.steps(
        2000 if ALL else len(SHAPES) * STEPS_PER_SHAPE + 1
    )
    config.hard_stop = None
    config.load_strategy = LoadStrategy.never
    config.callbacks["checkpointer"].enabled = False
    config.callbacks["wandb"].enabled = False
    config.add_callback("peak_memory", PeakMemoryCallback())
    return config


if __name__ == "__main__":
    main(
        common_components_builder=recipe.build_common_components,
        model_config_builder=recipe.build_model_config,
        train_module_config_builder=recipe.build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=recipe.build_visualize_config,
    )
