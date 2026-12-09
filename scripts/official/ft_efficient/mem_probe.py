"""Worst-case GPU memory probe for arms M (rc_pixsup) and O (rc_pixsup_openset), 1 GPU.

Every rank batch is forced to one of ``SHAPES`` (patch size, grid, timesteps, location-query
patch size) and filled with the 64 samples that have every modality at every timestep
(``memfix/full_samples_{M,O}.json``, from ``memfix/bin/select_full_samples.py``), so each
step is the heaviest batch the dataloader can draw at that shape. Each shape runs
``REPEATS`` steps; after every step the rank-0 log prints ``MEMPROBE`` with the step's
peak allocated / reserved memory. An OOM is logged (``MEMPROBE ... OOM``) and the step is
skipped instead of failing the run. Nothing is loaded or saved.

A run name containing ``_O`` probes arm O, otherwise arm M. Launch with one GPU and a
global batch of 64 (= one 64-sample rank batch, as on 8 GPUs at 512):

    python scripts/official/ft_efficient/mem_probe.py launch memprobe_M ai2/jupiter \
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v1_3"))

from olmo_core.train.callbacks import Callback  # noqa: E402
from olmo_core.train.common import Duration, LoadStrategy  # noqa: E402

from olmoearth_pretrain.data import dataloader as dataloader_module  # noqa: E402
from olmoearth_pretrain.internal.experiment import main  # noqa: E402
from olmoearth_pretrain.train.train_module.latent_mim import (  # noqa: E402
    LatentMIMTrainModule,
)

logger = logging.getLogger(__name__)

ARM = "O" if len(sys.argv) > 2 and "_O" in sys.argv[2] else "M"
if ARM == "O":
    import rc_pixsup_openset as recipe  # noqa: E402
else:
    import rc_pixsup as recipe  # noqa: E402

SAMPLES_FILE = (
    "/weka/dfive-default/agent/favyen/2026-12-05-favyen-ft-efficient-model/memfix/"
    f"full_samples_{ARM}.json"
)
# (patch_size, sampled_hw_p, target_t, location_query_patch_size): the shapes with the
# most location queries per sample at the 4096 budget, each at the largest t the
# 3072-token budget allows (the loader counts 6 encoder band sets per timestep: the
# modalities' default band sets, as data_loader.tokenization_config is None), plus a
# light control.
SHAPES = [
    (8, 16, 2, 2),  # 4096 queries, 128 px crop
    (4, 16, 2, 1),  # 4096 queries, 64 px crop
    (8, 8, 8, 1),  # 4096 queries, 64 px crop, 8 timesteps
    (7, 9, 6, 1),  # 3969 queries
    (6, 20, 1, 2),  # 3600 queries, 120 px crop, most decoded map tokens
    (8, 15, 2, 2),  # 3600 queries, 120 px crop
    (6, 10, 5, 1),  # 3600 queries
    (8, 7, 10, 1),  # 3136 queries, 10 timesteps
    (8, 6, 12, 1),  # 2304 queries, 12 timesteps
    (8, 8, 8, 8),  # control: 64 queries
]
REPEATS = 3


def _forced_batch_params(
    self, indices, patch_size_list, hw_p_to_sample, rank_batch_size
):
    """Yield the forced shapes on the full samples, ``REPEATS`` rank batches per shape."""
    full = json.load(open(SAMPLES_FILE))["indices"]
    batch = 0
    while True:
        shape = SHAPES[(batch // REPEATS) % len(SHAPES)]
        for i in range(rank_batch_size):
            yield (full[i % len(full)], *shape)
        batch += 1


dataloader_module._IterableDatasetWrapper._get_batch_item_params_iterator = (
    _forced_batch_params
)

_train_batch = LatentMIMTrainModule.train_batch


def _train_batch_oom_tolerant(self, batch, dry_run: bool = False):
    try:
        return _train_batch(self, batch, dry_run=dry_run)
    except torch.OutOfMemoryError as e:
        logger.warning(f"MEMPROBE {_describe(batch)} OOM: {str(e)[:200]}")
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
        logger.info(
            f"MEMPROBE step={self.step} {self._desc} "
            f"peak_alloc_gib={alloc:.2f} peak_reserved_gib={reserved:.2f} "
            f"train_batch_s={seconds:.3f}"
        )


def build_dataloader_config(common):
    """The arm's dataloader, loading in the main process (the forced shapes live here)."""
    config = recipe.build_dataloader_config(common)
    config.num_workers = 0
    config.prefetch_factor = None
    return config


def build_dataset_config(common):
    """The arm's dataset, read straight from WEKA (no NVMe cache)."""
    config = recipe.build_dataset_config(common)
    for c in getattr(config, "dataset_configs", [config]):
        c.cache_dir = None
    return config


def build_trainer_config(common):
    """The arm's trainer, without checkpoints or W&B, for len(SHAPES) * REPEATS steps."""
    config = recipe.build_trainer_config(common)
    config.max_duration = Duration.steps(len(SHAPES) * REPEATS + 1)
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
