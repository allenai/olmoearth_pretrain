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
import random
import sys
import time
from pathlib import Path

import numpy as np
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
    (6, 20, 1, 2),  # 3600 queries, 120 px crop, most decoded map tokens
    (8, 15, 2, 2),  # 3600 queries, 120 px crop
    (8, 6, 12, 1),  # 2304 queries, 12 timesteps
    (6, 15, 2, 2),  # 2025 queries, 90 px crop: largest unchunked at 64 x 2048
    (4, 11, 4, 1),  # 1936 queries, 4 timesteps
    (8, 16, 2, 4),  # 1024 queries, 128 px crop
    (8, 16, 2, 8),  # 256 queries, 128 px crop
    (8, 8, 8, 2),  # 1024 queries, 64 px crop, 8 timesteps: unchunked under O's rules
    (4, 16, 2, 2),  # 1024 queries, 64 px crop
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
# A run name containing "_gc": on the first rank batch of each shape, before the real step,
# compute the gradients unchunked twice (the run-to-run noise floor of the bf16 kernels)
# and chunked once (at least 2 chunks), from the same RNG state, and log the relative
# differences. The step's MEMPROBE peak then includes these extra passes; read peaks and
# timings from the other repeats.
GRADCHECK = len(sys.argv) > 2 and "_gc" in sys.argv[2]
_calls = [0]


def _rng_states():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
    )


def _set_rng_states(states) -> None:
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])
    torch.cuda.set_rng_state(states[3])


def _grads_once(self, batch, limit, states):
    """Gradients of one train_batch at chunk limit ``limit`` (None if it OOMs)."""
    saved_limit = self.max_forward_location_queries
    self.max_forward_location_queries = limit
    _set_rng_states(states)
    try:
        _train_batch(self, batch, dry_run=True)
        grads = {
            n: p.grad.detach().clone()
            for n, p in self.model.named_parameters()
            if p.grad is not None
        }
    except torch.OutOfMemoryError:
        if self.weight_caster is not None:
            self.weight_caster.end_step()
        grads = None
    finally:
        self.max_forward_location_queries = saved_limit
        self.zero_grads()
        torch.cuda.empty_cache()
    return grads


def _rel(got, want) -> tuple[float, float, str]:
    """Global relative L2 error and the worst per-tensor one (with its name)."""
    num = sum(((got[n] - want[n]).float().norm() ** 2) for n in want).sqrt()
    den = sum((want[n].float().norm() ** 2) for n in want).sqrt()
    worst = max(
        (
            (
                (got[n] - want[n]).float().norm()
                / want[n].float().norm().clamp(min=1e-12)
            ).item(),
            n,
        )
        for n in want
    )
    return (num / den).item(), worst[0], worst[1]


def _gradcheck(self, batch) -> None:
    patch_size, sample = batch[0], batch[1]
    lqps = batch[-1] if len(batch) > 2 else None
    h = sample.sentinel2_l2a.shape[1]
    queries = sample.batch_size * (h // (lqps or patch_size)) ** 2
    limit = self.max_forward_location_queries
    if not limit or self.num_forward_chunks(sample, patch_size, lqps) < 2:
        limit = -(-queries // 2)  # force 2 chunks
    states = _rng_states()
    full_a = _grads_once(self, batch, None, states)
    full_b = _grads_once(self, batch, None, states)
    chunked = _grads_once(self, batch, limit, states)
    # The same unchunked step from another RNG state: how far apart two draws of the
    # stochastic regularizers (drop path, band dropout) put the gradients.
    torch.manual_seed(12345)
    reseed = _grads_once(self, batch, None, _rng_states())
    _set_rng_states(states)
    desc = _describe(batch)
    if full_a is None or full_b is None or chunked is None:
        logger.info(
            f"MEMPROBE GRADCHECK {desc} limit={limit} OOM: full_a={full_a is None} "
            f"full_b={full_b is None} chunked={chunked is None}"
        )
        return
    floor = _rel(full_b, full_a)
    err = _rel(chunked, full_a)
    other = _rel(reseed, full_a) if reseed is not None else (float("nan"), 0.0, "")
    logger.info(
        f"MEMPROBE GRADCHECK {desc} limit={limit} same_keys={chunked.keys() == full_a.keys()} "
        f"noise_floor_rel={floor[0]:.2e} (worst {floor[1]:.2e} {floor[2]}) "
        f"chunked_rel={err[0]:.2e} (worst {err[1]:.2e} {err[2]}) "
        f"reseed_rel={other[0]:.2e}"
    )


def _train_batch_oom_tolerant(self, batch, dry_run: bool = False):
    if GRADCHECK and _calls[0] % REPEATS == 0:
        _gradcheck(self, batch)
    _calls[0] += 1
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
