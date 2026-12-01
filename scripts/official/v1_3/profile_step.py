"""Short profiled run of the v1.3 release recipe to attribute in-step time.

Identical to the ``base.py`` training step except:

* ``max_duration`` is ``PROFILE_STEPS`` (default 500) and nothing is saved or
  loaded (no checkpointer, ``LoadStrategy.never``);
* in-loop evals are removed;
* olmo-core's ``ProfilerCallback`` traces ``PROFILE_ACTIVE`` steps (default 10)
  starting at ~step 56 on rank 0, with CUDA sync events recorded;
* the components under suspicion are wrapped in ``torch.profiler.record_function``
  ranges (``prof/*``) so the logged tables split GPU time by component instead of
  by raw aten op; and
* every step, on every rank, the gradient all-reduce is timed with a device sync
  on each side and logged as ``prof/allreduce_wait_s`` (mean and max over ranks).
  Moving the gradients takes ~2 ms on NVLink, so this is almost entirely time a
  rank spends waiting for the slowest rank -- a direct per-step measure of
  cross-rank load imbalance.

The annotations and the timing syncs do not change any computation. The extra
sync per step perturbs step time slightly; it is the same in every arm, so
compare arms against each other, not against unprofiled runs.

Read the "PROF_SUMMARY" and "Profile by inclusive GPU time" tables in the rank-0
Beaker log; compare ``throughput/device/BPS`` and ``prof/allreduce_wait_s`` in W&B.
The full chrome trace is persisted under ``<save_folder>/profiler``.
"""

import functools
import logging
import os
import time

import torch
from base import (
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from base import build_trainer_config as _v1_3_build_trainer_config
from olmo_core.train.callbacks import ProfilerCallback
from olmo_core.train.common import Duration, LoadStrategy, ReduceType
from torch.profiler import record_function

import olmoearth_pretrain.nn.attention as attention_mod
import olmoearth_pretrain.train.train_module.latent_mim as latent_mim_module_mod
from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.flexi_vit import AttentionPooler, Encoder, Predictor
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHead,
)
from olmoearth_pretrain.nn.supervision_head import SupervisionHead
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec
from olmoearth_pretrain.train.train_module.train_module import OlmoEarthTrainModule

logger = logging.getLogger(__name__)

PROFILE_STEPS = int(os.environ.get("PROFILE_STEPS", "500"))
PROFILE_ACTIVE = int(os.environ.get("PROFILE_ACTIVE", "10"))
WANDB_PROJECT = "josiahs_v1_3_profile"

# ---------------------------------------------------------------------------
# record_function annotations (no numerical change).
# ---------------------------------------------------------------------------


def _annotate(fn, name):  # noqa: ANN001, ANN202
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        with record_function(name):
            return fn(*args, **kwargs)

    return wrapper


# attention.py and the LatentMIM train module import these functions by name,
# so patch those bindings.
# Older Attention calls the per-tensor RoPE functions; newer Attention builds the
# RoPE tables once per layer (shared by q and k in self-attention) and then
# applies them. Label whichever this checkout's Attention uses.
for _name, _label in (
    ("apply_3d_mixed_rope", "prof/rope_3d_mixed"),
    ("apply_2d_axial_rope", "prof/rope_2d_axial"),
    ("mixed_3d_rope_cos_sin", "prof/rope_3d_mixed_tables"),
    ("axial_2d_rope_cos_sin", "prof/rope_2d_axial_tables"),
    ("apply_rope_cos_sin", "prof/rope_apply"),
):
    if hasattr(attention_mod, _name):
        setattr(attention_mod, _name, _annotate(getattr(attention_mod, _name), _label))
latent_mim_module_mod.compute_supervision_loss = _annotate(
    latent_mim_module_mod.compute_supervision_loss, "prof/loss_supervision"
)
attention_mod.Attention.sdpa = _annotate(attention_mod.Attention.sdpa, "prof/sdpa")
AttentionPooler.forward = _annotate(AttentionPooler.forward, "prof/attention_pooler")
Predictor.forward = _annotate(Predictor.forward, "prof/decoder")
SupervisionHead.forward = _annotate(SupervisionHead.forward, "prof/supervision_head")
LocationTokenDistillationHead.forward = _annotate(
    LocationTokenDistillationHead.forward, "prof/distillation_head"
)
ModalityPatchDiscriminationMaskedNegativesVec.compute = _annotate(
    ModalityPatchDiscriminationMaskedNegativesVec.compute, "prof/loss_patch_disc"
)
OlmoEarthTrainModule.optim_step = _annotate(
    OlmoEarthTrainModule.optim_step, "prof/optim_step"
)
# Static methods: re-wrap as staticmethod so instance calls still work.
Encoder.add_removed_tokens = staticmethod(
    _annotate(Encoder.add_removed_tokens, "prof/add_removed_tokens")
)
Encoder.remove_masked_tokens = staticmethod(
    _annotate(Encoder.remove_masked_tokens, "prof/remove_masked_tokens")
)

# The online encoder and the (projection-only) target encoder share
# Encoder.forward; label them separately via grad mode (target runs no_grad).
_orig_encoder_forward = Encoder.forward


@functools.wraps(_orig_encoder_forward)
def _encoder_forward(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
    name = "prof/encoder" if torch.is_grad_enabled() else "prof/target_encoder"
    with record_function(name):
        return _orig_encoder_forward(self, *args, **kwargs)


Encoder.forward = _encoder_forward

# ---------------------------------------------------------------------------
# Per-rank all-reduce wait timing (every step, every rank).
# ---------------------------------------------------------------------------

_orig_all_reduce_grads = OlmoEarthTrainModule._all_reduce_grads


@functools.wraps(_orig_all_reduce_grads)
def _timed_all_reduce_grads(self):  # noqa: ANN001, ANN202
    with record_function("prof/grad_allreduce"):
        if not torch.cuda.is_available():
            return _orig_all_reduce_grads(self)
        # Drain this rank's own backward first, so the timed region is the
        # collective itself: transfer (~ms) + waiting for the slowest rank.
        torch.cuda.synchronize()
        start = time.perf_counter()
        _orig_all_reduce_grads(self)
        torch.cuda.synchronize()
        wait = torch.tensor(time.perf_counter() - start, device=self.device)
    self.trainer.record_metric("prof/allreduce_wait_s", wait, ReduceType.mean)
    self.trainer.record_metric("prof/allreduce_wait_s_max", wait, ReduceType.max)
    return None


OlmoEarthTrainModule._all_reduce_grads = _timed_all_reduce_grads


class AnnotatedProfilerCallback(ProfilerCallback):
    """ProfilerCallback that also logs a table sorted by inclusive GPU time.

    The stock tables sort by *self* time, where record_function ranges have ~0
    self time; the inclusive table is what shows the prof/* component split.
    Each prof/* range appears twice: the CPU-side row's GPU total is the kernel
    time launched inside it (forward only for model ranges), and the row with
    zero CPU time is its span on the GPU timeline (including idle gaps).
    """

    def _on_trace_ready(self, prof):  # noqa: ANN001, ANN202
        averages = self._profiler.key_averages()
        logger.info(
            "Profile by inclusive GPU time:\n"
            + averages.table(sort_by="device_time_total", row_limit=80)
        )
        rows = [e for e in averages if e.key.startswith("prof/")]
        summary = "\n".join(
            f"{e.key:28s} calls={e.count:5d} "
            f"gpu_total_ms={e.device_time_total / 1e3:10.1f} "
            f"cpu_total_ms={e.cpu_time_total / 1e3:10.1f}"
            for e in sorted(rows, key=lambda e: -e.device_time_total)
        )
        logger.info(f"PROF_SUMMARY over {self.active} steps (rank 0):\n{summary}")
        super()._on_trace_ready(prof)


def build_trainer_config(common: CommonComponents):
    """v1.3 trainer minus evals/checkpointing, plus annotated profiling."""
    trainer_config = _v1_3_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(PROFILE_STEPS)
    trainer_config.load_strategy = LoadStrategy.never
    # Disable rather than remove: olmo-core re-adds a default (async, every 250
    # steps) checkpointer when none is configured, and an async save on the final
    # step races with shutdown (ranks disagree on the final metrics reduction and
    # the job hangs after training).
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.add_callback(
        "profiler",
        AnnotatedProfilerCallback(
            skip_first=50,
            warmup=5,
            active=PROFILE_ACTIVE,
            enable_cuda_sync_events=True,
        ),
    )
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
