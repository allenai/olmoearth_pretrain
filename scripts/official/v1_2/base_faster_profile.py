"""Short profiled run of ``base_faster.py`` to attribute in-step GPU time.

Identical to the production ``base_faster`` step except:

* ``max_duration`` is ``PROFILE_STEPS`` (default 500) and nothing is saved or
  loaded (no checkpointer, ``LoadStrategy.never``);
* in-loop evals are removed;
* olmo-core's ``ProfilerCallback`` traces steps ~56-61 on rank 0, with CUDA
  sync events recorded; and
* the hot spots under suspicion are wrapped in ``torch.profiler.record_function``
  ranges (``prof/rope``, ``prof/sdpa``, ``prof/encoder``, ``prof/decoder``,
  ``prof/target_encoder``, ``prof/loss_patch_disc``, ``prof/loss_infonce``,
  ``prof/grad_allreduce``, ``prof/optim_step``) so the logged tables split GPU
  time by component instead of by raw aten op. The annotations add a few us of
  CPU time per call and do not change any computation.

Read the "Profile by ... GPU time" tables in the rank-0 Beaker log; the full
chrome trace is persisted under ``<save_folder>/profiler``.
"""

import functools
import logging
import os

import torch
from base import (
    build_common_components,
    build_dataloader_config,
    build_dataset_config,
    build_visualize_config,
)
from base_faster import (
    build_model_config,
    build_train_module_config,
)
from base_faster import build_trainer_config as _faster_build_trainer_config
from olmo_core.train.callbacks import ProfilerCallback
from olmo_core.train.common import Duration, LoadStrategy
from torch.profiler import record_function

import olmoearth_pretrain.nn.attention as attention_mod
from olmoearth_pretrain.internal.experiment import CommonComponents, main
from olmoearth_pretrain.nn.flexi_vit import Encoder, Predictor
from olmoearth_pretrain.train.loss import (
    InfoNCELoss,
    ModalityPatchDiscriminationMaskedNegativesVec,
)
from olmoearth_pretrain.train.train_module.train_module import OlmoEarthTrainModule

logger = logging.getLogger(__name__)

PROFILE_STEPS = int(os.environ.get("PROFILE_STEPS", "500"))
WANDB_PROJECT = "josiahs_v1_2_smoke"

# ---------------------------------------------------------------------------
# record_function annotations (no numerical change).
# ---------------------------------------------------------------------------


def _annotate(fn, name):  # noqa: ANN001, ANN202
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        with record_function(name):
            return fn(*args, **kwargs)

    return wrapper


# attention.py imported the RoPE function by name, so patch that binding.
attention_mod.apply_3d_mixed_rope = _annotate(
    attention_mod.apply_3d_mixed_rope, "prof/rope"
)
attention_mod.Attention.sdpa = _annotate(attention_mod.Attention.sdpa, "prof/sdpa")
Predictor.forward = _annotate(Predictor.forward, "prof/decoder")
ModalityPatchDiscriminationMaskedNegativesVec.compute = _annotate(
    ModalityPatchDiscriminationMaskedNegativesVec.compute, "prof/loss_patch_disc"
)
InfoNCELoss.compute = _annotate(InfoNCELoss.compute, "prof/loss_infonce")
OlmoEarthTrainModule._all_reduce_grads = _annotate(
    OlmoEarthTrainModule._all_reduce_grads, "prof/grad_allreduce"
)
OlmoEarthTrainModule.optim_step = _annotate(
    OlmoEarthTrainModule.optim_step, "prof/optim_step"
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


class AnnotatedProfilerCallback(ProfilerCallback):
    """ProfilerCallback that also logs a table sorted by inclusive GPU time.

    The stock tables sort by *self* time, where record_function ranges have ~0
    self time; the inclusive table is what shows the prof/* component split.
    """

    def _on_trace_ready(self, prof):  # noqa: ANN001, ANN202
        averages = self._profiler.key_averages()
        logger.info(
            "Profile by inclusive GPU time:\n"
            + averages.table(sort_by="device_time_total", row_limit=60)
        )
        rows = [e for e in averages if e.key.startswith("prof/")]
        summary = "\n".join(
            f"{e.key:28s} calls={e.count:5d} "
            f"gpu_total_ms={e.device_time_total / 1e3:10.1f} "
            f"cpu_total_ms={e.cpu_time_total / 1e3:10.1f}"
            for e in sorted(rows, key=lambda e: -e.device_time_total)
        )
        logger.info(
            f"PROF_SUMMARY over {self.active} steps (rank 0):\n{summary}"
        )
        super()._on_trace_ready(prof)


def build_trainer_config(common: CommonComponents):
    """base_faster trainer minus evals/checkpointing, plus annotated profiling."""
    trainer_config = _faster_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(PROFILE_STEPS)
    trainer_config.load_strategy = LoadStrategy.never
    # Disable rather than remove: olmo-core re-adds a default (async, every 250
    # steps) checkpointer when none is configured, and an async save on the final
    # step races with shutdown and hangs the job after training.
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.add_callback(
        "profiler",
        AnnotatedProfilerCallback(
            skip_first=50,
            warmup=5,
            active=5,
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
