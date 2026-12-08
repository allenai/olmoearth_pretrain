"""How busy is the GPU during a training step, and how much CPU work drives it?

Trains the compiled RC recipe with ``compile_model`` and ``compile_model_forward`` on
(whole-forward compile), and profiles two windows of real training steps with
``torch.profiler`` (CPU and CUDA activity):

1. ``whole``: steps ``GPUBUSY_WHOLE_START`` .. +``GPUBUSY_STEPS``, whole-forward
   compile, after recompiles have settled.
2. ``perblock``: the instance ``model_forward`` (the compiled function) is removed at
   ``GPUBUSY_SWITCH``, so training continues with today's per-block compile; after
   ``GPUBUSY_PERBLOCK_WARM`` steps of warm-up, the same number of steps is profiled.

For each window every rank logs a ``GPUBUSY`` line: wall time per step (device sync
at both ends, so it includes data loading, the optimizer and logging), GPU busy time
per step (the union of all CUDA kernel intervals in the window, so overlapping
streams count once), the busy fraction, CUDA memcpy/memset time, and per step the
number of ``aten::`` operator calls and kernel launches. Rank 0 also logs the top
CPU operators by self time and the top kernels by GPU time.

Built on the RC recipe like ``profile_whole_compile.py``; checkpointing and in-loop
evals are off.
"""

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from olmo_core.launch.beaker import BeakerEnvVar
from olmo_core.train.callbacks import Callback
from olmo_core.train.common import Duration, LoadStrategy
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components as _rc_build_common_components,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_train_module_config as _rc_build_train_module_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_trainer_config as _rc_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

ENV_DEFAULTS = {
    "GPUBUSY_WHOLE_START": "1800",
    "GPUBUSY_STEPS": "20",
    "GPUBUSY_SWITCH": "1850",
    "GPUBUSY_PERBLOCK_WARM": "150",
}
WHOLE_START = int(
    os.environ.get("GPUBUSY_WHOLE_START", ENV_DEFAULTS["GPUBUSY_WHOLE_START"])
)
N_STEPS = int(os.environ.get("GPUBUSY_STEPS", ENV_DEFAULTS["GPUBUSY_STEPS"]))
SWITCH = int(os.environ.get("GPUBUSY_SWITCH", ENV_DEFAULTS["GPUBUSY_SWITCH"]))
PERBLOCK_START = SWITCH + int(
    os.environ.get("GPUBUSY_PERBLOCK_WARM", ENV_DEFAULTS["GPUBUSY_PERBLOCK_WARM"])
)
TOTAL_STEPS = PERBLOCK_START + N_STEPS + 5
WANDB_PROJECT = "josiahs_v1_3_profile"

LAUNCH_NAMES = (
    "cudaLaunchKernel",
    "cudaLaunchKernelExC",
    "cuLaunchKernel",
    "cuLaunchKernelEx",
)


def _union_us(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of [start, end) intervals (microseconds)."""
    total = 0.0
    cur_s, cur_e = None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


@dataclass
class GpuBusyCallback(Callback):
    """Profile one window with whole-forward compile and one with per-block compile."""

    _prof: profile | None = None
    _t0: float = 0.0
    _window: str | None = None

    def _rank(self) -> int:
        return dist.get_rank() if dist.is_initialized() else 0

    def pre_step(self, batch) -> None:  # noqa: ANN001
        """Start a window before its first step."""
        step = self.step
        if step == SWITCH:
            module = self.trainer.train_module
            if "model_forward" in module.__dict__:
                del (
                    module.model_forward
                )  # back to the eager forward with compiled blocks
                logger.info("GPUBUSY switched to per-block compile at step %d", step)
        if step in (WHOLE_START, PERBLOCK_START):
            self._window = "whole" if step == WHOLE_START else "perblock"
            torch.cuda.synchronize()
            self._prof = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            )
            self._prof.start()
            self._t0 = time.perf_counter()

    def post_step(self) -> None:
        """Stop a window after its last step and log the summary."""
        if (
            self._prof is None
            or self.step
            != (WHOLE_START if self._window == "whole" else PERBLOCK_START)
            + N_STEPS
            - 1
        ):
            return
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - self._t0
        self._prof.stop()
        events = self._prof.events()
        kernels, memops = [], []
        n_aten = n_launch = 0
        for e in events:
            if e.device_type == DeviceType.CUDA:
                iv = (e.time_range.start, e.time_range.end)
                name = e.name.lower()
                (memops if ("memcpy" in name or "memset" in name) else kernels).append(
                    iv
                )
            else:
                if e.name.startswith("aten::"):
                    n_aten += 1
                elif e.name in LAUNCH_NAMES:
                    n_launch += 1
        busy_s = _union_us(kernels + memops) / 1e6
        kern_s = _union_us(kernels) / 1e6
        mem_s = _union_us(memops) / 1e6
        logger.info(
            "GPUBUSY window=%s rank=%d steps=%d wall_ms_per_step=%.1f "
            "gpu_busy_ms_per_step=%.1f busy_frac=%.3f kernel_ms_per_step=%.1f "
            "memcpy_memset_ms_per_step=%.1f aten_ops_per_step=%.0f "
            "kernel_launches_per_step=%.0f kernels_per_step=%.0f",
            self._window,
            self._rank(),
            N_STEPS,
            1e3 * wall_s / N_STEPS,
            1e3 * busy_s / N_STEPS,
            busy_s / wall_s,
            1e3 * kern_s / N_STEPS,
            1e3 * mem_s / N_STEPS,
            n_aten / N_STEPS,
            n_launch / N_STEPS,
            len(kernels) / N_STEPS,
        )
        if self._rank() == 0:
            avg = self._prof.key_averages()
            logger.info(
                "GPUBUSY_TOP_CPU window=%s\n%s",
                self._window,
                avg.table(sort_by="self_cpu_time_total", row_limit=25),
            )
            logger.info(
                "GPUBUSY_TOP_GPU window=%s\n%s",
                self._window,
                avg.table(sort_by="self_device_time_total", row_limit=25),
            )
        self._prof = None


def build_common_components(*args, **kwargs) -> CommonComponents:  # noqa: ANN002, ANN003
    """The RC components; forward the GPUBUSY_* settings to the job."""
    common = _rc_build_common_components(*args, **kwargs)
    if common.launch is not None:
        for name in ENV_DEFAULTS:
            if name in os.environ:
                common.launch.env_vars.append(
                    BeakerEnvVar(name=name, value=os.environ[name])
                )
    return common


def build_train_module_config(common: CommonComponents):  # noqa: ANN201
    """The RC train module with per-block and whole-forward compile on."""
    config = _rc_build_train_module_config(common)
    config.compile_model = True
    config.compile_model_forward = True
    return config


def build_trainer_config(common: CommonComponents):  # noqa: ANN201
    """The RC trainer minus evals/checkpointing, with the profiling callback."""
    trainer_config = _rc_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(TOTAL_STEPS)
    trainer_config.load_strategy = LoadStrategy.never
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.add_callback("gpu_busy", GpuBusyCallback())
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
