"""Step-time benchmark of the v1.3 RC pix512 recipe for the reserved-cores option.

``rc_ld1_pixtgt_offset_pix512.py`` unchanged (whole-model compile, reserved cores +
pinned main thread by default) except: a fixed number of steps, no in-loop evals, no
checkpoints, a separate W&B project, and a per-step timing callback. Each rank
writes ``<save_folder>/bench/rank<r>.jsonl`` with, per step: data wait, step wall
time, and the main thread's CPU time over the step; every 50 steps local rank 0 also
records the container's cgroup cpu.stat (throttling) and the load average, and each
rank its main thread's context switches.

Arms are CLI overrides on the dataloader, e.g. ``--data_loader.reserved_cores_per_rank=3``,
``--data_loader.num_workers=8``, ``--data_loader.worker_nice=19``.
"""

import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from base import build_dataset_config, build_visualize_config  # noqa: E402
from olmo_core.distributed.utils import get_local_rank, get_rank  # noqa: E402
from olmo_core.train.callbacks import Callback  # noqa: E402
from olmo_core.train.common import Duration  # noqa: E402
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components,
    build_dataloader_config,
    build_model_config,
    build_train_module_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_trainer_config as _base_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

BENCH_STEPS = 3001
SNAPSHOT_EVERY = 50


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _ctx_switches(tid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    text = _read(f"/proc/self/task/{tid}/status") or ""
    for line in text.splitlines():
        if line.startswith(("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches")):
            k, v = line.split(":")
            out[k.strip()] = int(v)
    return out


@dataclass
class StepTimerCallback(Callback):
    """Per-step timings and CPU-contention snapshots to a per-rank jsonl."""

    out_dir: str = ""

    def pre_train(self) -> None:
        """Open the per-rank file and record the CPU setup."""
        self._t_load = 0.0
        self._load = 0.0
        os.makedirs(self.out_dir, exist_ok=True)
        self._f = open(os.path.join(self.out_dir, f"rank{get_rank()}.jsonl"), "w")
        self._tid = threading.get_native_id()
        self._write(
            {
                "event": "start",
                "affinity": sorted(os.sched_getaffinity(0)),
                "cpu_max": _read("/sys/fs/cgroup/cpu.max"),
                "nproc": os.cpu_count(),
                "beaker_cpus": os.environ.get("BEAKER_ASSIGNED_CPU_COUNT"),
                "host": os.environ.get("BEAKER_NODE_HOSTNAME"),
            }
        )

    def _write(self, rec: dict) -> None:
        assert self._f is not None
        rec["t"] = time.time()
        self._f.write(json.dumps(rec) + "\n")

    def pre_load_batch(self) -> None:
        """Start of the data wait."""
        self._t_load = time.perf_counter()

    def pre_step(self, batch) -> None:  # type: ignore[no-untyped-def]
        """Batch arrived; the step starts."""
        self._t_step = time.perf_counter()
        self._cpu_step = time.thread_time()
        self._load = self._t_step - self._t_load

    def post_step(self) -> None:
        """Step done: write its timings."""
        now = time.perf_counter()
        rec = {
            "step": self.step,
            "load": self._load,
            "step_wall": now - self._t_step,
            "step_cpu": time.thread_time() - self._cpu_step,
            "total": now - self._t_load,
        }
        if self.step % SNAPSHOT_EVERY == 0:
            rec["ctx"] = _ctx_switches(self._tid)
            rec["main_affinity"] = len(os.sched_getaffinity(self._tid))
            if get_local_rank() == 0:
                rec["cpu_stat"] = _read("/sys/fs/cgroup/cpu.stat")
                rec["loadavg"] = _read("/proc/loadavg")
        self._write(rec)
        if self.step % SNAPSHOT_EVERY == 0:
            assert self._f is not None
            self._f.flush()

    def close(self) -> None:
        """Close the file."""
        if getattr(self, "_f", None) is not None:
            self._f.close()
            self._f = None


def build_trainer_config(common: CommonComponents):
    """RC pix512 trainer for a short timing run: no evals, no checkpoints."""
    config = _base_build_trainer_config(common)
    config.max_duration = Duration.steps(BENCH_STEPS)
    config.callbacks.pop("downstream_evaluator")
    config.callbacks["checkpointer"].enabled = False
    config.callbacks["wandb"].project = "2026_12_11_reserved_cores_bench"
    config.callbacks["step_timer"] = StepTimerCallback(
        out_dir=os.path.join(common.save_folder, "bench")
    )
    return config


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
