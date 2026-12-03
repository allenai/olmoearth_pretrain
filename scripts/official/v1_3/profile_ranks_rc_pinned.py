"""``profile_ranks_rc.py`` with each rank's process and dataloader workers pinned to CPUs.

Tests whether the cross-rank spread in step time comes from CPU contention between a
rank's training process and the dataloader workers (16 per rank on a shared node).

At import, each training process reads the CPU topology from sysfs, groups its
allowed logical CPUs into physical cores per socket, gives each local rank a
contiguous block of physical cores on socket ``local_rank // ranks_per_socket``, and
splits the block: the first ``MAIN_CORES`` physical cores (with their hyperthread
siblings) for the training process, the rest for that rank's workers. Every thread of
the training process is pinned (``sched_setaffinity`` on a TID only moves one
thread), torch's intra-op threads are capped to the main CPUs, and workers pin
themselves in their ``worker_init_fn``. Linux only; elsewhere nothing is pinned.
The chosen CPU sets are logged as ``CPU_PINNING`` lines.
"""

import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_ranks_rc  # noqa: E402  (applies the per-rank timing instrumentation)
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
from olmoearth_pretrain.internal.experiment import main  # noqa: E402

logger = logging.getLogger(__name__)

MAIN_CORES = 3
RANKS_PER_NODE = 8


def _physical_cores(allowed: set[int]) -> dict[int, list[list[int]]]:
    """Map socket -> physical cores, each a sorted list of its allowed logical CPUs."""
    cores: dict[tuple[int, int], list[int]] = defaultdict(list)
    for cpu in sorted(allowed):
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = int((topo / "physical_package_id").read_text())
        core = int((topo / "core_id").read_text())
        cores[(package, core)].append(cpu)
    by_socket: dict[int, list[list[int]]] = defaultdict(list)
    for (package, _), cpus in sorted(cores.items()):
        by_socket[package].append(sorted(cpus))
    return by_socket


def _cpu_sets(local_rank: int) -> tuple[set[int], set[int]] | None:
    if not hasattr(os, "sched_setaffinity"):
        return None
    sockets = _physical_cores(set(os.sched_getaffinity(0)))
    packages = sorted(sockets)
    ranks_per_socket = max(1, RANKS_PER_NODE // len(packages))
    package = packages[min(local_rank // ranks_per_socket, len(packages) - 1)]
    cores = sockets[package]
    per_rank = len(cores) // ranks_per_socket
    slot = local_rank % ranks_per_socket
    block = cores[slot * per_rank : (slot + 1) * per_rank]
    main_cpus = {cpu for core in block[:MAIN_CORES] for cpu in core}
    worker_cpus = {cpu for core in block[MAIN_CORES:] for cpu in core}
    return main_cpus, worker_cpus


def _pin_process(cpus: set[int]) -> None:
    for tid in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(tid), cpus)
        except OSError:
            pass  # a thread that already exited


LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
CPU_SETS = (
    _cpu_sets(LOCAL_RANK)
    if "LOCAL_RANK" in os.environ and __name__ == "__main__"
    else None
)

_orig_worker_init = dl_mod._worker_ignore_sigterm


#: Worker CPUs, computed once in the training process before it pins itself and passed
#: to the spawned workers through the environment. A worker must not recompute them:
#: it inherits the training process's (already pinned) affinity, so its own view of
#: the allowed CPUs is only the training process's few cores.
WORKER_CPUS_ENV = "OE_PROFILE_WORKER_CPUS"


def _pinned_worker_init(worker_id: int) -> None:
    _orig_worker_init(worker_id)
    cpus = os.environ.get(WORKER_CPUS_ENV)
    if cpus:
        os.sched_setaffinity(0, {int(c) for c in cpus.split(",")})


dl_mod._worker_ignore_sigterm = _pinned_worker_init

if CPU_SETS is not None and __name__ == "__main__":
    os.environ[WORKER_CPUS_ENV] = ",".join(str(c) for c in sorted(CPU_SETS[1]))
    _pin_process(CPU_SETS[0])
    torch.set_num_threads(len(CPU_SETS[0]))
    # Logging is not configured yet at import time.
    print(
        f"CPU_PINNING local_rank={LOCAL_RANK} main={sorted(CPU_SETS[0])} "
        f"workers={sorted(CPU_SETS[1])}",
        flush=True,
    )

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
