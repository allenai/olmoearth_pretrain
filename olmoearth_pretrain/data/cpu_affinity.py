"""Keep dataloader workers off CPU cores reserved for each training process.

Training is bound by the CPU time the training process spends issuing GPU work.
With many dataloader workers per rank, that time grows over a run as the workers
compete for the same cores (v1.3, 16 workers per rank: forward+backward CPU time
0.217 s around step 200, 0.266 s by step 1,000). Reserving a few physical cores
per rank that no worker may use cut the median step ~10%; confining the whole
training process to those cores instead hurt, because its communication threads
then competed with it.

:func:`rank_cpu_split` divides the node's allowed CPUs into one contiguous block of
physical cores per local rank (on the rank's own socket when the ranks divide
evenly across sockets), and splits each block into the rank's reserved cores and
its worker cores. Hyperthread siblings stay together. Linux only.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

SYSFS_CPU = Path("/sys/devices/system/cpu")

# A Beaker job assigned less than this fraction of the CPUs it can run on shares its node.
SHARED_NODE_FRACTION = 0.9

# The main thread's CPUs from before pin_main_thread, or None if it is not pinned.
_unpinned_cpus: set[int] | None = None


def physical_cores(
    allowed: set[int], sysfs_cpu: Path = SYSFS_CPU
) -> dict[int, list[list[int]]]:
    """Map socket -> physical cores, each a sorted list of its allowed logical CPUs."""
    cores: dict[tuple[int, int], list[int]] = defaultdict(list)
    for cpu in sorted(allowed):
        topo = sysfs_cpu / f"cpu{cpu}" / "topology"
        package = int((topo / "physical_package_id").read_text())
        core = int((topo / "core_id").read_text())
        cores[(package, core)].append(cpu)
    by_socket: dict[int, list[list[int]]] = defaultdict(list)
    for (package, _), cpus in sorted(cores.items()):
        by_socket[package].append(sorted(cpus))
    return dict(by_socket)


def _assigned_cpu_count() -> float | None:
    """Beaker's CPU count for this job, or None off Beaker or if it is unreadable."""
    try:
        return float(os.environ["BEAKER_ASSIGNED_CPU_COUNT"])
    except (KeyError, ValueError):
        return None


def rank_cpu_split(
    local_rank: int,
    local_world_size: int,
    reserved_cores: int,
    allowed: set[int] | None = None,
    sysfs_cpu: Path = SYSFS_CPU,
) -> tuple[set[int], set[int]] | None:
    """Return ``(reserved_cpus, worker_cpus)`` for ``local_rank``, or None.

    None when CPU affinity is unsupported or a rank's share of cores leaves no
    worker cores after reserving ``reserved_cores``.

    Also None when this Beaker job shares its node. Beaker gives a job a share of
    the node's CPUs (``BEAKER_ASSIGNED_CPU_COUNT``, 22.5 per GPU on jupiter), not
    CPUs of its own, so jobs on one node would reserve the same blocks.
    """
    if allowed is None:
        if not hasattr(os, "sched_getaffinity"):
            return None
        allowed = set(os.sched_getaffinity(0))
    assigned = _assigned_cpu_count()
    # A job that shares a jupiter node holds at most 7 of its 8 GPUs' CPUs; the margin
    # keeps a whole-node job split when Beaker rounds its count just under ours.
    if assigned is not None and assigned < SHARED_NODE_FRACTION * len(allowed):
        logger.warning(
            "Not reserving CPU cores: this Beaker job is assigned %s of the %d CPUs "
            "it can run on, so it shares the node",
            assigned,
            len(allowed),
        )
        return None
    sockets = physical_cores(allowed, sysfs_cpu)
    packages = sorted(sockets)
    if local_world_size % len(packages) == 0:
        ranks_per_socket = local_world_size // len(packages)
        cores = sockets[packages[local_rank // ranks_per_socket]]
        slot = local_rank % ranks_per_socket
    else:
        # Ranks do not divide across sockets: split the node's cores as one list.
        ranks_per_socket = local_world_size
        cores = [core for package in packages for core in sockets[package]]
        slot = local_rank
    per_rank = len(cores) // ranks_per_socket
    if per_rank <= reserved_cores:
        logger.warning(
            "Not reserving CPU cores: %d physical cores per rank, %d requested",
            per_rank,
            reserved_cores,
        )
        return None
    block = cores[slot * per_rank : (slot + 1) * per_rank]
    reserved = {cpu for core in block[:reserved_cores] for cpu in core}
    workers = {cpu for core in block[reserved_cores:] for cpu in core}
    return reserved, workers


def pin_main_thread(cpus: set[int]) -> None:
    """Pin only the main thread (the one issuing GPU work) to ``cpus``.

    Other threads keep their affinity. Threads the main thread starts afterwards
    inherit the pin, so call this once the long-lived helper threads exist.
    Processes inherit it too: start them inside :func:`main_thread_unpinned`.
    """
    global _unpinned_cpus
    # Called from the main thread.
    _unpinned_cpus = os.sched_getaffinity(0)  # type: ignore[attr-defined]
    native_id = threading.main_thread().native_id
    assert native_id is not None  # the main thread is always started
    os.sched_setaffinity(native_id, cpus)  # type: ignore[attr-defined]


@contextlib.contextmanager
def main_thread_unpinned() -> Iterator[None]:
    """Give the main thread back its CPUs from before :func:`pin_main_thread`.

    Threads and processes it starts in the block (eval DataLoader workers, probe
    thread pools, launcher subprocesses) can then use those CPUs instead of the
    reserved cores. Does nothing if the main thread is not pinned, or when called
    from another thread.
    """
    if (
        _unpinned_cpus is None
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return
    pinned = os.sched_getaffinity(0)  # type: ignore[attr-defined]
    os.sched_setaffinity(0, _unpinned_cpus)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        os.sched_setaffinity(0, pinned)  # type: ignore[attr-defined]
