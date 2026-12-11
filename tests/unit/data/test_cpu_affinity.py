"""Tests for reserving CPU cores per rank away from dataloader workers."""

import os
import pickle
import threading
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import pytest

from olmoearth_pretrain.data import cpu_affinity
from olmoearth_pretrain.data import dataloader as dl_mod
from olmoearth_pretrain.data.cpu_affinity import physical_cores, rank_cpu_split
from olmoearth_pretrain.evals.classifier_probes import default_n_jobs
from olmoearth_pretrain.evals.metrics import EvalTaskResult
from olmoearth_pretrain.internal import loop_eval_launch
from olmoearth_pretrain.train.callbacks.evaluator_callback import (
    DownstreamEvaluatorCallback,
)


@pytest.fixture(autouse=True)
def _not_on_shared_beaker_node(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split as if not on Beaker, also when the tests run in a Beaker job."""
    monkeypatch.delenv("BEAKER_ASSIGNED_CPU_COUNT", raising=False)


def _fake_sysfs(root: Path, sockets: int, cores: int, threads: int) -> set[int]:
    """Linux-style numbering: logical CPU = thread * (sockets * cores) + socket * cores + core."""
    allowed = set()
    per_thread = sockets * cores
    for t in range(threads):
        for s in range(sockets):
            for c in range(cores):
                cpu = t * per_thread + s * cores + c
                topo = root / f"cpu{cpu}" / "topology"
                topo.mkdir(parents=True)
                (topo / "physical_package_id").write_text(f"{s}\n")
                (topo / "core_id").write_text(f"{c}\n")
                allowed.add(cpu)
    return allowed


def test_physical_cores_groups_hyperthreads(tmp_path: Path) -> None:
    """Hyperthread siblings form one core; cores are grouped per socket."""
    allowed = _fake_sysfs(tmp_path, sockets=2, cores=4, threads=2)
    sockets = physical_cores(allowed, tmp_path)
    assert sorted(sockets) == [0, 1]
    assert sockets[0][0] == [0, 8]
    assert sockets[1][3] == [7, 15]


def test_rank_cpu_split_disjoint_and_on_own_socket(tmp_path: Path) -> None:
    """Every rank gets disjoint CPUs on its own socket; reserved come first."""
    allowed = _fake_sysfs(tmp_path, sockets=2, cores=8, threads=2)
    seen: set[int] = set()
    for rank in range(4):
        split = rank_cpu_split(rank, 4, 1, allowed=allowed, sysfs_cpu=tmp_path)
        assert split is not None
        reserved, workers = split
        assert len(reserved) == 2 and len(workers) == 6  # 1 + 3 physical cores
        assert not reserved & workers
        assert not (reserved | workers) & seen
        seen |= reserved | workers
        socket = 0 if rank < 2 else 1
        assert all(((cpu % 16) // 8) == socket for cpu in reserved | workers)
    split = rank_cpu_split(0, 4, 1, allowed=allowed, sysfs_cpu=tmp_path)
    assert split is not None and split[0] == {0, 16}


def test_rank_cpu_split_none_when_too_few_cores(tmp_path: Path) -> None:
    """No split when reserving would leave a rank no worker cores."""
    allowed = _fake_sysfs(tmp_path, sockets=1, cores=4, threads=2)
    assert rank_cpu_split(0, 4, 1, allowed=allowed, sysfs_cpu=tmp_path) is None


def test_worker_init_fn_pickles_with_cpus() -> None:
    """The worker init must survive spawn pickling with its CPU set."""
    loader = object.__new__(dl_mod.OlmoEarthDataLoader)
    loader.reserved_cores_per_rank = 1
    loader.num_workers = 2
    loader._cpu_split = ({0, 16}, {1, 2, 17, 18})
    fn = pickle.loads(pickle.dumps(loader._worker_init_fn()))
    assert fn.keywords == {"cpus": (1, 2, 17, 18), "nice": 0}


def test_main_thread_pinned_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The main thread is pinned on the first batch only, across epochs."""
    calls = []
    monkeypatch.setattr(dl_mod, "pin_main_thread", lambda cpus: calls.append(cpus))
    loader = object.__new__(dl_mod.OlmoEarthDataLoader)
    loader.reserved_cores_per_rank = 1
    loader.num_workers = 2
    loader.pin_main_thread = True
    loader._main_thread_pinned = False
    loader._cpu_split = ({0, 16}, {1, 17})
    # Any iterable of batches will do here.
    first: list = [1, 2, 3]
    second: list = [4, 5]
    assert list(loader._maybe_pin_main_thread(first)) == first
    assert list(loader._maybe_pin_main_thread(second)) == second
    assert calls == [{0, 16}]


@pytest.fixture
def fake_affinity(monkeypatch: pytest.MonkeyPatch) -> dict[int, set[int]]:
    """Per-thread CPU masks in place of Linux's (macOS has no sched_*affinity)."""
    masks: dict[int, set[int]] = {threading.get_native_id(): set(range(180))}

    def get(pid: int) -> set[int]:
        return set(masks[pid or threading.get_native_id()])

    def set_(pid: int, cpus: Iterable[int]) -> None:
        masks[pid or threading.get_native_id()] = set(cpus)

    monkeypatch.setattr(os, "sched_getaffinity", get, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", set_, raising=False)
    monkeypatch.setattr(cpu_affinity, "_unpinned_cpus", None, raising=False)
    return masks


def test_in_loop_evals_and_eval_launches_run_unpinned(
    fake_affinity: dict[int, set[int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evals and eval-job launches run on the CPUs from before pin_main_thread."""
    reserved = {3, 4, 5, 99, 100, 101}
    cpu_affinity.pin_main_thread(reserved)
    seen: dict[str, int] = {}

    def val() -> EvalTaskResult:
        seen["eval_n_jobs"] = default_n_jobs()
        return EvalTaskResult(val_result=None, test_result=None)

    def launch(**kwargs: object) -> None:
        seen["launch_cpus"] = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]

    monkeypatch.setattr(loop_eval_launch, "launch_checkpoint_eval_job", launch)
    callback = object.__new__(DownstreamEvaluatorCallback)
    callback.trainer = SimpleNamespace(
        global_step=5000,
        save_folder="/runs/rc",
        record_metric=lambda *args, **kwargs: None,
        _iter_callbacks=lambda: iter(()),
    )
    callback.run_on_test = False
    callback.beaker_eval_module_path = "train.py"
    callback.beaker_eval_clusters = ["ai2/jupiter"]
    callback.beaker_eval_priority = "high"
    callback.beaker_eval_extra_overrides = None

    callback._perform_eval(SimpleNamespace(evaluation_name="task", val=val))  # type: ignore[arg-type]
    callback._launch_beaker_eval_job(5000, ["task"])

    assert seen == {"eval_n_jobs": 16, "launch_cpus": 180}
    assert os.sched_getaffinity(0) == reserved  # type: ignore[attr-defined]


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity") or len(os.sched_getaffinity(0)) < 2,  # type: ignore[attr-defined]
    reason="needs Linux CPU affinity and at least 2 CPUs",
)
def test_main_thread_unpinned_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """Threads started in main_thread_unpinned get the pre-pin CPUs; others the pin."""
    monkeypatch.setattr(cpu_affinity, "_unpinned_cpus", None, raising=False)
    allowed = os.sched_getaffinity(0)  # type: ignore[attr-defined]
    pinned = {min(allowed)}

    def thread_cpus() -> set[int]:
        seen: list[set[int]] = []
        thread = threading.Thread(target=lambda: seen.append(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
        thread.start()
        thread.join()
        return seen[0]

    try:
        cpu_affinity.pin_main_thread(pinned)
        with cpu_affinity.main_thread_unpinned():
            inside = thread_cpus()
        outside = thread_cpus()
        after = os.sched_getaffinity(0)  # type: ignore[attr-defined]
    finally:
        os.sched_setaffinity(0, allowed)  # type: ignore[attr-defined]
    assert (inside, outside, after) == (allowed, pinned, pinned)


def test_rank_cpu_split_skipped_on_shared_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Beaker job assigned fewer CPUs than it can run on shares its node."""
    # A jupiter node: 2 sockets x 48 cores, the first 3 of each socket kept for the
    # system, so 180 CPUs and 22.5 assigned per GPU.
    allowed = {
        cpu
        for cpu in _fake_sysfs(tmp_path, sockets=2, cores=48, threads=2)
        if cpu % 48 >= 3
    }
    monkeypatch.setenv("BEAKER_ASSIGNED_CPU_COUNT", "45")  # 2 of 8 GPUs
    assert rank_cpu_split(0, 2, 3, allowed=allowed, sysfs_cpu=tmp_path) is None
    monkeypatch.setenv("BEAKER_ASSIGNED_CPU_COUNT", "157.5")  # 7 of 8 GPUs
    assert rank_cpu_split(0, 7, 3, allowed=allowed, sysfs_cpu=tmp_path) is None
    # All 8 GPUs: the whole node, also when the count is rounded down or unreadable.
    for assigned in ("180", "179", "not a number"):
        monkeypatch.setenv("BEAKER_ASSIGNED_CPU_COUNT", assigned)
        split = rank_cpu_split(0, 8, 3, allowed=allowed, sysfs_cpu=tmp_path)
        assert split is not None and split[0] == {3, 4, 5, 99, 100, 101}


def test_cpu_split_resolved_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loader resolves its split once, so a None result logs its reason once."""
    calls = []
    monkeypatch.setattr(dl_mod, "rank_cpu_split", lambda *args: calls.append(args))
    loader = object.__new__(dl_mod.OlmoEarthDataLoader)
    loader.reserved_cores_per_rank = 3
    loader.num_workers = 2
    loader._cpu_split = None
    loader._cpu_split_resolved = False
    assert loader._resolve_cpu_split() is None
    assert loader._resolve_cpu_split() is None
    assert len(calls) == 1
