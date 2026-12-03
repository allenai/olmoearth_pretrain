"""Tests for reserving CPU cores per rank away from dataloader workers."""

import pickle
from pathlib import Path

import pytest

from olmoearth_pretrain.data import dataloader as dl_mod
from olmoearth_pretrain.data.cpu_affinity import physical_cores, rank_cpu_split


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
    assert rank_cpu_split(0, 4, 1, allowed=allowed, sysfs_cpu=tmp_path)[0] == {0, 16}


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
    assert fn.keywords == {"cpus": (1, 2, 17, 18)}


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
    assert list(loader._maybe_pin_main_thread([1, 2, 3])) == [1, 2, 3]
    assert list(loader._maybe_pin_main_thread([4, 5])) == [4, 5]
    assert calls == [{0, 16}]
