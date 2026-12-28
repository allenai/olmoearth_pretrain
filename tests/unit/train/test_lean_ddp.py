"""Data-parallel lean training, on the CPU.

- The loader: every rank plans the step for all ranks and keeps its slice, so the ranks
  together read the single-GPU batch.
- The node-local copy: one copy per node, made by local rank 0 and read by the others.
- The time budget: rank 0's progress and stop/save decisions reach every rank.
- The gradient all-reduce: an in-place mean that keeps every ``p.grad`` tensor.
"""

import os
import socket
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from olmoearth_pretrain.data import lean_loader
from olmoearth_pretrain.data.lean_loader import (
    CompactSource,
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train import time_budget
from olmoearth_pretrain.train.time_budget import TimeBudgetCallback
from olmoearth_pretrain.train.train_module.lean_latent_mim import (
    LeanLatentMIMTrainModule,
)
from olmoearth_pretrain.train.train_module.train_module import OlmoEarthTrainModule
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
)
from tests.unit.train.test_lean_local_cache import CHUNK_MIB, assert_copy_matches_set
from tests.unit.train.test_lean_startup import (
    BUCKETS,
    GOLDEN,
    NUM_SAMPLES,
    batch_digests,
    build_loader,
)

# ------------------------------------------------------------------ loader


def rank_loader(
    source: CompactSource, rank: int, world: int, batch: int = 6
) -> LeanDataLoader:
    """build_loader's loader as data-parallel rank ``rank`` of ``world``."""
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=BUCKETS,
        num_io_threads=2,
        prefetch_batches=2,
    )
    with (
        patch.object(lean_loader, "get_world_size", return_value=world),
        patch.object(lean_loader, "get_rank", return_value=rank),
    ):
        return config.build(source)


def source_of(compact_dir: Path) -> CompactSource:  # noqa: F811
    """A pread source of the fixture set (no local copy)."""
    return CompactSourceConfig(
        compact_dir=str(compact_dir),
        training_modalities=MODALITIES,
        num_samples=NUM_SAMPLES,
    ).build()


def epoch_batches(loader: LeanDataLoader) -> list[Any]:
    """The raw batches of epoch 1."""
    loader.reshuffle(1)
    loader.batches_processed = 0
    return [batch.data for batch in loader]


def test_one_rank_is_the_single_gpu_loader(compact_dir: Path) -> None:  # noqa: F811
    """World size 1 through the data-parallel code: the golden batches."""
    assert batch_digests(rank_loader(source_of(compact_dir), 0, 1)) == GOLDEN


def test_two_ranks_split_the_single_gpu_batch(compact_dir: Path) -> None:  # noqa: F811
    """Rank 0's rows then rank 1's are the single-GPU batch (full-batch buckets)."""
    source = source_of(compact_dir)
    single = epoch_batches(build_loader(source))
    ranks = [epoch_batches(rank_loader(source, r, 2)) for r in (0, 1)]
    assert len(single) == len(ranks[0]) == len(ranks[1])
    checked = 0
    for one, a, b in zip(single, *ranks):
        assert one.bucket_index == a.bucket_index == b.bucket_index
        bucket = BUCKETS[one.bucket_index]
        if bucket.batch_size is not None:
            # 3 samples per step over all ranks: 2 per rank (rounded up).
            assert a.batch_size == b.batch_size == 2
            continue
        assert a.batch_size == b.batch_size == one.batch_size // 2
        np.testing.assert_array_equal(np.concatenate([a.rows, b.rows]), one.rows)
        ta, tb, t1 = a.tensors(), b.tensors(), one.tensors()
        assert ta.keys() == t1.keys()
        for key in t1:
            assert torch.equal(torch.cat([ta[key], tb[key]]), t1[key]), key
        checked += 1
    assert checked > 0


def test_batch_must_split_over_ranks(compact_dir: Path) -> None:  # noqa: F811
    """A global batch of 6 does not split over 4 ranks."""
    with pytest.raises(ValueError, match="must divide global_batch_size"):
        rank_loader(source_of(compact_dir), 0, 4)


# ------------------------------------------------------------------ shared local copy


def shared_source(
    compact_dir: Path,  # noqa: F811
    cache_dir: Path,
    local_rank: int,
    monkeypatch: pytest.MonkeyPatch,
    threads: int = 3,
) -> CompactSource:
    """A pread source with a node-shared local copy, as local rank ``local_rank`` of 2."""
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "test-run")
    source = CompactSourceConfig(
        compact_dir=str(compact_dir),
        training_modalities=MODALITIES,
        num_samples=NUM_SAMPLES,
        local_cache_dir=str(cache_dir),
        local_cache_threads=threads,
        local_cache_chunk_mib=CHUNK_MIB,
    ).build()
    source.prepare()
    return source


def test_followers_read_the_leaders_copy(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One copy on the node: the follower copies nothing and reads the leader's."""
    cache = tmp_path / "cache"
    leader = shared_source(compact_dir, cache, 0, monkeypatch)
    follower = shared_source(compact_dir, cache, 1, monkeypatch)
    try:
        assert leader._local is not None and follower._local is not None
        assert leader._local.leader and not follower._local.leader
        # Batches while copying, then once both report the copy complete.
        assert batch_digests(build_loader(follower)) == GOLDEN
        assert leader.wait_local_cache(timeout=60)
        assert follower.wait_local_cache(timeout=60)
        copy = follower._local
        assert copy.fraction == 1.0 and not copy.errors
        assert all(f.write_fd < 0 for f in copy.files.values())
        assert_copy_matches_set(follower)
        # One named copy (not one per process): manifest, data and status files.
        (folder,) = os.listdir(cache)
        names = set(os.listdir(cache / folder))
        assert "manifest.json" in names
        assert {f"{m}.npy" for m in copy.files} <= names
        assert {f"{m}.status" for m in copy.files} <= names
        set_reads = copy.set_reads
        assert batch_digests(build_loader(follower)) == GOLDEN
        assert copy.set_reads == set_reads and copy.local_reads > 0
    finally:
        follower.close()
        leader.close()


def test_follower_drops_a_file_the_leader_dropped(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file the leader dropped (its failed byte set) is read from the set by all."""
    cache = tmp_path / "cache"
    leader = shared_source(compact_dir, cache, 0, monkeypatch)
    try:
        assert leader.wait_local_cache(timeout=60)
        lcopy = leader._local
        assert lcopy is not None
        lcopy.fail(lcopy.files["sentinel2_l2a"], "test drop")
        follower = shared_source(compact_dir, cache, 1, monkeypatch)
        try:
            assert follower._local_thread is not None
            follower._local_thread.join(30)
            fcopy = follower._local
            assert fcopy is not None
            assert fcopy.files["sentinel2_l2a"].failed
            assert not fcopy.complete and fcopy.fraction < 1.0
            assert batch_digests(build_loader(follower)) == GOLDEN
        finally:
            follower.close()
    finally:
        leader.close()


def test_follower_without_a_leader_reads_the_set(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No leader publishes a copy: after the wait, the follower reads the set."""
    monkeypatch.setattr(lean_loader, "_FOLLOWER_WAIT_S", 0.2)
    follower = shared_source(compact_dir, tmp_path / "cache", 1, monkeypatch)
    try:
        assert follower._local_thread is not None
        follower._local_thread.join(30)
        copy = follower._local
        assert copy is not None
        assert all(f.skipped for f in copy.files.values())
        assert copy.fraction == 0.0
        assert batch_digests(build_loader(follower)) == GOLDEN
    finally:
        follower.close()


# ------------------------------------------------------------------ two gloo ranks


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_ranks(fn: Any, *args: Any) -> None:
    port = _free_port()
    mp.spawn(fn, args=(port, *args), nprocs=2, join=True)


def _init(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2)


def _budget_worker(rank: int, port: int, out_dir: str) -> None:
    """Each rank's clock runs differently; rank 0's progress and stop must win."""
    _init(rank, port)
    try:
        clock = {"now": 1000.0}
        time_budget.time.time = lambda: clock["now"]  # type: ignore[assignment]
        os.environ["FR_TEST_JOB_START"] = "1000"
        callback = TimeBudgetCallback(
            budget_s=1100.0, reserve_s=100.0, job_start_env="FR_TEST_JOB_START"
        )
        trainer = MagicMock(global_step=1, hard_stop=None)
        callback.trainer = trainer
        callback.pre_train()
        records = []
        # Rank 1's clock is 60 s ahead: alone it would stop one step early.
        for step, now in enumerate([1000.0, 1300.0, 1600.0, 1950.0, 2010.0], 1):
            trainer.global_step = step
            clock["now"] = now + (60.0 if rank == 1 else 0.0)
            callback.post_step()
            stop = trainer.hard_stop
            records.append(
                (
                    round(time_budget.time_budget_progress(), 9),
                    None if stop is None else str(stop),
                )
            )
        Path(out_dir, f"rank{rank}.txt").write_text(repr(records))
    finally:
        dist.destroy_process_group()


def test_time_budget_ranks_follow_rank_0(tmp_path: Path) -> None:
    """Both ranks record rank 0's progress and stop at rank 0's deadline step."""
    _run_ranks(_budget_worker, str(tmp_path))
    r0 = (tmp_path / "rank0.txt").read_text()
    r1 = (tmp_path / "rank1.txt").read_text()
    assert r0 == r1
    records = eval(r0)  # noqa: S307 (our own repr)
    assert [p for p, _ in records] == pytest.approx([0.0, 0.3, 0.6, 0.95, 1.01])
    # Only the last step (rank 0's 2010 s, past the 2000 s deadline) stops.
    assert [s is not None for _, s in records] == [False, False, False, False, True]


class _FakeModule:
    """Just what LeanLatentMIMTrainModule._all_reduce_grads reads."""

    _all_reduce_grads = LeanLatentMIMTrainModule._all_reduce_grads  # type: ignore[misc]
    _dp_world_size = LeanLatentMIMTrainModule._dp_world_size  # type: ignore[misc]

    def __init__(self, params: list[torch.nn.Parameter]) -> None:
        self._params = params
        self._dp_flat: dict[torch.dtype, torch.Tensor] = {}
        self.dp_process_group = None


def _grad_worker(rank: int, port: int, out_dir: str) -> None:
    _init(rank, port)
    try:
        params = [
            torch.nn.Parameter(torch.zeros(3, 4)),
            torch.nn.Parameter(torch.zeros(5)),
            torch.nn.Parameter(torch.zeros(2), requires_grad=False),
        ]
        for i, p in enumerate(params[:2]):
            p.grad = torch.full_like(p, float(rank + 1) * (i + 1))
        before = [p.grad for p in params[:2]]
        ptrs = [g.data_ptr() for g in before]
        module = _FakeModule(params)
        for _ in range(2):  # the second call reuses the flat buffer
            module._all_reduce_grads()  # type: ignore[misc]
        ok = all(p.grad is g for p, g in zip(params[:2], before))
        ok &= [p.grad.data_ptr() for p in params[:2]] == ptrs
        # (1 + 2) / 2 = 1.5 on the first call's values, then unchanged (same on both).
        ok &= torch.equal(params[0].grad, torch.full((3, 4), 1.5))
        ok &= torch.equal(params[1].grad, torch.full((5,), 3.0))
        ok &= params[2].grad is None
        Path(out_dir, f"rank{rank}.txt").write_text(str(bool(ok)))
    finally:
        dist.destroy_process_group()


def test_all_reduce_grads_in_place(tmp_path: Path) -> None:
    """Mean over 2 gloo ranks, every p.grad the same tensor (frozen params skipped)."""
    _run_ranks(_grad_worker, str(tmp_path))
    assert (tmp_path / "rank0.txt").read_text() == "True"
    assert (tmp_path / "rank1.txt").read_text() == "True"


class _FakeResync:
    """Just what _resync_replicas reads."""

    _resync_replicas = LeanLatentMIMTrainModule._resync_replicas  # type: ignore[misc]
    _broadcast_params = OlmoEarthTrainModule._broadcast_params  # type: ignore[misc]

    def __init__(
        self, model: torch.nn.Module, optimizer: torch.optim.Optimizer
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.dp_process_group = None


def _resync_worker(rank: int, port: int, out_dir: str) -> None:
    _init(rank, port)
    try:
        torch.manual_seed(rank)  # different weights and optimizer state per rank
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.LayerNorm(3))
        opt = torch.optim.AdamW(model.parameters(), lr=0.1)
        model(torch.randn(2, 4)).square().sum().backward()
        opt.step()
        ptrs = [p.data_ptr() for p in model.parameters()]
        _FakeResync(model, opt)._resync_replicas()  # type: ignore[misc]
        flat = torch.cat(
            [p.detach().reshape(-1) for p in model.parameters()]
            + [
                v.reshape(-1)
                for st in opt.state.values()
                for k, v in st.items()
                if k != "step"
            ]
        )
        ref = flat.clone()
        dist.broadcast(ref, src=0)
        ok = torch.equal(flat, ref) and ptrs == [
            p.data_ptr() for p in model.parameters()
        ]
        Path(out_dir, f"rank{rank}.txt").write_text(str(bool(ok)))
    finally:
        dist.destroy_process_group()


def test_resync_copies_rank_0_in_place(tmp_path: Path) -> None:
    """After the resync every rank holds rank 0's weights and optimizer state."""
    _run_ranks(_resync_worker, str(tmp_path))
    assert (tmp_path / "rank0.txt").read_text() == "True"
    assert (tmp_path / "rank1.txt").read_text() == "True"
