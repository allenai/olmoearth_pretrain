"""The encoder budget with shared_batch_shapes and with persistent workers."""

from pathlib import Path

import numpy as np

from olmoearth_pretrain.data.dataloader import (
    OlmoEarthDataLoader,
    _IterableDatasetWrapper,
)

from .test_encoder_budget import _build


def _rank_shapes(dl: OlmoEarthDataLoader, n: int) -> list[tuple]:
    """(patch_size, hw, t, location-query patch size, e) per instance, without the index."""
    dl.reshuffle()
    return [
        item[1:]
        for item in _IterableDatasetWrapper(dl)._get_batch_item_params_iterator(
            np.arange(n), dl.patch_sizes, dl.sampled_hw_p_list, rank_batch_size=1
        )
    ]


def _loader(tmp_path: Path, h5_dir: Path, rank: int, sync: bool) -> OlmoEarthDataLoader:
    return _build(
        tmp_path / f"r{rank}_{sync}",
        h5_dir,
        encoder_token_budget=128,
        min_encoder_tokens=10,
        max_num_visible=4,
        dp_world_size=2,
        dp_rank=rank,
        shared_batch_shapes=sync,
    )


def test_shared_shapes_include_visible_count(
    tmp_path: Path, setup_h5py_dir: Path
) -> None:
    """Ranks match (visible count included) when shared, differ otherwise; rank 0 is unchanged."""
    synced = [
        _rank_shapes(_loader(tmp_path, setup_h5py_dir, r, True), 200) for r in (0, 1)
    ]
    unsynced = [
        _rank_shapes(_loader(tmp_path, setup_h5py_dir, r, False), 200) for r in (0, 1)
    ]
    assert synced[0] == synced[1]
    assert unsynced[0] != unsynced[1]
    assert synced[0] == unsynced[0]


def _epoch_shapes(
    tmp_path: Path, h5_dir: Path, persistent: bool, num_epochs: int
) -> tuple[list[list[tuple]], list[list[int]]]:
    """Per epoch: each batch's (patch size, S2 shape, location-query patch size), and worker PIDs."""
    dl = _build(
        tmp_path / f"persistent_{persistent}",
        h5_dir,
        encoder_token_budget=128,
        min_encoder_tokens=10,
        max_num_visible=4,
        global_batch_size=8,
        num_workers=2,
        persistent_workers=persistent,
    )
    shapes: list[list[tuple]] = []
    pids: list[list[int]] = []
    for epoch in range(1, num_epochs + 1):
        dl.reshuffle(epoch)
        shapes.append(
            [(ps, tuple(sample.sentinel2_l2a.shape), lq) for ps, sample, lq in dl]
        )
        iterator = getattr(dl._persistent_loader, "_iterator", None)
        pids.append(
            sorted(w.pid for w in iterator._workers) if iterator is not None else []
        )
        dl.reset()
    dl._persistent_loader = None  # stop the workers now, not at garbage collection
    return shapes, pids


def test_persistent_workers_keep_encoder_budget_shapes(
    tmp_path: Path, setup_h5py_dir_100_samples: Path
) -> None:
    """Reused workers pass the visible count on and draw each epoch's shapes like fresh ones."""
    fresh, _ = _epoch_shapes(tmp_path, setup_h5py_dir_100_samples, False, 3)
    reused, pids = _epoch_shapes(tmp_path, setup_h5py_dir_100_samples, True, 3)
    assert len(pids[0]) == 2 and all(p == pids[0] for p in pids)
    assert [len(e) for e in reused] == [12] * 3
    assert reused == fresh
    assert reused[0] != reused[1] != reused[2]
