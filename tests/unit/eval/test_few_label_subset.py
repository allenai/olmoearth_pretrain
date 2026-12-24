"""Few-label train subsets and the cycling epoch sampler (evaluator_callback)."""

import numpy as np
import torch

from olmoearth_pretrain.train.callbacks.evaluator_callback import (
    CyclingPermutationSampler,
    few_label_subset,
)


def test_few_label_subset_groups_nested_and_deterministic() -> None:
    """Whole groups, nested across fractions, independent of anything but the seed."""
    keep = np.arange(16 * 100)
    a5 = few_label_subset(keep, 0.05, seed=0, group_size=16)
    a20 = few_label_subset(keep, 0.2, seed=0, group_size=16)
    assert len(a5) == 5 * 16 and len(a20) == 20 * 16
    assert set(a5) <= set(a20)
    assert np.array_equal(a5, few_label_subset(keep, 0.05, seed=0, group_size=16))
    assert not np.array_equal(a5, few_label_subset(keep, 0.05, seed=1, group_size=16))
    groups, counts = np.unique(a5 // 16, return_counts=True)
    assert (counts == 16).all()
    assert np.array_equal(few_label_subset(keep, 1.0, seed=3, group_size=16), keep)


def test_few_label_subset_respects_keep() -> None:
    """Only kept indices are drawn from."""
    keep = np.array([1, 3, 5, 7, 9, 11])
    sub = few_label_subset(keep, 0.5, seed=0)
    assert len(sub) == 3 and set(sub) <= set(keep)


def test_cycling_sampler_covers_each_index_evenly() -> None:
    """num_samples indices from consecutive permutations."""
    s = CyclingPermutationSampler(5, 12, torch.Generator().manual_seed(0))
    idx = list(iter(s))
    assert len(idx) == len(s) == 12
    assert sorted(idx[:5]) == list(range(5)) and sorted(idx[5:10]) == list(range(5))


def test_few_label_subset_count() -> None:
    """Absolute N groups: nested across N, capped at the number of groups."""
    keep = np.arange(500)
    a100 = few_label_subset(keep, None, seed=3, count=100)
    a10 = few_label_subset(keep, None, seed=3, count=10)
    assert len(a100) == 100 and len(a10) == 10 and set(a10) <= set(a100)
    assert np.array_equal(a10, few_label_subset(keep, None, seed=3, count=10))
    assert not np.array_equal(a10, few_label_subset(keep, None, seed=4, count=10))
    assert len(few_label_subset(keep, None, seed=0, count=10_000)) == 500
    g = few_label_subset(np.arange(16 * 50), None, seed=0, group_size=16, count=3)
    assert len(g) == 48 and len(np.unique(g // 16)) == 3


def _labels(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, 4, size=(40, 8, 8)).astype(np.int16)
    lab[rng.random(lab.shape) < 0.5] = -1  # half unlabeled
    lab[lab == 3] = np.where(rng.random((lab == 3).sum()) < 0.9, -1, 3)  # rare class 3
    return lab


def test_draw_label_pixels_per_class_and_total() -> None:
    """Class-stratified draw: per-class caps, total with water-filling, determinism."""
    from olmoearth_pretrain.train.callbacks.evaluator_callback import draw_label_pixels

    lab = _labels()
    n3 = int((lab == 3).sum())
    keep = draw_label_pixels(lab, per_class=20, seed=1)
    kept = np.concatenate([lab[r].reshape(-1)[p] for r, p in keep.items()])
    cls, cnt = np.unique(kept, return_counts=True)
    assert cls.tolist() == [0, 1, 2, 3]
    assert cnt.tolist() == [20, 20, 20, min(20, n3)]
    assert (kept >= 0).all()
    # nested across budgets (same seed), deterministic, seed-dependent
    keep10 = draw_label_pixels(lab, per_class=10, seed=1)
    for r, p in keep10.items():
        assert set(p) <= set(keep[r])
    again = draw_label_pixels(lab, per_class=20, seed=1)
    assert keep.keys() == again.keys() and all(
        np.array_equal(keep[r], again[r]) for r in keep
    )
    other = draw_label_pixels(lab, per_class=20, seed=2)
    assert any(r not in other or not np.array_equal(keep[r], other[r]) for r in keep)
    # total: exactly N pixels when available, rare class gives all it has
    tot = draw_label_pixels(lab, total=101, seed=0)
    kept = np.concatenate([lab[r].reshape(-1)[p] for r, p in tot.items()])
    assert len(kept) == 101
    cls, cnt = np.unique(kept, return_counts=True)
    d = dict(zip(cls.tolist(), cnt.tolist()))
    if n3 < 25:
        assert d[3] == n3
    assert max(d[c] for c in (0, 1, 2)) - min(d[c] for c in (0, 1, 2)) <= 1


def test_packed_dataset_label_keep(tmp_path) -> None:
    """PackedEvalDataset masks every label pixel outside label_keep to -1."""
    import json

    from olmoearth_pretrain.evals.datasets.packed import (
        PACK_FORMAT_VERSION,
        PackedEvalDataset,
    )

    lab = _labels()[:5]
    np.save(tmp_path / "label.npy", lab)
    np.save(tmp_path / "timestamps.npy", np.ones((5, 2, 3), dtype=np.int32))
    np.save(tmp_path / "t.npy", np.full((5, 1), 2, dtype=np.int16))
    meta = {
        "version": PACK_FORMAT_VERSION,
        "n": 5,
        "names": ["timestamps"],
        "fields": {
            "timestamps": {"orig_dtype": "int64", "t_axis": 0},
            "label": {"orig_dtype": "int64", "t_axis": None},
        },
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    from olmoearth_pretrain.train.callbacks.evaluator_callback import draw_label_pixels

    drawn = draw_label_pixels(lab, per_class=3, seed=0)
    ds = PackedEvalDataset(str(tmp_path), indices=sorted(drawn), label_keep=drawn)
    for j, i in enumerate(sorted(drawn)):
        _, y = ds[j]
        y = y.numpy().reshape(-1)
        assert (y >= 0).sum() == len(drawn[i])
        assert np.array_equal(y[drawn[i]], lab[i].reshape(-1)[drawn[i]])
