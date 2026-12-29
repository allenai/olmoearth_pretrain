"""Tests for block_oversampled_indices (sub-dataset oversampling without in-batch repeats)."""

import numpy as np

from olmoearth_pretrain.data.dataloader import (
    block_oversampled_indices,
    block_oversampled_num_batches,
)


def _check(sizes: list[int], factors: list[int], gbs: int, seed: int = 0) -> np.ndarray:
    idx = block_oversampled_indices(sizes, factors, gbs, np.random.default_rng(seed))
    assert len(idx) == block_oversampled_num_batches(sizes, factors, gbs) * gbs
    for b in range(0, len(idx), gbs):
        batch = idx[b : b + gbs]
        assert len(np.unique(batch)) == len(batch), "instance repeated within a batch"
    return idx


def test_counts_follow_factors() -> None:
    """Each sub-dataset appears about factor times; per-index counts never exceed the factor."""
    sizes, factors, gbs = [1000, 700, 300], [1, 3, 3], 64
    idx = _check(sizes, factors, gbs)
    off = np.cumsum([0] + sizes)
    counts = [((idx >= off[j]) & (idx < off[j + 1])).sum() for j in range(3)]
    expected = [n * f for n, f in zip(sizes, factors)]
    # only the per-block remainders (< gbs each) are cropped
    for c, e in zip(counts, expected):
        assert e - 3 * gbs <= c <= e
    per_index = np.bincount(idx, minlength=sum(sizes))
    assert per_index[: sizes[0]].max() <= 1 and per_index[sizes[0] :].max() <= 3


def test_no_repeats_across_seeds_and_shapes() -> None:
    """No batch repeats an instance, for several seeds and size/factor mixes."""
    for seed in range(5):
        _check([284707 // 100, 70000 // 100, 3000 // 100], [1, 3, 3], 512 // 8, seed)
        _check([50, 40], [2, 5], 16, seed)


def test_deterministic() -> None:
    """Same seed, same order."""
    a = block_oversampled_indices([100, 50], [1, 3], 8, np.random.default_rng(1))
    b = block_oversampled_indices([100, 50], [1, 3], 8, np.random.default_rng(1))
    assert np.array_equal(a, b)
