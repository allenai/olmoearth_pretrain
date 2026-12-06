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
