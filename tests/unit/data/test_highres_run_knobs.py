"""Loader knobs of the highres runs (scripts/official/v1_3/highres).

* a sub-dataset's ``patch_sizes`` replace the loader's patch sizes for its batches;
* ``sampling_group_fractions`` set each sampling group's share of an epoch's batches
  (split by size within a group), keeping the unweighted epoch length;
* both work with run C's encoder-budget shape sampler (one visible count per rank
  batch, the same shapes on every rank);
* ``fine_factor_choices`` draw a fine factor per highres rank batch (same on every
  rank), with the fine grid bounded by ``max_fine_grid``.
"""

import functools
from pathlib import Path

import numpy as np
import pytest

from olmoearth_pretrain.data.collate import collate_double_masked_batched
from olmoearth_pretrain.data.concat import OlmoEarthConcatDataset
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataloader import (
    OlmoEarthDataLoader,
    _IterableDatasetWrapper,
)
from olmoearth_pretrain.data.dataset import OlmoEarthDataset
from olmoearth_pretrain.train.masking import MaskingConfig

S2 = Modality.SENTINEL2_L2A.name
HR = Modality.HIGHRES.name
HR_NIR = Modality.HIGHRES_NIR.name


class _SizedDataset(OlmoEarthDataset):
    """A dataset with only a length and the per-dataset batching settings."""

    def __init__(
        self,
        length: int,
        tile_size: int | None,
        absent: list[str] | None,
        patch_sizes: list[int] | None = None,
        sampling_group: str | None = None,
    ) -> None:
        self.length = length
        self.tile_size = tile_size
        self.absent_modalities = absent or []
        self.patch_sizes = patch_sizes
        self.sampling_group = sampling_group
        self.training_modalities = [S2, HR, HR_NIR]

    def __len__(self) -> int:
        return self.length


def _loader(
    tmp_path: Path,
    *,
    highres_patch_sizes: list[int] | None = None,
    fractions: dict[str, float] | None = None,
    sizes: tuple[int, int, int] = (10, 7, 5),
    global_batch_size: int = 2,
    encoder_budget: bool = False,
    dp_rank: int = 0,
    **loader_kwargs: object,
) -> OlmoEarthDataLoader:
    datasets = [
        _SizedDataset(sizes[0], None, [HR, HR_NIR], sampling_group="osm"),
        _SizedDataset(sizes[1], 64, None, highres_patch_sizes, "highres"),
        _SizedDataset(sizes[2], 32, None, highres_patch_sizes, "highres"),
    ]
    concat = OlmoEarthConcatDataset(datasets)
    concat.training_modalities = datasets[0].training_modalities
    masking = MaskingConfig(strategy_config={"type": "random"}).build()
    kwargs = {}
    if encoder_budget:
        kwargs = dict(
            encoder_token_budget=512,
            min_encoder_tokens=38,
            max_num_visible=4,
            encoder_budget_half_t=True,
            sync_shapes_across_ranks=True,
        )
    return OlmoEarthDataLoader(
        dataset=concat,
        work_dir=tmp_path,
        global_batch_size=global_batch_size,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=list(range(1, 17)) + [18, 20],
        token_budget=5120,
        tile_size=128,
        batch_per_sub_dataset=True,
        sampling_group_fractions=fractions,
        seed=0,
        dp_world_size=2 if encoder_budget else 1,
        dp_rank=dp_rank,
        collator=functools.partial(
            collate_double_masked_batched, transform=None, masking_strategy=masking
        ),
        masking_strategy=masking,
        **kwargs,  # type: ignore[arg-type]
        **loader_kwargs,  # type: ignore[arg-type]
    )


def _params(loader: OlmoEarthDataLoader, rank_batch_size: int) -> list[tuple]:
    loader._epoch = 1  # type: ignore[attr-defined]
    indices = loader._build_global_indices()
    wrapper = _IterableDatasetWrapper(loader)
    return list(
        wrapper._get_batch_item_params_iterator(
            indices,
            list(loader.patch_sizes),
            loader.sampled_hw_p_list,
            rank_batch_size,
        )
    )


def test_group_patch_sizes(tmp_path: Path) -> None:
    """Highres-set batches use patch sizes 1-2 only; set-A batches use 1..8."""
    loader = _loader(tmp_path, highres_patch_sizes=[1, 2], sizes=(400, 300, 200))
    seen: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
    for idx, patch_size, hw_p, *_ in _params(loader, 2):
        group = loader._group_of(int(idx))
        seen[group].add(patch_size)
        assert hw_p * patch_size <= loader._group_tile_sizes[group]
    assert seen[0] == set(range(1, 9))
    assert seen[1] == seen[2] == {1, 2}


def test_group_patch_sizes_need_batch_per_sub_dataset(tmp_path: Path) -> None:
    """Sub-datasets with different patch sizes cannot share batches."""
    datasets = [
        _SizedDataset(4, 64, None, [1, 2]),
        _SizedDataset(4, 64, None, None),
    ]
    concat = OlmoEarthConcatDataset(datasets)
    concat.training_modalities = datasets[0].training_modalities
    masking = MaskingConfig(strategy_config={"type": "random"}).build()
    loader = OlmoEarthDataLoader(
        dataset=concat,
        work_dir=tmp_path,
        global_batch_size=2,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1, 2],
        tile_size=64,
        collator=functools.partial(
            collate_double_masked_batched, transform=None, masking_strategy=masking
        ),
        masking_strategy=masking,
    )
    with pytest.raises(ValueError, match="patch_sizes"):
        loader._init_sub_dataset_groups()


def test_sampling_group_fractions(tmp_path: Path) -> None:
    """2/3 of the batches from the highres group, split 300:200 inside it."""
    loader = _loader(
        tmp_path,
        fractions={"osm": 1 / 3, "highres": 2 / 3},
        sizes=(1000, 300, 200),
        global_batch_size=10,
    )
    # Unweighted epoch length: 100 + 30 + 20 batches.
    assert loader.total_unique_batches == 150
    assert loader._group_num_batches == [50, 60, 40]
    loader._epoch = 1  # type: ignore[attr-defined]
    indices = loader._build_global_indices()
    assert len(indices) == 150 * 10
    batches = indices.reshape(-1, 10)
    groups = np.searchsorted(loader._group_ends, batches, side="right")
    assert (groups == groups[:, :1]).all()
    assert np.bincount(groups[:, 0]).tolist() == [50, 60, 40]
    # Over-drawn groups repeat their samples evenly (two passes of 300 and 200), the
    # under-drawn one uses distinct samples.
    for g, (start, end) in enumerate([(0, 1000), (1000, 1300), (1300, 1500)]):
        counts = np.bincount(batches[groups[:, 0] == g].ravel() - start)
        assert counts.max() <= (1 if g == 0 else 2)
        if g:
            assert len(counts) == end - start and counts.min() == 2
    # Deterministic for a seed and epoch.
    assert np.array_equal(indices, loader._build_global_indices())


def test_sampling_group_fractions_need_every_group(tmp_path: Path) -> None:
    """A sub-dataset whose sampling group has no fraction is an error."""
    loader = _loader(tmp_path, fractions={"osm": 1.0})
    with pytest.raises(ValueError, match="sampling groups"):
        _ = loader.total_unique_batches


def test_encoder_budget_shapes_with_groups(tmp_path: Path) -> None:
    """Run C's sampler with per-group tiles/patch sizes; both ranks draw the same shapes."""
    per_rank = [
        _params(
            _loader(
                tmp_path / str(rank),
                highres_patch_sizes=[1, 2],
                sizes=(400, 300, 200),
                global_batch_size=8,
                encoder_budget=True,
                dp_rank=rank,
            ),
            4,
        )
        for rank in (0, 1)
    ]
    loader = _loader(
        tmp_path / "check",
        highres_patch_sizes=[1, 2],
        sizes=(400, 300, 200),
        global_batch_size=8,
        encoder_budget=True,
    )
    for p0, p1 in zip(*per_rank, strict=True):
        # (idx, patch_size, hw_p, t, location_query_patch_size, num_visible, num_kept, fine_factor)
        assert p0[1:] == p1[1:]
    for idx, patch_size, hw_p, t, _, num_visible, _, _ in per_rank[0]:
        group = loader._group_of(int(idx))
        assert hw_p * patch_size <= loader._group_tile_sizes[group]
        if group:
            assert patch_size in (1, 2)
        assert 1 <= num_visible <= 4
        assert num_visible * hw_p**2 * t <= 2 * 512


def test_fine_factor_draws(tmp_path: Path) -> None:
    """Highres rank batches draw m with the given odds; set A and too-large grids use 1."""
    kwargs = dict(
        sizes=(4000, 3000, 2000),
        global_batch_size=8,
        encoder_budget=True,
        fine_factor_choices=[1, 2, 3, 4],
        fine_factor_probs=[0.2, 0.4, 0.2, 0.2],
        max_fine_grid=40,
    )
    per_rank = [
        _params(_loader(tmp_path / str(rank), dp_rank=rank, **kwargs), 4)  # type: ignore[arg-type]
        for rank in (0, 1)
    ]
    for p0, p1 in zip(*per_rank, strict=True):
        assert p0[1:] == p1[1:]
    loader = _loader(tmp_path / "check", **kwargs)  # type: ignore[arg-type]
    drawn: list[int] = []
    for k, (idx, _patch_size, hw_p, *_rest, fine) in enumerate(per_rank[0]):
        if loader._group_of(int(idx)) == 0:
            assert fine == 1
            continue
        assert fine in (1, 2, 3, 4) and hw_p * fine <= 40
        if k % 4 == 0:
            drawn.append(fine)
    # One value per rank batch.
    params = per_rank[0]
    for start in range(0, len(params) - 3, 4):
        assert len({p[-1] for p in params[start : start + 4]}) == 1
    share = np.bincount(drawn, minlength=5)[1:] / len(drawn)
    assert np.allclose(share, [0.2, 0.4, 0.2, 0.2], atol=0.06), share


def test_fine_factor_validation(tmp_path: Path) -> None:
    """Probabilities must match the choices."""
    with pytest.raises(ValueError, match="fine_factor_probs"):
        _loader(tmp_path, fine_factor_choices=[1, 2], fine_factor_probs=[1.0])
    with pytest.raises(ValueError, match="fine_factor_probs"):
        _loader(tmp_path, fine_factor_probs=[1.0])
