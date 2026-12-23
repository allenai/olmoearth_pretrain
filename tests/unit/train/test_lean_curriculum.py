"""Tests of the lean bucket curricula and per-bucket batch sizes (CPU)."""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.lean_loader import LeanDataLoader, LeanDataLoaderConfig
from olmoearth_pretrain.train import time_budget
from olmoearth_pretrain.train.lean.buckets import (
    BUCKET_PRESETS,
    LeanBucket,
    cap_location_queries,
)
from olmoearth_pretrain.train.lean.curriculum import (
    CURRICULA,
    BucketCurriculum,
    Mixture,
    get_curriculum,
    is_eval_geometry,
    is_eval_like,
    patch_size_group,
)
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
)

V13 = BUCKET_PRESETS["v13_like"]
# Buckets that fit the fixture's 8 px crops, one or more per patch-size group.
SMALL = [
    LeanBucket(1, 4, 6, 1, weight=2.0),
    LeanBucket(2, 2, 12, 1),
    LeanBucket(2, 4, 3, 2, weight=0.5),
    LeanBucket(3, 2, 12, 3),
    LeanBucket(4, 2, 12, 4),
    LeanBucket(8, 1, 12, 8, weight=3.0),
]


def make_loader(
    compact_dir: Path,  # noqa: F811
    buckets: list[LeanBucket],
    batch: int = 4,
    seed: int = 3,
    curriculum: str | None = None,
    curriculum_steps: int | None = None,
    progress_fn: Any = None,
) -> LeanDataLoader:
    """A lean loader over the fixture set, optionally with a curriculum."""
    from olmoearth_pretrain.data.lean_loader import CompactSourceConfig

    source = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=seed,
        masking_config=masking_config(),
        buckets=buckets,
        num_io_threads=2,
        prefetch_batches=2,
        curriculum=curriculum,
        curriculum_steps=curriculum_steps,
    )
    loader = config.build(source)
    if progress_fn is not None:
        loader.progress_fn = progress_fn
    loader.reshuffle(1)
    return loader


def shares(buckets: list[LeanBucket], probs: np.ndarray, key: Any) -> dict[Any, float]:
    """Sum of the probabilities per ``key(bucket)``."""
    out: dict[Any, float] = {}
    for b, p in zip(buckets, probs):
        out[key(b)] = out.get(key(b), 0.0) + float(p)
    return out


def base_probs(buckets: list[LeanBucket]) -> np.ndarray:
    """The fixed-weight probabilities."""
    w = np.array([b.weight for b in buckets])
    return w / w.sum()


# ------------------------------------------------------------------ schedules


def test_coarse_to_fine_shares_at_0_half_1() -> None:
    """Group shares are the knots' at 0 and 1, their mean at 0.5; base weights within."""
    schedule = CURRICULA["coarse_to_fine"].bind(V13)
    expected = {
        0.0: {"fine": 0.05, "mid": 0.10, "coarse": 0.85},
        0.5: {"fine": 0.325, "mid": 0.125, "coarse": 0.55},
        1.0: {"fine": 0.60, "mid": 0.15, "coarse": 0.25},
    }
    base = base_probs(V13)
    for progress, want in expected.items():
        probs = schedule.probs(progress)
        assert probs.sum() == pytest.approx(1.0)
        got = shares(V13, probs, patch_size_group)
        assert got == pytest.approx(want)
        # Within a group, in proportion to the bucket weights.
        for group in want:
            index = [i for i, b in enumerate(V13) if patch_size_group(b) == group]
            np.testing.assert_allclose(
                probs[index] / probs[index].sum(), base[index] / base[index].sum()
            )
    # Held outside [0, 1].
    np.testing.assert_allclose(schedule.probs(-0.5), schedule.probs(0.0))
    np.testing.assert_allclose(schedule.probs(1.7), schedule.probs(1.0))


def test_fine_late_is_base_until_0_7_then_fine_and_full_year() -> None:
    """fine_late: the base mixture to 0.7, ramp to 0.8, then half the steps at ps 1-2."""
    schedule = CURRICULA["fine_late"].bind(V13)
    base = base_probs(V13)
    for progress in (0.0, 0.5, 0.7):
        np.testing.assert_allclose(schedule.probs(progress), base)
    end = schedule.probs(1.0)
    np.testing.assert_allclose(schedule.probs(0.8), end)
    fine = lambda b: b.patch_size <= 2  # noqa: E731
    assert shares(V13, end, fine)[True] == pytest.approx(0.5)
    # 12-timestep buckets weighted 3x within each group.
    t12 = V13.index(LeanBucket(1, 4, 12, 1, 0.52))
    t4 = V13.index(LeanBucket(1, 10, 4, 1, 0.48))
    assert end[t12] / end[t4] == pytest.approx(3 * 0.52 / 0.48)
    full_year = lambda b: b.timesteps == 12  # noqa: E731
    assert shares(V13, end, full_year)[True] > shares(V13, base, full_year)[True] + 0.1
    # Linear between the knots.
    np.testing.assert_allclose(schedule.probs(0.75), 0.5 * (base + end))


def test_eval_late_end_shares() -> None:
    """eval_late at 1: 25% eval geometry, 35% other eval-like, 40% the rest."""
    for preset in ("v13_like", "v13_like_eval"):
        buckets = BUCKET_PRESETS[preset]
        schedule = CURRICULA["eval_late"].bind(buckets)
        np.testing.assert_allclose(schedule.probs(0.5), base_probs(buckets))
        end = schedule.probs(1.0)
        geometry = shares(buckets, end, is_eval_geometry)[True]
        assert geometry == pytest.approx(0.25)
        assert shares(buckets, end, is_eval_like)[True] == pytest.approx(0.6)
    # v13_like_eval: the 16x16 px ps1/ps2 buckets carry part of the geometry share.
    buckets = BUCKET_PRESETS["v13_like_eval"]
    end = CURRICULA["eval_late"].bind(buckets).probs(1.0)
    small_batch = [i for i, b in enumerate(buckets) if b.batch_size is not None]
    assert len(small_batch) == 2
    assert all(0.03 < end[i] < 0.1 for i in small_batch)


def test_every_curriculum_on_every_preset() -> None:
    """Valid distributions at any progress on every preset; ps shares move as named."""
    for buckets in BUCKET_PRESETS.values():
        for curriculum in CURRICULA.values():
            schedule = curriculum.bind(buckets)
            for progress in np.linspace(-0.1, 1.1, 25):
                probs = schedule.probs(float(progress))
                assert (probs >= 0).all()
                assert probs.sum() == pytest.approx(1.0)


def test_groups_missing_from_the_list_are_renormalized() -> None:
    """A list without ps 3 buckets: the other groups share the steps in ratio."""
    buckets = [b for b in SMALL if b.patch_size != 3]
    probs = CURRICULA["coarse_to_fine"].bind(buckets).probs(0.0)
    got = shares(buckets, probs, patch_size_group)
    assert got == pytest.approx({"fine": 0.05 / 0.9, "coarse": 0.85 / 0.9})


def test_mixture_and_curriculum_checks() -> None:
    """Unknown groups, bad knots and unknown names are errors."""
    with pytest.raises(ValueError, match="no share"):
        Mixture(group=patch_size_group, shares={"fine": 1.0}).probs(V13)
    with pytest.raises(ValueError, match="increase"):
        BucketCurriculum("bad", ((0.5, Mixture()), (0.5, Mixture())))
    with pytest.raises(ValueError, match="unknown curriculum"):
        get_curriculum("coarse_to_finest")
    assert get_curriculum(None) is None
    assert get_curriculum("none") is None
    assert get_curriculum("") is None


# ------------------------------------------------------------------ loader


def legacy_buckets(loader: LeanDataLoader, steps: int) -> list[int]:
    """The bucket sequence of the fixed-weight draw (as before curricula existed)."""
    return [
        int(loader.step_rng(s).choice(len(loader.buckets), p=loader.bucket_probs))
        for s in range(steps)
    ]


def test_default_loader_draws_as_before(
    compact_dir: Path,  # noqa: F811
) -> None:
    """No curriculum: the same buckets and rows as the fixed-weight draw."""
    loader = make_loader(compact_dir, SMALL)
    assert loader.schedule is None
    it = iter(loader)
    batches = [next(it) for _ in range(6)]
    it.close()
    assert [b.data.bucket_index for b in batches] == legacy_buckets(loader, 6)
    assert loader._perm is not None
    stored = loader.dataset.sample_indices
    assert stored is not None
    for step, batch in enumerate(batches):
        np.testing.assert_array_equal(
            batch.data.rows, stored[loader._perm[step * 4 : (step + 1) * 4]]
        )
        assert batch.data.curriculum_progress is None


def test_curriculum_at_base_mixture_gives_identical_batches(
    compact_dir: Path,  # noqa: F811
) -> None:
    """fine_late before 0.7 has the base probabilities: bit-identical batches."""
    plain = make_loader(compact_dir, SMALL)
    curric = make_loader(
        compact_dir, SMALL, curriculum="fine_late", progress_fn=lambda: 0.3
    )
    a, b = iter(plain), iter(curric)
    for _ in range(5):
        x, y = next(a), next(b)
        assert x.data.bucket_index == y.data.bucket_index
        assert y.data.curriculum_progress == pytest.approx(0.3)
        for key, value in x.data.tensors().items():
            assert torch.equal(value, y.data.tensors()[key]), key
    a.close()
    b.close()


def test_curriculum_draws_are_seed_deterministic(
    compact_dir: Path,  # noqa: F811
) -> None:
    """Same seed and progress: same buckets; another seed: another sequence."""

    def sequence(seed: int, **kwargs: Any) -> list[int]:
        loader = make_loader(compact_dir, SMALL, seed=seed, **kwargs)
        return [loader.draw_bucket(s, loader.step_rng(s))[0] for s in range(200)]

    steps = {"curriculum": "coarse_to_fine", "curriculum_steps": 100}
    assert sequence(3, **steps) == sequence(3, **steps)
    assert sequence(3, **steps) != sequence(4, **steps)
    timed = {"curriculum": "coarse_to_fine", "progress_fn": lambda: 0.6}
    assert sequence(3, **timed) == sequence(3, **timed)


def test_step_progress_counts_global_steps(
    compact_dir: Path,  # noqa: F811
) -> None:
    """curriculum_steps: progress = (epoch offset + step) / N, capped at 1."""
    loader = make_loader(
        compact_dir, SMALL, curriculum="coarse_to_fine", curriculum_steps=40
    )
    per_epoch = loader.total_batches
    assert loader.progress(0) == 0.0
    assert loader.progress(5) == pytest.approx(5 / 40)
    loader.reshuffle(2)
    assert loader.progress(5) == pytest.approx((per_epoch + 5) / 40)
    loader.reshuffle(100)
    assert loader.progress(0) == 1.0


def test_time_progress_reads_the_time_budget(
    compact_dir: Path,  # noqa: F811
) -> None:
    """Default progress: TimeBudgetCallback's published wall-clock progress."""
    loader = make_loader(compact_dir, SMALL, curriculum="coarse_to_fine")
    try:
        time_budget._STATE["progress"] = 0.42
        assert loader.progress(7) == pytest.approx(0.42)
        _, progress = loader.draw_bucket(7, loader.step_rng(7))
        assert progress == pytest.approx(0.42)
    finally:
        time_budget._reset_state()


def test_draw_frequencies_follow_the_schedule(
    compact_dir: Path,  # noqa: F811
) -> None:
    """Empirical patch-size-group shares of many draws match the schedule's."""
    for progress in (0.0, 1.0):
        loader = make_loader(
            compact_dir,
            SMALL,
            curriculum="coarse_to_fine",
            progress_fn=lambda p=progress: p,
        )
        draws = [loader.draw_bucket(s, loader.step_rng(s))[0] for s in range(4000)]
        counts = np.bincount(draws, minlength=len(SMALL)) / len(draws)
        assert loader.schedule is not None
        want = shares(SMALL, loader.schedule.probs(progress), patch_size_group)
        got = shares(SMALL, counts, patch_size_group)
        for group, share in want.items():
            assert got[group] == pytest.approx(share, abs=0.025)


# ------------------------------------------------------------------ per-bucket batch


def test_bucket_batch_size_rows_and_mock(
    compact_dir: Path,  # noqa: F811
) -> None:
    """A bucket's batch_size: its first rows of the step's slot; mock batch matches."""
    buckets = [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 3, 1, batch_size=2)]
    loader = make_loader(compact_dir, buckets, batch=4)
    assert loader.get_mock_batch(1).data.batch_size == 2
    assert loader.get_mock_batch(0).data.batch_size == 4
    assert loader._perm is not None
    stored = loader.dataset.sample_indices
    assert stored is not None
    for step in range(10):
        batch = loader._make_batch(step)
        size = 2 if batch.data.bucket_index == 1 else 4
        assert batch.data.batch_size == size
        for tensor in batch.data.tensors().values():
            assert tensor.shape[0] == size
        np.testing.assert_array_equal(
            batch.data.rows,
            stored[loader._perm[step * 4 : step * 4 + size]],
        )
    with pytest.raises(ValueError, match="global batch"):
        make_loader(compact_dir, [LeanBucket(2, 2, 4, 1, batch_size=8)], batch=4)
    assert str(buckets[1]) == "ps1_g4_t3_q1_b2"


def test_query_cap_keeps_batch_sizes_apart() -> None:
    """cap_location_queries merges equal shapes only with equal batch sizes."""
    buckets = [
        LeanBucket(4, 4, 12, 1, weight=1.0),
        LeanBucket(4, 4, 12, 4, weight=1.0),
        LeanBucket(4, 4, 12, 1, weight=0.5, batch_size=8),
    ]
    capped = cap_location_queries(buckets, 16)
    assert [(str(b), b.weight) for b in capped] == [
        ("ps4_g4_t12_q4", 2.0),
        ("ps4_g4_t12_q4_b8", 0.5),
    ]


def test_v13_like_eval_preset() -> None:
    """v13_like plus the 16x16 px ps 1 and ps 2 eval geometries at reduced batches."""
    base, extended = BUCKET_PRESETS["v13_like"], BUCKET_PRESETS["v13_like_eval"]
    assert [str(b) for b in extended[: len(base)]] == [str(b) for b in base]
    extra = extended[len(base) :]
    assert [str(b) for b in extra] == ["ps1_g16_t12_q1_b8", "ps2_g8_t12_q1_b32"]
    assert all(is_eval_geometry(b) for b in extra)
    assert extended[0] is not base[0]  # copies: the presets do not share objects


def batch_of(loader: LeanDataLoader, index: int) -> Any:
    """The first real batch the loader draws for bucket ``index``."""
    for step in range(loader.total_batches):
        batch = loader._make_batch(step)
        if batch.data.bucket_index == index:
            return batch
    raise AssertionError(f"bucket {index} never drawn")


def test_train_module_steps_mixed_batch_sizes(
    compact_dir: Path,  # noqa: F811
    restore_matmul_precision: None,
) -> None:
    """Eager CPU steps alternate a full and a reduced-batch bucket on shared gradients."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("lean_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    buckets = [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 3, 1, batch_size=2)]
    loader = make_loader(compact_dir, buckets, batch=4)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    grads = None
    for index in (0, 1, 0, 1):
        out = module.run_lean_step(batch_of(loader, index))
        assert torch.isfinite(out).all()
        assert module._grad_params is not None
        current = [p.grad for p in module._grad_params]
        if grads is None:
            grads = current
        assert all(a is b for a, b in zip(grads, current))
        module.optim_step()
    assert module._states[1].inputs["col0"].shape[0] == 2
    assert module._states[0].inputs["col0"].shape[0] == 4


@pytest.fixture
def restore_matmul_precision() -> Any:
    """Undo the float32 matmul precision the recipe imports set."""
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize(
    ("preset", "geometry_share"),
    [("eval_ps124", (0.05, 0.11)), ("eval_ps124_heavy", (0.22, 0.28))],
)
def test_eval_ps124_presets(preset: str, geometry_share: tuple[float, float]) -> None:
    """Only ps 1/2/4, v13_like's shapes for them, eval geometries at the given share."""
    buckets = BUCKET_PRESETS[preset]
    probs = base_probs(buckets)
    assert {b.patch_size for b in buckets} == {1, 2, 4}
    names = {str(b) for b in buckets}
    # Every v13_like shape at these patch sizes is kept (grids, timesteps, queries).
    assert {str(b) for b in V13 if b.patch_size in (1, 2, 4)} <= names
    # Eval geometries: ps4 at the full batch, ps1 at 8/step, ps2 at 32/step.
    geometry = [b for b in buckets if is_eval_geometry(b)]
    assert sorted(str(b) for b in geometry) == [
        "ps1_g16_t12_q1_b8",
        "ps2_g8_t12_q1_b32",
        "ps4_g4_t12_q1",
    ]
    low, high = geometry_share
    assert low <= shares(buckets, probs, is_eval_geometry)[True] <= high
    # The other buckets: per patch size the same total weight as in v13_like (so a
    # third of the steps each, the ps4 eval-geometry bucket aside), several timesteps.
    rest = [b for b in buckets if not is_eval_geometry(b)]
    for ps in (1, 2, 4):
        want = sum(
            b.weight for b in V13 if b.patch_size == ps and not is_eval_geometry(b)
        )
        got = sum(b.weight for b in rest if b.patch_size == ps)
        assert got == pytest.approx(want)
    assert {b.timesteps for b in rest} == {4, 6, 7, 12}
    for bucket in buckets:
        bucket.validate(crop_px=32, max_patch_size=8)
