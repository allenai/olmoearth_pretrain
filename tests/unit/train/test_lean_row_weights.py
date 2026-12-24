"""Tests of the per-row cropland statistics and the lean loader's row weights (CPU)."""

import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.lean_loader import (
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.data.row_weights import (
    RowSampler,
    RowWeightScheme,
    mix_slots,
    parse_row_weights,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import (
    CROP,
    MODALITIES,
    ROWS,
    masking_config,
    write_compact_set,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"))
import compact_row_stats  # noqa: E402

BUCKETS = [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 6, 1, weight=2.0)]
WC, WCER, CDL = (MODALITIES.index(m) for m in ("worldcover", "worldcereal", "cdl"))


def write_maps(root: Path) -> None:
    """Give the fixture set's maps a known cropland pattern.

    Rows ``r % 4 == 0``: WorldCover cropland (40) on the top half; ``r % 4 == 1``: one
    line of WorldCereal temporary crops (100) and a CDL corn line (1); ``r % 4 == 2``:
    WorldCereal nodata (-1) everywhere and a CDL forest window (141, not crop);
    ``r % 4 == 3``: tree cover only. Row 9 has no WorldCereal (stored zeros + absent),
    row 13 has crop values in its stored WorldCereal but is marked absent.
    """
    present = np.load(root / "index" / "present.npy")
    present[:, WC] = True
    present[:, WCER] = True
    present[:, CDL] = np.arange(ROWS) % 4 != 3
    present[[9, 13], WCER] = False
    np.save(root / "index" / "present.npy", present)
    wc = np.lib.format.open_memmap(root / "worldcover.npy", mode="r+")
    wcer = np.lib.format.open_memmap(root / "worldcereal.npy", mode="r+")
    cdl = np.lib.format.open_memmap(root / "cdl.npy", mode="r+")
    wc[...] = 10
    wcer[...] = 0
    cdl[...] = 0
    cdl[present[:, CDL]] = 176  # grassland, not crop
    for r in range(ROWS):
        if r % 4 == 0:
            wc[r, : CROP // 2] = 40
        elif r % 4 == 1:
            wcer[r, 0, :, 0, 0] = 100
            wcer[r, 0, :, 0, 2] = 100  # maize (a crop-type band)
            cdl[r, 0] = 1
        elif r % 4 == 2:
            wcer[r] = -1
            cdl[r] = 141
    wcer[9] = 0
    wcer[13, :, :, 0, 0] = 100
    for arr in (wc, wcer, cdl):
        arr.flush()


@pytest.fixture(scope="module")
def crop_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fixture compact set with known maps and its row_stats.npz."""
    root = write_compact_set(tmp_path_factory.mktemp("cropw"))
    write_maps(root)
    stats = compact_row_stats.compute(str(root), processes=2, chunk_rows=10)
    (root / "stats").mkdir()
    np.savez(root / "stats" / "row_stats.npz", **stats)
    return root


def expected_crop_frac() -> np.ndarray:
    """crop_frac of the write_maps pattern, by hand."""
    out = np.zeros(ROWS, dtype=np.float32)
    out[np.arange(ROWS) % 4 == 0] = 0.5
    out[np.arange(ROWS) % 4 == 1] = 1 / CROP
    out[9] = 0.0  # 9 % 4 == 1 but WorldCereal absent
    out[13] = 0.0  # stored crop values, but absent
    return out


def make_loader(
    root: Path,
    row_weights: str | None,
    batch: int = 4,
    seed: int = 3,
    buckets: list[LeanBucket] | None = None,
) -> LeanDataLoader:
    """A lean loader over the fixture set with a row-weight scheme."""
    source = CompactSourceConfig(
        compact_dir=str(root), training_modalities=MODALITIES
    ).build()
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=seed,
        masking_config=masking_config(),
        buckets=buckets or BUCKETS,
        num_io_threads=2,
        prefetch_batches=2,
        row_weights=row_weights,
    )
    loader = config.build(source)
    loader.reshuffle(1)
    return loader


def batches(loader: LeanDataLoader, n: int) -> list[Any]:
    """The first n batches of the loader's current epoch position."""
    it = iter(loader)
    out = [next(it) for _ in range(n)]
    it.close()
    return out


# ------------------------------------------------------------------ statistics


def test_row_stats_follow_map_conventions(crop_dir: Path) -> None:
    """crop_frac counts WorldCover 40 / WorldCereal > 0, never nodata or absent maps."""
    with np.load(crop_dir / "stats" / "row_stats.npz") as z:
        stats = {k: z[k] for k in z.files}
    np.testing.assert_array_equal(stats["crop_frac"], expected_crop_frac())
    r1 = np.arange(ROWS) % 4 == 1
    r2 = np.arange(ROWS) % 4 == 2
    # WorldCereal nodata (-1) is neither crop nor valid; absent rows are 0 everywhere.
    assert (stats["wcer_tc_valid_frac"][r2] == 0).all()
    assert stats["wcer_tc_valid_frac"][9] == 0 and stats["wcer_tc_valid_frac"][13] == 0
    assert stats["wcer_tc_valid_frac"][0] == 1
    assert stats["wcer_pos_frac"][1, 0] == 1 / CROP
    assert stats["wcer_croptype_frac"][1] == 1 / CROP
    # CDL: corn counts, forest and grassland do not; absent rows are 0.
    expected_cdl = np.where(r1, 1 / CROP, 0.0)
    np.testing.assert_array_equal(stats["cdl_crop_frac"], expected_cdl)
    assert stats["cdl_top_crop_code"][1] == 1 and stats["cdl_num_crop_codes"][1] == 1
    assert stats["cdl_top_crop_code"][2] == 0
    np.testing.assert_array_equal(stats["cdl_present"], np.arange(ROWS) % 4 != 3)
    assert (stats["cdl_valid_frac"][np.arange(ROWS) % 4 == 3] == 0).all()
    np.testing.assert_array_equal(
        stats["crop_frac_any"], np.maximum(expected_crop_frac(), expected_cdl)
    )
    np.testing.assert_array_equal(
        stats["has_croptype_label"], r1
    )  # rows 9, 13: CDL corn
    # WorldCover class fractions sum to 1 (no nodata pixels here).
    classes = list(stats["wc_classes"])
    np.testing.assert_allclose(stats["wc_class_frac"].sum(axis=1), 1.0)
    assert stats["wc_class_frac"][0, classes.index(40)] == 0.5
    assert int(stats["num_rows"]) == ROWS
    summary = compact_row_stats.summarize(stats, prefix=24)
    assert summary["rows"] == 24
    assert summary["crop_frac"]["frac_rows_ge50"] == pytest.approx(6 / 24)


# ------------------------------------------------------------------ schemes


def test_parse_row_weights() -> None:
    """Scheme names, and refusal of unknown ones."""
    assert parse_row_weights(None) is None
    assert parse_row_weights("none") is None
    assert parse_row_weights("") is None
    assert parse_row_weights("uniform") == RowWeightScheme("uniform")
    assert parse_row_weights("crop2") == RowWeightScheme("crop2", repeat=2)
    assert parse_row_weights("CROP3") == RowWeightScheme("crop3", repeat=3)
    assert parse_row_weights("cropmix") == RowWeightScheme("cropmix", mix_pct=50)
    assert parse_row_weights("cropmix25") == RowWeightScheme("cropmix25", mix_pct=25)
    for bad in ("crop1", "crop", "cropmix0", "cropmix100", "forest2"):
        with pytest.raises(ValueError):
            parse_row_weights(bad)


@pytest.mark.parametrize("pct", [25, 50, 75])
def test_mix_slots_hold_the_share_in_every_prefix(pct: int) -> None:
    """Any first b slots of a step hold floor(b * pct / 100) cropland slots."""
    slots = mix_slots(64, pct)
    for b in range(65):
        assert int(slots[:b].sum()) == b * pct // 100


@pytest.mark.parametrize("k", [2, 3])
def test_crop_k_draws_cropland_rows_exactly_k_times(k: int) -> None:
    """crop<k>: per epoch each cropland row k times, every other row once, shuffled."""
    rng = np.random.default_rng(0)
    crop_frac = rng.random(500).astype(np.float32) * (rng.random(500) < 0.4)
    sampler = RowSampler(
        RowWeightScheme(f"crop{k}", repeat=k), crop_frac, 0.1, batch_size=16
    )
    is_crop = crop_frac >= 0.1
    for epoch in (1, 2):
        order = sampler.epoch_order(seed=5, epoch=epoch)
        assert len(order) == sampler.epoch_rows == 500 + (k - 1) * is_crop.sum()
        counts = np.bincount(order, minlength=500)
        np.testing.assert_array_equal(counts, np.where(is_crop, k, 1))
        np.testing.assert_array_equal(order, sampler.epoch_order(seed=5, epoch=epoch))
    assert not np.array_equal(sampler.epoch_order(5, 1), sampler.epoch_order(5, 2))
    assert not np.array_equal(sampler.epoch_order(5, 1), sampler.epoch_order(6, 1))
    share, _ = sampler.expected()
    assert share == pytest.approx(k * is_crop.sum() / len(order))


def test_cropmix_fills_half_of_every_step_from_cropland_rows() -> None:
    """cropmix: interleaved cropland slots, uniform slots = the uniform permutation."""
    rng = np.random.default_rng(1)
    crop_frac = rng.random(203).astype(np.float32) * (rng.random(203) < 0.2)
    batch = 8
    sampler = RowSampler(RowWeightScheme("cropmix", mix_pct=50), crop_frac, 0.1, batch)
    order = sampler.epoch_order(seed=2, epoch=3).reshape(-1, batch)
    assert order.shape == (203 // batch, batch)
    is_crop = crop_frac >= 0.1
    slots = mix_slots(batch, 50)
    assert is_crop[order[:, slots]].all()
    uniform = np.random.default_rng([2, 3]).permutation(203)
    np.testing.assert_array_equal(
        order[:, ~slots].reshape(-1), uniform[: order.shape[0] * (batch // 2)]
    )
    # The cropland part cycles through every cropland row before repeating one.
    crop_seq = order[:, slots].reshape(-1)
    first_cycle = crop_seq[: is_crop.sum()]
    assert sorted(first_cycle) == sorted(np.flatnonzero(is_crop))
    with pytest.raises(ValueError):
        RowSampler(
            RowWeightScheme("cropmix", mix_pct=50), np.zeros(10, np.float32), 0.1, 4
        )


# ------------------------------------------------------------------ loader


def test_default_and_uniform_orders_are_unchanged(crop_dir: Path) -> None:
    """Off: the original permutation, no statistics; uniform: same batches + crop_frac."""
    off = make_loader(crop_dir, None)
    assert off.row_sampler is None
    np.testing.assert_array_equal(
        off._perm, np.random.default_rng([3, 1]).permutation(ROWS)
    )
    assert off.total_batches == ROWS // 4
    assert "row_weights" not in off.state_dict()
    uniform = make_loader(crop_dir, "uniform")
    assert uniform.total_batches == off.total_batches
    np.testing.assert_array_equal(uniform._perm, off._perm)
    crop_frac = expected_crop_frac()
    for a, b in zip(batches(off, 5), batches(uniform, 5)):
        assert a.data.bucket_index == b.data.bucket_index
        np.testing.assert_array_equal(a.data.rows, b.data.rows)
        for key, value in a.data.tensors().items():
            assert torch.equal(b.data.tensors()[key], value), key
        assert a.data.crop_frac is None and a.data.crop_rows is None
        assert b.data.crop_frac == pytest.approx(crop_frac[b.data.rows].mean())
        assert b.data.crop_rows == pytest.approx((crop_frac[b.data.rows] >= 0.1).mean())


def test_without_statistics_a_scheme_is_refused(tmp_path: Path) -> None:
    """A scheme needs the set's row_stats.npz; off needs nothing."""
    root = write_compact_set(tmp_path / "set")
    make_loader(root, None)
    with pytest.raises(FileNotFoundError):
        make_loader(root, "crop2")


@pytest.mark.parametrize("scheme", ["crop2", "crop3", "cropmix"])
def test_weighted_loader_is_seeded_and_resumes(crop_dir: Path, scheme: str) -> None:
    """Same seed: same batches; state_dict/load_state_dict continue with the same rows."""
    loader = make_loader(crop_dir, scheme)
    assert loader.total_batches == loader.row_sampler.epoch_rows // 4  # type: ignore[union-attr]
    first = batches(loader, 4)
    again = batches(make_loader(crop_dir, scheme), 4)
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a.data.rows, b.data.rows)
        assert a.data.crop_frac == b.data.crop_frac
    other_seed = batches(make_loader(crop_dir, scheme, seed=4), 4)
    assert any(
        not np.array_equal(a.data.rows, b.data.rows) for a, b in zip(first, other_seed)
    )
    # Resume after two batches.
    it = iter(loader)
    next(it)
    next(it)
    state = loader.state_dict()
    expected = next(it)
    it.close()
    assert state["row_weights"] == scheme and state["crop_threshold"] == 0.1
    resumed = make_loader(crop_dir, scheme)
    resumed.load_state_dict(state)
    resumed.reshuffle(state["epoch"])
    got = next(iter(resumed))
    np.testing.assert_array_equal(got.data.rows, expected.data.rows)
    for key, value in expected.data.tensors().items():
        assert torch.equal(got.data.tensors()[key], value), key


@pytest.mark.parametrize("scheme", ["crop2", "crop3", "cropmix"])
def test_weighted_loader_draws_cropland_rows_more_often(
    crop_dir: Path, scheme: str
) -> None:
    """Over whole epochs the realized cropland-row share is the scheme's."""
    loader = make_loader(crop_dir, scheme)
    sampler = loader.row_sampler
    assert sampler is not None
    is_crop = expected_crop_frac() >= 0.1
    # Fixture rows are all valid, so prepared rows = stored rows.
    np.testing.assert_array_equal(sampler.is_crop, is_crop)
    rows = np.concatenate(
        [
            loader.row_sampler.epoch_order(3, epoch)[: loader.total_batches * 4]  # type: ignore[union-attr]
            for epoch in range(1, 41)
        ]
    )
    counts = Counter(is_crop[rows].tolist())
    share = counts[True] / len(rows)
    expected_share, _ = sampler.expected()
    uniform_share = is_crop.mean()
    assert share > uniform_share + 0.1
    assert share == pytest.approx(expected_share, abs=0.02)
    # The steps carry the same rows as the order.
    for i, batch in enumerate(batches(loader, loader.total_batches)):
        b = len(batch.data.rows)
        np.testing.assert_array_equal(
            batch.data.rows,
            loader._perm[i * 4 : i * 4 + b],  # type: ignore[index]
        )
        if scheme == "cropmix":
            assert is_crop[batch.data.rows][mix_slots(b, 50)].all()


def test_cropmix_prefix_for_a_smaller_bucket(crop_dir: Path) -> None:
    """A bucket of 3 rows out of a 6-row step still gets floor(3 / 2) cropland rows."""
    loader = make_loader(
        crop_dir,
        "cropmix",
        batch=6,
        buckets=[LeanBucket(2, 2, 4, 1, batch_size=3)],
    )
    is_crop = expected_crop_frac() >= 0.1
    for batch in batches(loader, 4):
        assert len(batch.data.rows) == 3
        assert is_crop[batch.data.rows[1]]


@pytest.fixture
def restore_matmul_precision() -> Any:
    """Undo the float32 matmul precision the recipe imports set."""
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


def test_train_batch_logs_crop_fraction(
    crop_dir: Path, restore_matmul_precision: None
) -> None:
    """With row weights each step records lean/crop_frac and lean/crop_rows."""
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
    loader = make_loader(crop_dir, "crop2", buckets=[BUCKETS[0]])
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    recorded: dict[str, float] = {}

    def record(name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        recorded[name] = float(value)

    module._trainer.record_metric = record  # type: ignore[union-attr]
    batch = batches(loader, 1)[0]
    module.train_batch(batch)
    crop_frac = expected_crop_frac()[batch.data.rows]
    assert recorded["lean/crop_frac"] == pytest.approx(crop_frac.mean())
    assert recorded["lean/crop_rows"] == pytest.approx((crop_frac >= 0.1).mean())
