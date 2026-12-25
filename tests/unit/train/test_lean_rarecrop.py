"""Rare fine-crop exposure (CPU): the ``rarecrop`` row weights and the CDL class balance.

``compact_rarecrop_stats.py`` (per-row rare-crop scores), the lean loader's
``rarecrop[<k>]`` scheme (seeded, resumable, the step logs ``lean/rare_*``), the
``crop<k>`` order unchanged by the shared repeat path, and ``FR_SUP_CLASS_BALANCE``
(class-balanced CDL supervision weights from the set's per-code pixel counts; the step
logs ``supervision/cdl_unweighted``).
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.row_weights import (
    RARE_CROP_GROUPS,
    RARE_STATS_NAME,
    RowSampler,
    RowWeightScheme,
    load_rare_stats,
    parse_row_weights,
    rare_code_groups,
    rare_repeats,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import CROP, MODALITIES, ROWS, write_compact_set
from tests.unit.train.test_lean_row_weights import BUCKETS, batches, make_loader

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))
import compact_rarecrop_stats  # noqa: E402
import compact_row_stats  # noqa: E402

CDL = MODALITIES.index("cdl")
GROUPS = list(RARE_CROP_GROUPS)
PX = CROP * CROP


def write_rare_cdl(root: Path) -> None:
    """Give the fixture set's CDL a known rare-crop pattern.

    ``r % 6 == 0``: two lines of grapes (69); ``1``: one pixel of sorghum (4); ``2``: one
    line of almonds (75, orchard) and half a line of triticale (205); ``3``: CDL absent
    but grapes stored (counts nothing); ``4``: corn (1) and forest (141), no rare crop;
    ``5``: no CDL.
    """
    present = np.load(root / "index" / "present.npy")
    kind = np.arange(ROWS) % 6
    present[:, CDL] = kind < 5
    present[kind == 3, CDL] = False
    np.save(root / "index" / "present.npy", present)
    cdl = np.lib.format.open_memmap(root / "cdl.npy", mode="r+")
    cdl[...] = 176  # grassland
    for r in range(ROWS):
        if kind[r] in (0, 3):
            cdl[r, :2] = 69
        elif kind[r] == 1:
            cdl[r, 0, 0] = 4
        elif kind[r] == 2:
            cdl[r, 0] = 75
            cdl[r, 1, : CROP // 2] = 205
        elif kind[r] == 4:
            cdl[r, :4] = 1
            cdl[r, 4:] = 141
    cdl[kind == 5] = 0
    cdl.flush()


@pytest.fixture(scope="module")
def rare_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fixture compact set with known CDL rare crops and its rarecrop_stats.npz."""
    root = write_compact_set(tmp_path_factory.mktemp("rarecrop"))
    write_rare_cdl(root)
    stats = compact_rarecrop_stats.compute(str(root), chunk_rows=7)
    (root / "stats").mkdir()
    np.savez(root / "stats" / RARE_STATS_NAME, **stats)
    return root


def expected_group_px() -> dict[str, np.ndarray]:
    """Per-row pixel counts of the groups the pattern uses, by hand."""
    kind = np.arange(ROWS) % 6
    return {
        "grapevine": np.where(kind == 0, 2 * CROP, 0),
        "sorghum": np.where(kind == 1, 1, 0),
        "orchard": np.where(kind == 2, CROP, 0),
        "triticale": np.where(kind == 2, CROP // 2, 0),
    }


# ------------------------------------------------------------------ groups, scheme


def test_rare_groups_are_disjoint_cdl_crop_codes() -> None:
    """Every rare code is one group's, and a CDL crop code (no forest, corn, wheat)."""
    lut = rare_code_groups()
    codes = [c for group in RARE_CROP_GROUPS.values() for c in group]
    assert len(codes) == len(set(codes)) == int((lut >= 0).sum())
    assert set(codes) <= set(compact_row_stats.CDL_CROP_CODES.tolist())
    assert lut[69] == GROUPS.index("grapevine")
    assert lut[4] == GROUPS.index("sorghum")
    for common in (1, 5, 24, 36, 37, 141, 176):  # corn, soy, wheat, hay, forest, grass
        assert lut[common] == -1


def test_parse_rarecrop() -> None:
    """The rarecrop scheme defaults to k = 4 and needs k >= 2."""
    assert parse_row_weights("rarecrop") == RowWeightScheme("rarecrop", rare_repeat=4)
    assert parse_row_weights("RareCrop8") == RowWeightScheme("rarecrop8", rare_repeat=8)
    for bad in ("rarecrop1", "rarecrop0", "rare4"):
        with pytest.raises(ValueError):
            parse_row_weights(bad)


def test_rare_repeats() -> None:
    """1 + round((k - 1) * min(1, score / saturation))."""
    score = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.5])
    np.testing.assert_array_equal(rare_repeats(score, 4, 0.1), [1, 1, 2, 3, 4, 4])
    np.testing.assert_array_equal(rare_repeats(score, 2, 0.1), [1, 1, 1, 2, 2, 2])
    with pytest.raises(ValueError):
        rare_repeats(score, 4, 0.0)


@pytest.mark.parametrize("k", [2, 3])
def test_crop_k_order_unchanged(k: int) -> None:
    """crop<k> through the shared repeat path: the order it always had, bitwise."""
    rng = np.random.default_rng(0)
    crop_frac = rng.random(300).astype(np.float32) * (rng.random(300) < 0.4)
    sampler = RowSampler(RowWeightScheme(f"crop{k}", repeat=k), crop_frac, 0.1, 16)
    crop_rows = np.flatnonzero(crop_frac >= 0.1)
    for seed, epoch in ((5, 1), (5, 2), (7, 1)):
        items = np.concatenate([np.arange(300), np.repeat(crop_rows, k - 1)])
        old = items[np.random.default_rng([seed, epoch, 3]).permutation(len(items))]
        np.testing.assert_array_equal(sampler.epoch_order(seed, epoch), old)


def test_rarecrop_sampler_draws_each_row_its_repeats() -> None:
    """Per epoch each row exactly its draws, shuffled; seeded; logged as rare."""
    rng = np.random.default_rng(2)
    score = rng.random(400) * (rng.random(400) < 0.1)
    repeats = rare_repeats(score, 4, 0.1)
    rare_frac = (score / 3).astype(np.float32)
    sampler = RowSampler(
        RowWeightScheme("rarecrop4", rare_repeat=4), rare_frac, 0.1, 8, repeats=repeats
    )
    assert sampler.stat_name == "rare"
    assert sampler.epoch_rows == repeats.sum()
    for epoch in (1, 2):
        order = sampler.epoch_order(seed=3, epoch=epoch)
        np.testing.assert_array_equal(np.bincount(order, minlength=400), repeats)
        np.testing.assert_array_equal(order, sampler.epoch_order(seed=3, epoch=epoch))
    assert not np.array_equal(sampler.epoch_order(3, 1), sampler.epoch_order(3, 2))
    share, mean = sampler.expected()
    assert share == pytest.approx(repeats[repeats > 1].sum() / repeats.sum())
    assert mean == pytest.approx((repeats * rare_frac).sum() / repeats.sum(), rel=1e-6)
    with pytest.raises(ValueError):
        RowSampler(RowWeightScheme("rarecrop4", rare_repeat=4), rare_frac, 0.1, 8)


# ------------------------------------------------------------------ statistics


def test_rare_stats_follow_cdl(rare_dir: Path) -> None:
    """Group fractions, inverse-sqrt-frequency score, per-code counts; absent CDL is 0."""
    with np.load(rare_dir / "stats" / RARE_STATS_NAME) as z:
        stats = {k: z[k] for k in z.files}
    px = expected_group_px()
    total = sum(int(v.sum()) for v in px.values())
    frac = stats["rare_group_frac"]
    assert frac.shape == (ROWS, len(GROUPS))
    for name, counts in px.items():
        g = GROUPS.index(name)
        np.testing.assert_array_equal(frac[:, g], counts / PX)
        assert stats["group_px"][g] == counts.sum()
        assert stats["group_factor"][g] == pytest.approx(np.sqrt(total / counts.sum()))
    others = [GROUPS.index(n) for n in GROUPS if n not in px]
    assert (frac[:, others] == 0).all() and (stats["group_px"][others] == 0).all()
    rare_frac = sum(px.values()) / PX
    np.testing.assert_allclose(stats["rare_frac"], rare_frac)
    expected_score = sum(px[n] / PX * np.sqrt(total / px[n].sum()) for n in px)
    np.testing.assert_allclose(stats["rare_score"], expected_score, rtol=1e-6)
    # Rows with CDL absent (kind 3: grapes stored, kind 5) count nothing.
    kind = np.arange(ROWS) % 6
    assert (stats["rare_frac"][(kind == 3) | (kind == 5)] == 0).all()
    # Per-code pixels over the CDL-present rows (kinds 0, 1, 2, 4).
    n = {k: int((kind == k).sum()) for k in range(6)}
    assert stats["cdl_code_px"][69] == 2 * CROP * n[0]
    assert stats["cdl_code_px"][1] == 4 * CROP * n[4]
    assert stats["cdl_code_rows"][141] == n[4]
    assert int(stats["cdl_rows"]) == n[0] + n[1] + n[2] + n[4]
    assert int(stats["num_rows"]) == ROWS
    summary = compact_rarecrop_stats.summarize(stats, prefix=12)
    assert summary["rows"] == 12
    assert summary["groups"]["grapevine"]["rows_any"] == 2
    assert summary["any_rare"]["rows_any"] == 6  # kinds 0, 1, 2 in two cycles
    loaded_frac, loaded_score = load_rare_stats(
        str(rare_dir / "stats" / RARE_STATS_NAME), ROWS, None
    )
    np.testing.assert_array_equal(loaded_frac, stats["rare_frac"])
    np.testing.assert_array_equal(loaded_score, stats["rare_score"])
    with pytest.raises(ValueError):
        load_rare_stats(str(rare_dir / "stats" / RARE_STATS_NAME), ROWS + 1)


# ------------------------------------------------------------------ loader


def rare_loader(root: Path, scheme: str = "rarecrop4", **kwargs: Any) -> Any:
    """make_loader with the rare-crop saturation at 0.1."""
    return make_loader(root, scheme, **kwargs)


def test_rarecrop_loader_upweights_rare_rows(rare_dir: Path) -> None:
    """Draws per row from the scores; the steps log the rare-crop fraction."""
    loader = rare_loader(rare_dir)
    sampler = loader.row_sampler
    assert sampler is not None and sampler.stat_name == "rare"
    with np.load(rare_dir / "stats" / RARE_STATS_NAME) as z:
        score, rare_frac = z["rare_score"], z["rare_frac"]
    # Fixture rows are all valid, so prepared rows = stored rows.
    np.testing.assert_array_equal(sampler.repeats, rare_repeats(score, 4, 0.1))
    kind = np.arange(ROWS) % 6
    assert (sampler.repeats[kind == 0] == 4).all()  # 25% grapes: saturated
    assert (sampler.repeats[kind >= 3] == 1).all()
    assert loader.total_batches == sampler.repeats.sum() // 4
    for batch in batches(loader, 3):
        assert batch.data.row_stat_name == "rare"
        assert batch.data.crop_frac == pytest.approx(rare_frac[batch.data.rows].mean())
        assert batch.data.crop_rows == pytest.approx(
            (sampler.repeats[batch.data.rows] > 1).mean()
        )
    state = loader.state_dict()
    assert state["row_weights"] == "rarecrop4" and state["rare_saturation"] == 0.1
    assert "crop_threshold" not in state


def test_rarecrop_loader_is_seeded_and_resumes(rare_dir: Path) -> None:
    """Same seed: same batches; a resumed loader continues with the same rows."""
    first = batches(rare_loader(rare_dir), 4)
    again = batches(rare_loader(rare_dir), 4)
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a.data.rows, b.data.rows)
    other = batches(rare_loader(rare_dir, seed=4), 4)
    assert any(
        not np.array_equal(a.data.rows, b.data.rows) for a, b in zip(first, other)
    )
    loader = rare_loader(rare_dir)
    it = iter(loader)
    next(it)
    next(it)
    state = loader.state_dict()
    expected = next(it)
    it.close()
    resumed = rare_loader(rare_dir)
    resumed.load_state_dict(state)
    resumed.reshuffle(state["epoch"])
    got = next(iter(resumed))
    np.testing.assert_array_equal(got.data.rows, expected.data.rows)
    for key, value in expected.data.tensors().items():
        assert torch.equal(got.data.tensors()[key], value), key


def test_rarecrop_needs_its_statistics(tmp_path: Path) -> None:
    """Rarecrop reads rarecrop_stats.npz; without it the loader refuses."""
    root = write_compact_set(tmp_path / "set")
    with pytest.raises(FileNotFoundError):
        make_loader(root, "rarecrop")


# ------------------------------------------------------------------ class balance


@pytest.fixture
def recipe_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    """No class-balance variable set unless a test sets it; matmul precision restored."""
    for name in (
        "FR_SUP_CLASS_BALANCE",
        "FR_SUP_CLASS_BALANCE_CAP",
        "FR_SUP_CLASS_COUNTS",
    ):
        monkeypatch.delenv(name, raising=False)
    precision = torch.get_float32_matmul_precision()
    yield monkeypatch
    torch.set_float32_matmul_precision(precision)


def test_sup_class_balance_option(rare_dir: Path, recipe_env: Any) -> None:
    """Off: no weights; on: inverse-frequency weights, mean 1 over the set's pixels."""
    import recipe_common as rc
    from recipe_common import v13

    def cdl_head(value: str | None) -> Any:
        if value is None:
            recipe_env.delenv("FR_SUP_CLASS_BALANCE", raising=False)
        else:
            recipe_env.setenv("FR_SUP_CLASS_BALANCE", value)
        config = type("C", (), {})()
        config.supervision_head_config = v13.build_supervision_head_config()
        rc.apply_sup_class_balance(config)
        return config.supervision_head_config.modality_configs["cdl"]

    recipe_env.setenv("FR_SUP_CLASS_COUNTS", str(rare_dir / "stats" / RARE_STATS_NAME))
    assert cdl_head(None).class_weights is None
    assert cdl_head("0").class_weights is None
    head = cdl_head("0.5")
    weights = np.array(head.class_weights)
    assert len(weights) == len(head.class_values)
    with np.load(rare_dir / "stats" / RARE_STATS_NAME) as z:
        code_px = z["cdl_code_px"]
    counts = rc.sup_class_counts(head.class_values, code_px)
    assert counts.sum() == code_px.sum()
    codes = v13._CDL_CODES
    for code in (1, 4, 69, 75, 141, 176, 205):  # each its own class
        assert counts[codes.index(code)] == code_px[code]
    freq = counts / counts.sum()
    assert (freq * weights).sum() == pytest.approx(1.0)
    assert weights.max() <= rc.DEFAULT_SUP_CLASS_BALANCE_CAP * (1 + 1e-9)
    # Rarer weighs more: sorghum (1 px per row) > grapes > grassland.
    w = {c: weights[codes.index(c)] for c in (4, 69, 176)}
    assert w[4] > w[69] > w[176]
    recipe_env.setenv("FR_SUP_CLASS_BALANCE_CAP", "2")
    assert max(cdl_head("1").class_weights) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        cdl_head("-1")


def test_train_step_with_rarecrop_and_class_balance(
    rare_dir: Path, recipe_env: Any
) -> None:
    """A lean step (CPU, eager) with both on logs lean/rare_* and the plain CDL loss."""
    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    recipe_env.setenv("FR_SUP_CLASS_BALANCE", "0.5")
    recipe_env.setenv("FR_SUP_CLASS_COUNTS", str(rare_dir / "stats" / RARE_STATS_NAME))
    common = lean_bench.common_components("lean_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    assert model.supervision_head.get_class_weights("cdl") is not None
    loader = make_loader(rare_dir, "rarecrop4", buckets=[BUCKETS[0]])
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
    with np.load(rare_dir / "stats" / RARE_STATS_NAME) as z:
        rare_frac = z["rare_frac"][batch.data.rows]
    assert recorded["lean/rare_frac"] == pytest.approx(rare_frac.mean())
    assert "lean/rare_rows" in recorded and "lean/crop_frac" not in recorded
    assert np.isfinite(recorded["supervision/cdl"])
    assert np.isfinite(recorded["supervision/cdl_unweighted"])
    assert recorded["supervision/cdl"] != recorded["supervision/cdl_unweighted"]


def test_rarecrop_bucket_prefix(rare_dir: Path) -> None:
    """A bucket taking the first rows of a step still reads the step's order."""
    loader = make_loader(
        rare_dir, "rarecrop4", batch=6, buckets=[LeanBucket(2, 2, 4, 1, batch_size=3)]
    )
    for i, batch in enumerate(batches(loader, 3)):
        np.testing.assert_array_equal(
            batch.data.rows,
            loader._perm[i * 6 : i * 6 + 3],  # type: ignore[index]
        )
