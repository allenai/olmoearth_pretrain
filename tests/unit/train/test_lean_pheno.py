"""Tests of the lean path's nonlinear-phenology target (``pheno_target``, CPU).

``FR_PHENO_TARGET``: a zero-initialized head on the location tokens predicts 100
standardized phenology descriptors of each location cell's pixels, computed from their
whole stored timeline (``research/crop_gap_diagnosis.md`` H1).
"""

import copy
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.lean_loader import (
    CompactSourceConfig,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from olmoearth_pretrain.train.lean.phenology import (
    INDEX_BANDS,
    PHENO_DIM,
    PHENO_FEATURES,
    PHENO_GROUPS,
    S2_BANDS,
    S2_REFLECTANCE_SCALE,
    PhenologyTargets,
    interp_gaps,
    masked_mse,
    pixel_phenology,
)
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    MT,
    compact_dir,
    masking_config,
)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    step,
)
from tests.unit.train.test_lean_valid_targets import reference_flags

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402

EXACT = {"skip_unused_tokens": True, "supervision_direct": True}


# ------------------------------------------------------------------ numpy reference


def ref_nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``cg_lib._nd``."""
    return (a - b) / np.clip(a + b, 1e-3, None)


def ref_interp(v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """``cg_lib._interp_months`` (rows of the last dim; no valid entry: NaN)."""
    out = v.copy()
    t = np.arange(v.shape[-1])
    for i in range(len(v)):
        ok = valid[i]
        if ok.all():
            continue
        if not ok.any():
            out[i] = np.nan
            continue
        out[i, ~ok] = np.interp(t[~ok], t[ok], v[i, ok])
    return out


def ref_first_argmax(x: np.ndarray, tol: float) -> np.ndarray:
    """``np.argmax`` with near-ties (within ``tol``) going to the first index."""
    return np.argmax(x >= np.nanmax(x, -1, keepdims=True) - tol, -1)


def ref_bins(
    x: np.ndarray, valid: np.ndarray, month: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calendar-month means of the valid slots: ``[N, T, C]`` -> ``[N, 12, C]``, counts."""
    n, _, c = x.shape
    out = np.zeros((n, 12, c))
    count = np.zeros((n, 12))
    for m in range(12):
        sel = (month == m)[None, :] & valid
        count[:, m] = sel.sum(1)
        out[:, m] = (
            np.where(sel[..., None], x, 0).sum(1) / np.maximum(count[:, m], 1)[:, None]
        )
    return out, count


def reference_features(
    s2: np.ndarray,
    s2_valid: np.ndarray,
    s1: np.ndarray,
    s1_valid: np.ndarray,
    s2_month: np.ndarray,
    s1_month: np.ndarray,
    min_months: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One sample's ``[N, PHENO_DIM]`` features and validity, after ``cg_lib``.

    The monthly ratios and S1 values of each slot are averaged per calendar month,
    then ``cg_lib.physical_features``'s phenology block runs on the calendar curves
    (January first, as the year-aligned eval series), month indices as sin / cos and
    the argmaxes' near-ties going to the first month.
    """
    band = {name: s2[..., i].astype(np.float64) for i, name in enumerate(S2_BANDS)}
    idx = np.stack([ref_nd(band[a], band[b]) for a, b in INDEX_BANDS.values()], -1)
    s1_valid = s1_valid & np.isfinite(s1).all(-1)
    s1c = np.clip(np.where(np.isfinite(s1), s1, 0).astype(np.float64), -40, 15)
    rad = np.stack([s1c[..., 0], s1c[..., 1], s1c[..., 1] - s1c[..., 0]], -1)
    idx_m, c2 = ref_bins(idx, s2_valid, s2_month)
    rad_m, c1 = ref_bins(rad, s1_valid, s1_month)
    ok2, ok1 = c2 > 0, c1 > 0
    monthly = [idx_m[..., k] for k in range(4)] + [rad_m[..., k] for k in range(3)]
    monthly_valid = [ok2] * 4 + [ok1] * 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without data: NaN
        # cg_lib.physical_features, on the calendar curves.
        nd = ref_interp(np.where(ok2, idx_m[..., 0], 0), ok2)
        mx, mn = np.nanmax(nd, -1), np.nanmin(nd, -1)
        peak = ref_first_argmax(np.nan_to_num(nd, nan=-9), 1e-5)
        half = mn[..., None] + 0.5 * (mx - mn)[..., None]
        above = nd >= half - 1e-5
        greenup = np.argmax(above, -1)
        drop = nd[..., :-1] - nd[..., 1:]
        harvest = ref_first_argmax(np.nan_to_num(drop, nan=-9), 1e-5) + 1
        vh = ref_interp(np.where(ok1, rad_m[..., 1], 0), ok1)
        vh_peak = ref_first_argmax(np.nan_to_num(vh, nan=-99), 1e-4)

        def ang(k: np.ndarray) -> list[np.ndarray]:
            return [np.sin(2 * np.pi * k / 12), np.cos(2 * np.pi * k / 12)]

        ndvi_scalars = [
            np.nanmean(nd, -1),
            mx - mn,
            *ang(peak),
            *ang(greenup),
            *ang(harvest),
            np.max(drop, -1),
            above.sum(-1).astype(np.float64),
            nd[..., 2:4].mean(-1) - nd[..., 6:8].mean(-1),
            np.nanstd(nd, -1),
        ]
        vh_scalars = [
            np.nanmean(vh, -1),
            np.nanmax(vh, -1) - np.nanmin(vh, -1),
            *ang(vh_peak),
        ]
    feats = np.concatenate(
        [np.concatenate(monthly, -1), np.stack(ndvi_scalars + vh_scalars, -1)], -1
    )
    enough2 = ok2.sum(-1) >= min_months
    enough1 = ok1.sum(-1) >= min_months
    valid = np.concatenate(
        [
            np.concatenate(monthly_valid, -1),
            np.repeat(enough2[:, None], len(ndvi_scalars), 1),
            np.repeat(enough1[:, None], len(vh_scalars), 1),
        ],
        -1,
    )
    return np.where(valid, feats, 0.0), valid


def random_series(rng: np.random.Generator, b: int, n: int) -> dict[str, np.ndarray]:
    """Random S2 / S1 series of ``b`` samples x ``n`` pixels over 12 stored slots.

    Each sample's slots start at a random calendar month, with one month stored twice
    and one skipped (the ~30-day cadence of the stored timeline); slots and pixels miss
    data at random, some pixels have few valid months, S1 has a non-finite value.
    """
    t = 12
    steps = np.array([0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 11])
    start = rng.integers(0, 12, size=b)
    month = (start[:, None] + steps[None, :]) % 12
    s2 = rng.uniform(0, 6000, size=(b, n, t, len(S2_BANDS))).astype(np.float32)
    s1 = rng.normal(-14, 5, size=(b, n, t, 2)).astype(np.float32)
    s1[0, 0, 3, 1] = np.inf
    s1[0, 1, 4, 0] = np.nan
    s2_valid = rng.random((b, n, t)) > 0.3
    s2_valid[:, :5] &= rng.random((b, 5, t)) > 0.7  # few valid months
    s2_valid[0, 7] = False  # no data at all
    s1_valid = rng.random((b, n, t)) > 0.2
    return {
        "s2": s2,
        "s1": s1,
        "s2_valid": s2_valid,
        "s1_valid": s1_valid,
        "s2_month": month,
        "s1_month": np.roll(month, 1, axis=0),
    }


@pytest.mark.parametrize("min_months", [1, 6])
def test_features_match_the_numpy_reference(min_months: int) -> None:
    """``pixel_phenology`` is ``cg_lib``'s definitions on the calendar curves."""
    rng = np.random.default_rng(0)
    d = random_series(rng, 3, 400)
    t = {k: torch.from_numpy(v) for k, v in d.items()}
    got, got_valid = pixel_phenology(
        t["s2"],
        t["s2_valid"],
        t["s1"],
        t["s1_valid"],
        t["s2_month"],
        t["s1_month"],
        min_months,
    )
    assert got.shape == (3, 400, PHENO_DIM) and got.dtype == torch.float32
    for i in range(3):
        want, want_valid = reference_features(
            d["s2"][i],
            d["s2_valid"][i],
            d["s1"][i],
            d["s1_valid"][i],
            d["s2_month"][i],
            d["s1_month"][i],
            min_months,
        )
        np.testing.assert_array_equal(got_valid[i].numpy(), want_valid)
        for k, name in enumerate(PHENO_FEATURES):
            np.testing.assert_allclose(
                got[i, :, k].numpy(), want[:, k], rtol=1e-4, atol=2e-5, err_msg=name
            )
    v = got_valid.numpy()
    # Every kind of validity occurs: missing months, too few for the scalars, none.
    assert v.mean() < 0.9 and v[..., :84].any(-1).all(-1).any()
    assert not v[0, 7, :48].any() and v[0, 7, 48:84].any()
    assert (v[..., 84] != v[..., 0]).any()


def test_interp_gaps_is_np_interp() -> None:
    """Interior gaps linear, ends held; all-invalid rows are zeros."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 12)).astype(np.float32)
    valid = rng.random((500, 12)) > 0.5
    valid[0] = False
    valid[1] = True
    got = interp_gaps(torch.from_numpy(x), torch.from_numpy(valid)).numpy()
    want = ref_interp(np.where(valid, x, 0), valid)
    some = valid.any(-1)
    np.testing.assert_allclose(got[some], want[some], rtol=1e-5, atol=1e-6)
    assert (got[0] == 0).all()


@pytest.mark.parametrize("cloud", ["cloud_snow", "cloud", "off"])
def test_cloudy_and_missing_months_are_masked(cloud: str) -> None:
    """Flagged observations are invalid (as missing slots are); a skipped month too."""
    rng = np.random.default_rng(2)
    d = random_series(rng, 2, 300)
    s2 = d["s2"]
    # Some bright (cloudy) and snowy observations.
    blue, green = S2_BANDS.index("B02"), S2_BANDS.index("B03")
    nir, swir = S2_BANDS.index("B08"), S2_BANDS.index("B11")
    s2[..., blue] = rng.uniform(0, 900, size=s2.shape[:3])
    cloudy = rng.random(s2.shape[:3]) < 0.15
    s2[..., blue] = np.where(
        cloudy, rng.uniform(2500, 6000, size=s2.shape[:3]), s2[..., blue]
    )
    snowy = rng.random(s2.shape[:3]) < 0.1
    s2[..., green] = np.where(snowy, 6000, s2[..., green])
    s2[..., swir] = np.where(snowy, 300, s2[..., swir])
    s2[..., nir] = np.where(snowy, 3000, s2[..., nir])
    slot_valid = rng.random((2, 12)) > 0.2
    phen = PhenologyTargets(None, cloud, 6)
    got, got_valid = phen.pixel_features(
        torch.from_numpy(s2),
        torch.from_numpy(d["s1"]),
        torch.from_numpy(slot_valid),
        torch.from_numpy(slot_valid[::-1].copy()),
        torch.from_numpy(d["s2_month"]),
        torch.from_numpy(d["s1_month"]),
    )
    any_flag = False
    for i in range(2):
        valid = np.broadcast_to(slot_valid[i], s2.shape[1:3])
        refl = s2[i].astype(np.float32) * np.float32(S2_REFLECTANCE_SCALE)
        flags = reference_flags(
            refl[..., blue],
            refl[..., green],
            refl[..., nir],
            refl[..., swir],
            valid,
            snow=cloud == "cloud_snow",
        )
        if cloud == "off":
            flags = np.zeros_like(flags)
        any_flag |= bool(flags.any())
        want, want_valid = reference_features(
            s2[i],
            valid & ~flags,
            d["s1"][i],
            np.broadcast_to(slot_valid[::-1][i], s2.shape[1:3]),
            d["s2_month"][i],
            d["s1_month"][i],
            6,
        )
        np.testing.assert_array_equal(got_valid[i].numpy(), want_valid)
        np.testing.assert_allclose(got[i].numpy(), want, rtol=1e-4, atol=2e-5)
        # The skipped calendar month never has a value.
        skipped = sorted(set(range(12)) - set(d["s2_month"][i].tolist()))
        assert not got_valid[i, :, skipped[0]].any()
    assert any_flag == (cloud != "off")


def test_cell_targets_standardize_clip_and_pool(tmp_path: Path) -> None:
    """Standardized with the file's statistics, clipped, then masked means per cell."""
    rng = np.random.default_rng(3)
    mean = rng.normal(size=PHENO_DIM).astype(np.float32)
    std = rng.uniform(0.05, 2.0, size=PHENO_DIM).astype(np.float32)
    path = tmp_path / "pheno_stats.npz"
    np.savez(path, features=np.array(PHENO_FEATURES), mean=mean, std=std)
    phen = PhenologyTargets(str(path), "off", 3, clip=2.0)
    b, p, q = 2, 8, 4
    d = random_series(rng, b, p * p)
    s2 = torch.from_numpy(d["s2"]).view(b, p, p, 12, len(S2_BANDS))
    s1 = torch.from_numpy(d["s1"]).view(b, p, p, 12, 2)
    slot_valid = torch.from_numpy(rng.random((b, 12)) > 0.4)
    month = torch.from_numpy(d["s2_month"])
    cells, cell_valid = phen(s2, s1, slot_valid, slot_valid, month, month, q)
    assert cells.shape == (b, (p // q) ** 2, PHENO_DIM)
    feats, valid = phen.pixel_features(
        s2.flatten(1, 2), s1.flatten(1, 2), slot_valid, slot_valid, month, month
    )
    z = np.clip((feats.numpy() - mean) / std, -2.0, 2.0)
    z = np.where(valid.numpy(), z, 0.0).reshape(b, p // q, q, p // q, q, PHENO_DIM)
    w = valid.numpy().reshape(b, p // q, q, p // q, q, PHENO_DIM)
    count = w.sum((2, 4))
    want = (z.sum((2, 4)) / np.maximum(count, 1)).reshape(b, -1, PHENO_DIM)
    np.testing.assert_allclose(cells.numpy(), want, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(
        cell_valid.numpy(), (count > 0).reshape(b, -1, PHENO_DIM)
    )
    assert cells.abs().max() <= 2.0
    # Wrong feature list: refused.
    np.savez(path, features=np.array(PHENO_FEATURES[::-1]), mean=mean, std=std)
    with pytest.raises(ValueError):
        PhenologyTargets(str(path))


def test_masked_mse() -> None:
    """Mean over the valid entries only; 0 when none."""
    pred = torch.tensor([[1.0, 2.0, 3.0]])
    target = torch.tensor([[0.0, 0.0, 100.0]])
    valid = torch.tensor([[True, True, False]])
    assert masked_mse(pred, target, valid).item() == pytest.approx(2.5)
    assert masked_mse(pred, target, torch.zeros_like(valid)).item() == 0.0


# ------------------------------------------------------------------ the loader


def timeline_loader(compact_dir: Path, bucket: LeanBucket, on: bool) -> Any:  # noqa: F811
    """The fixture loader (``make_loader``) with ``timeline_inputs`` on or off."""
    source = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    loader = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=24,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[bucket],
        num_io_threads=2,
        prefetch_batches=2,
        timeline_inputs=on,
    ).build(source)
    loader.reshuffle(1)
    return loader


@pytest.mark.parametrize("bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 4, 12, 1)])
def test_timeline_inputs_follow_the_window_rules(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
) -> None:
    """Off: the batches as before; on: the same plus the whole stored timeline.

    The timeline's validity and months agree with the window's at the window's slots.
    """
    off = next(iter(timeline_loader(compact_dir, bucket, False))).data
    on = next(iter(timeline_loader(compact_dir, bucket, True))).data
    assert off.timeline_valid is None and "timeline_valid" not in off.tensors()
    t_on, t_off = on.tensors(), off.tensors()
    assert set(t_on) - set(t_off) == {"timeline_valid", "timeline_month"}
    for key, value in t_off.items():
        assert torch.equal(t_on[key], value), key
    valid, month = on.timeline_valid, on.timeline_month
    assert valid is not None and month is not None
    assert valid.shape == month.shape == (24, len(MT), 12)
    assert month.min() >= 0 and month.max() <= 11
    src = timeline_loader(compact_dir, bucket, True).dataset
    rows = np.searchsorted(src.sample_indices, on.rows)
    has_mask = src.has_mask[rows]
    checked = 0
    for b in range(24):
        for j in range(len(MT)):
            slots = on.slots[b, j].numpy()
            # The plan clamps window slots past the stored timeline to its last slot:
            # only the first of those is in range.
            in_range = np.ones(len(slots), dtype=bool)
            last = np.flatnonzero(slots == 11)
            in_range[last[1:]] = False
            if has_mask[b, j]:
                # Masked modality: slot s is timeline position s.
                window_valid = on.valid_mt[b, j].numpy()
                np.testing.assert_array_equal(
                    valid[b, j, slots].numpy() & in_range, window_valid & in_range
                )
                np.testing.assert_array_equal(
                    month[b, j, slots].numpy()[window_valid],
                    on.timestamps[b, :, 1].numpy()[window_valid],
                )
                checked += 1
            if not on.valid_mt[b, j].any():
                assert not valid[b, j].any() or has_mask[b, j]
    assert checked > 10
    # The rows without any multitemporal data, or an absent modality: all invalid.
    no_data = src.no_data[rows]
    assert not valid[torch.from_numpy(no_data)].any()


# ------------------------------------------------------------------ the module


def tiny_model(head: bool, hidden: int = 256) -> Any:
    """The tiny v1.3 model of the lean tests (2 encoder blocks), with the head or not."""
    common = lean_bench.common_components("pheno_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    if head:
        config.pheno_head_dim = PHENO_DIM
        config.pheno_head_hidden = hidden
    torch.manual_seed(0)
    model = config.build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


def lean_module(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    model: Any,
    timeline: bool | None = None,
    **flags: Any,
) -> tuple[Any, Any]:
    """The lean module (eager, fp32, CPU) on ``model``, bucket 0 prepared; a batch."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("pheno_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    if timeline is None:
        timeline = bool(flags.get("pheno_target"))
    loader = timeline_loader(compact_dir, bucket, timeline)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, next(iter(loader))


def test_default_off_builds_nothing(compact_dir: Path) -> None:  # noqa: F811
    """Off: no head, no target computer, no timeline inputs, metric names as before."""
    module, batch = lean_module(compact_dir, LeanBucket(2, 3, 5, 1), tiny_model(False))
    assert not module.pheno_target and module._phenology is None
    assert module.model.pheno_head is None
    assert batch.data.timeline_valid is None
    assert not any(n.startswith("pheno") for n in module._states[0].metric_names)


def test_settings_are_checked(compact_dir: Path) -> None:  # noqa: F811
    """On: needs the head, the timeline inputs and one view."""
    bucket = LeanBucket(2, 3, 5, 1)
    with pytest.raises(ValueError, match="pheno_head_dim"):
        lean_module(compact_dir, bucket, tiny_model(False), pheno_target=True)
    with pytest.raises(ValueError, match="timeline_inputs"):
        lean_module(
            compact_dir, bucket, tiny_model(True), timeline=False, pheno_target=True
        )
    with pytest.raises(ValueError, match="num_views"):
        lean_module(
            compact_dir,
            bucket,
            tiny_model(True),
            pheno_target=True,
            num_views=2,
            view_contrast="none",
        )
    with pytest.raises(ValueError, match="pheno_weight"):
        lean_module(
            compact_dir, bucket, tiny_model(True), pheno_target=True, pheno_weight=0.0
        )


def test_head_is_zero_init_and_keeps_the_other_weights() -> None:
    """Zero output at init; a forked RNG: every other weight as without the head."""
    with_head = tiny_model(True)
    without = dict(tiny_model(False).named_parameters())
    named = dict(with_head.named_parameters())
    extra = set(named) - set(without)
    assert extra and all(n.startswith("pheno_head.") for n in extra)
    for name, p in without.items():
        assert torch.equal(p, named[name]), name
    out = with_head.pheno_head(torch.randn(3, 5, 192))
    assert out.shape == (3, 5, PHENO_DIM) and not out.any()
    linear = tiny_model(True, hidden=0).pheno_head
    assert len([m for m in linear if isinstance(m, torch.nn.Linear)]) == 1


@pytest.mark.parametrize(
    "bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 6, 2)]
)
def test_zero_init_head_keeps_the_step_but_the_term(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
) -> None:
    """At init: the v1.3 losses, metrics and every other gradient bitwise unchanged.

    The term is the masked mean of the squared targets (the head predicts 0), only the
    head's last layer gets a gradient, and that gradient scales with the weight.
    """
    # The same rows and windows (the on-loader's batch adds the timeline inputs).
    plain, batch_off = lean_module(compact_dir, bucket, tiny_model(False), **EXACT)
    on, batch = lean_module(
        compact_dir,
        bucket,
        tiny_model(True),
        pheno_target=True,
        pheno_weight=0.2,
        **EXACT,
    )
    heavy, _ = lean_module(
        compact_dir,
        bucket,
        tiny_model(True),
        pheno_target=True,
        pheno_weight=0.4,
        **EXACT,
    )
    out_p, _ = step(plain, batch_off)
    torch.manual_seed(1234)
    out_o = on.run_lean_step(batch)
    names_p, names_o = plain._states[0].metric_names, on._states[0].metric_names
    pheno_names = [n for n in names_o if n.startswith("pheno/")]
    assert pheno_names == [
        "pheno/loss",
        *(f"pheno/loss_{g}" for g in PHENO_GROUPS),
        "pheno/valid_frac",
    ]
    assert [n for n in names_o if n not in pheno_names] == names_p
    values = dict(zip(names_o, out_o))
    for i, name in enumerate(names_p):
        assert torch.equal(values[name], out_p[i]), name
    grads_p = {
        n: p.grad for n, p in plain.model.named_parameters() if p.grad is not None
    }
    grads_o = {n: p.grad for n, p in on.model.named_parameters() if p.grad is not None}
    assert set(grads_o) - set(grads_p) == {
        n for n, _ in on.model.named_parameters() if n.startswith("pheno_head.")
    }
    for name, g in grads_p.items():
        assert torch.equal(g, grads_o[name]), name
    last = [n for n in grads_o if n.startswith("pheno_head.")]
    for name in last:
        if name.startswith("pheno_head.3."):
            assert grads_o[name].abs().max() > 0, name
        else:
            assert not grads_o[name].any(), name
    # The term at init: the targets' masked mean square.
    targets, valid = on._pheno_targets(
        {k[4:]: v for k, v in batch.data.tensors().items() if k.startswith("raw/")},
        batch.data.col0,
        batch.data.timeline_valid,
        batch.data.timeline_month,
        bucket.pixels,
        bucket.query_patch_size,
    )
    want = masked_mse(torch.zeros_like(targets), targets, valid)
    torch.testing.assert_close(values["pheno/loss"], want)
    assert 0 < float(values["pheno/valid_frac"]) < 1 and float(want) > 0
    torch.manual_seed(1234)
    heavy.run_lean_step(batch)
    for name, p in heavy.model.named_parameters():
        if name.startswith("pheno_head.3."):
            torch.testing.assert_close(p.grad, 2 * grads_o[name])


def test_the_term_trains_the_head_and_reaches_the_encoder(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """Once the head's last layer is nonzero, the term's gradient reaches the encoder."""
    bucket = LeanBucket(2, 3, 5, 1)
    plain, batch = lean_module(compact_dir, bucket, tiny_model(True), pheno_target=True)
    moved, _ = lean_module(compact_dir, bucket, tiny_model(True), pheno_target=True)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(5)
        for p in moved.model.pheno_head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    _, grads_a = step(plain, batch)
    out_b, grads_b = step(moved, batch)
    names = [n for n, p in moved.model.named_parameters() if p.grad is not None]
    assert len(names) == len(grads_a) == len(grads_b)
    diff = {n for n, a, b in zip(names, grads_a, grads_b) if not torch.equal(a, b)}
    assert any(n.startswith("encoder.") for n in diff)
    assert not any(n.startswith("decoder.") for n in diff)
    assert torch.isfinite(out_b).all()


def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """With the exact flags and compile_glue: the eager step's numbers."""
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {**EXACT, "glue_rewrites": True, "pheno_target": True}
    model = tiny_model(True)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(5)
        for p in model.pheno_head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    plain, batch = lean_module(compact_dir, bucket, copy.deepcopy(model), **flags)
    compiled, _ = lean_module(
        compact_dir, bucket, copy.deepcopy(model), **flags, compile_glue=True
    )
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    assert plain._states[0].metric_names == compiled._states[0].metric_names
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_checkpoint_loads_without_the_head(tmp_path: Path) -> None:
    """Training-only: a model rebuilt without the head loads a checkpoint saved with it."""
    from olmo_core.distributed.checkpoint import (
        load_model_and_optim_state,
        save_model_and_optim_state,
    )

    trained = tiny_model(True)
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(0.01)
    save_model_and_optim_state(tmp_path / "model_and_optim", trained)
    fresh = tiny_model(False)
    load_model_and_optim_state(tmp_path / "model_and_optim", fresh)
    named = dict(trained.named_parameters())
    for name, p in fresh.named_parameters():
        assert torch.equal(p, named[name]), name


def test_recipe_reads_the_env(
    monkeypatch: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_PHENO_*: unset off everywhere; set: the head, the loader input, the fields."""
    import lean_common as lc

    for name in (
        "FR_PHENO_TARGET",
        "FR_PHENO_W",
        "FR_PHENO_HIDDEN",
        "FR_PHENO_STATS",
        "FR_PHENO_CLOUD",
        "FR_PHENO_MIN_MONTHS",
    ):
        monkeypatch.delenv(name, raising=False)
    common = lean_bench.common_components("pheno_test")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.pheno_head_dim is None
    assert not lc.build_dataloader_config(common, 8).timeline_inputs
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert not config.pheno_target and config.pheno_stats is None
    monkeypatch.setenv("FR_PHENO_TARGET", "1")
    assert lc.build_train_module_config(common, 128, 2e-4, 100).pheno_weight == 0.3
    monkeypatch.setenv("FR_PHENO_W", "0.5")
    monkeypatch.setenv("FR_PHENO_HIDDEN", "0")
    monkeypatch.setenv("FR_PHENO_CLOUD", "cloud")
    monkeypatch.setenv("FR_PHENO_MIN_MONTHS", "4")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.pheno_head_dim == PHENO_DIM and model.pheno_head_hidden == 0
    assert lc.build_dataloader_config(common, 8).timeline_inputs
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.pheno_target and config.pheno_weight == 0.5
    assert config.pheno_stats == rc.PHENO_STATS
    assert config.pheno_cloud == "cloud" and config.pheno_min_months == 4
    monkeypatch.setenv("FR_PHENO_STATS", "/x/y.npz")
    assert (
        lc.build_train_module_config(common, 128, 2e-4, 100).pheno_stats == "/x/y.npz"
    )
