"""Tests of the lean path's valid-observation targets (``drop_cloudy_targets``, CPU).

``FR_LEAN_DROP_CLOUDY_TARGETS``: Sentinel-2 / Landsat decode tokens whose target pixel
is cloud or snow become TARGET_ENCODER_ONLY.
"""

import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.nn.pixel_targets import sample_pixel_offsets
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from olmoearth_pretrain.train.lean.gpu_batch import (
    CLOUD_SNOW_BANDS,
    GpuBatchAssembler,
    build_layouts,
    cloud_snow_flags,
    masked_median,
    normalization_bounds,
)
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MAPS,
    MODALITIES,
    MT,
    compact_dir,
    tiny_lean_module,
    tokenization,
)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    lean_pair,
    step,
)

ENC, TGT, DEC, MIS = 0, 1, 2, 3
OPTICAL = ["sentinel2_l2a", "landsat"]
FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"


def reference_flags(
    blue: np.ndarray,
    green: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    valid: np.ndarray,
    snow: bool = True,
) -> np.ndarray:
    """The numpy rule of ``innovation_round1_data/data_lens/flagtest.py`` (last dim T)."""
    ndsi = (green - swir) / (green + swir + 1e-6)
    is_snow = (ndsi > 0.4) & (nir > 0.11) & (green > 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices: no data
        median = np.nanmedian(np.where(valid, blue, np.nan), axis=-1, keepdims=True)
    cloud = (blue > median + 0.08) & ~is_snow & (blue > 0.12)
    return ((cloud | is_snow) if snow else cloud) & valid


def random_reflectances(
    rng: np.random.Generator, shape: tuple[int, ...]
) -> tuple[np.ndarray, ...]:
    """Clear land, bright cloud and snow observations, mixed (float32)."""
    kind = rng.integers(0, 3, size=shape)
    blue = np.where(
        kind == 1, rng.uniform(0.15, 0.6, shape), rng.uniform(0, 0.15, shape)
    )
    green = np.where(
        kind == 2, rng.uniform(0.3, 0.8, shape), rng.uniform(0, 0.3, shape)
    )
    nir = rng.uniform(0, 0.5, shape)
    swir = np.where(kind == 2, rng.uniform(0, 0.1, shape), rng.uniform(0, 0.4, shape))
    return tuple(a.astype(np.float32) for a in (blue, green, nir, swir))


def test_masked_median_is_nanmedian() -> None:
    """Even and odd counts (mean of the two middle values), a single value, none."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 12)).astype(np.float32)
    valid = rng.random((400, 12)) > 0.4
    valid[0] = False
    valid[1] = False
    valid[1, 3] = True
    valid[2] = True
    got = masked_median(torch.from_numpy(x), torch.from_numpy(valid)).numpy()[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices: no data
        want = np.nanmedian(np.where(valid, x, np.nan), axis=-1)
    some = valid.any(-1)
    np.testing.assert_array_equal(got[some], want[some])
    assert got[0] == 0.0 and got[1] == x[1, 3]


@pytest.mark.parametrize("snow", [True, False])
def test_flags_match_the_numpy_reference(snow: bool) -> None:
    """``cloud_snow_flags`` is the report's rule, exactly; missing months never flag."""
    rng = np.random.default_rng(1)
    shape = (300, 7, 12)
    blue, green, nir, swir = random_reflectances(rng, shape)
    valid = rng.random(shape) > 0.2
    valid[:5] = False
    want = reference_flags(blue, green, nir, swir, valid, snow)
    got = cloud_snow_flags(
        torch.from_numpy(blue),
        torch.from_numpy(green),
        torch.from_numpy(nir),
        torch.from_numpy(swir),
        torch.from_numpy(valid),
        snow=snow,
    ).numpy()
    np.testing.assert_array_equal(got, want)
    assert 0.05 < want[valid].mean() < 0.8
    assert not got[~valid].any()
    if not snow:
        snowy = reference_flags(blue, green, nir, swir, valid, True)
        assert (snowy & ~got).any() and not (got & ~snowy).any()


def assembler() -> GpuBatchAssembler:
    """The v1.3 masking on the test modalities."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    return GpuBatchAssembler(layouts, 0.5, 0.5, 0.5)


@pytest.mark.parametrize("name", OPTICAL)
def test_assembler_flags_undo_the_normalization(name: str) -> None:
    """Normalized values (MISSING where missing) -> the rule on the reflectances."""
    rng = np.random.default_rng(2)
    refl_scale, refl_offset, bands = CLOUD_SNOW_BANDS[name]
    order = Modality.get(name).band_order
    shape = (64, 3, 3, 12)
    refl = dict(zip(("blue", "green", "nir", "swir"), random_reflectances(rng, shape)))
    raw = rng.uniform(0, 3000, size=(*shape, len(order)))
    for key, band in bands.items():
        raw[..., order.index(band)] = (refl[key] - refl_offset) / refl_scale
    lo, hi = normalization_bounds(name)
    x = ((raw - lo) / (hi - lo)).astype(np.float32)
    valid = rng.random(shape) > 0.25
    x = np.where(valid[..., None], x, np.float32(MISSING_VALUE))
    got = assembler().cloud_snow_flags(name, torch.from_numpy(x)).numpy()
    back = {
        key: (raw[..., order.index(band)] * refl_scale + refl_offset).astype(np.float32)
        for key, band in bands.items()
    }
    want = reference_flags(
        back["blue"], back["green"], back["nir"], back["swir"], valid
    )
    # float32 normalization round trip: only values within ~1e-6 of a threshold flip.
    assert (got != want).mean() < 1e-3
    assert 0.05 < want[valid].mean() < 0.8 and not got[~valid].any()


# ------------------------------------------------------------------ the module


def assembled(module: Any, loader: Any, seed: int = 0) -> tuple[Any, Any]:
    """One loader batch assembled and masked by the module's assembler."""
    data = next(iter(loader)).data
    torch.manual_seed(seed)
    sample = module._assembler(
        data.raw,
        data.col0,
        data.slots,
        data.valid_mt,
        data.present,
        data.timestamps,
        patch_size=data.bucket.patch_size,
        grid=data.bucket.grid,
    )
    return sample, data.bucket


def reference_cell_flags(
    x: np.ndarray, name: str, ps: int, offsets: np.ndarray | None
) -> np.ndarray:
    """``[B, h, w, T]`` flags of each cell's target pixel (drawn, or the majority)."""
    lo, hi = normalization_bounds(name)
    refl_scale, refl_offset, bands = CLOUD_SNOW_BANDS[name]
    order = Modality.get(name).band_order
    valid = x[..., 0] != MISSING_VALUE
    raw = x.astype(np.float64) * (hi - lo) + lo

    def band(key: str) -> np.ndarray:
        return (raw[..., order.index(bands[key])] * refl_scale + refl_offset).astype(
            np.float32
        )

    flags = reference_flags(
        band("blue"), band("green"), band("nir"), band("swir"), valid
    )
    b, height, width, t = flags.shape
    h, w = height // ps, width // ps
    if offsets is not None:
        rows = np.arange(h)[None, :, None] * ps + offsets[..., 0]
        cols = np.arange(w)[None, None, :] * ps + offsets[..., 1]
        return flags[np.arange(b)[:, None, None], rows, cols]
    return flags.reshape(b, h, ps, w, ps, t).mean((2, 4)) >= 0.5


@pytest.mark.parametrize(
    ("bucket", "pixel"),
    [
        (LeanBucket(2, 3, 5, 1), True),
        (LeanBucket(1, 4, 6, 1), True),
        (LeanBucket(2, 3, 5, 1), False),
    ],
)
def test_flagged_decode_tokens_become_target_only(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    pixel: bool,
) -> None:
    """Exactly the flagged DECODER tokens of S2/Landsat turn TARGET_ENCODER_ONLY.

    With pixel targets the flag is the drawn pixel's, at patch size 1 the cell's,
    with patch targets the patch majority. Everything else is untouched; the pixel
    masks stay constant over each patch; the metric is the dropped share.
    """
    module, loader = tiny_lean_module(
        compact_dir, bucket, 8, drop_cloudy_targets="cloud_snow"
    )
    sample, bucket = assembled(module, loader)
    ps, g = bucket.patch_size, bucket.grid
    offsets = (
        sample_pixel_offsets(sample.batch_size, (g, g), ps, torch.device("cpu"))
        if pixel and ps > 1
        else None
    )
    out, metrics = module._restrict_decode_targets(sample, offsets, ps)
    assert set(metrics) == {"lean/cloudy_targets"}
    some_dropped = False
    for name in MODALITIES:
        mask_name = f"{name}_mask"
        before, after = getattr(sample, mask_name), getattr(out, mask_name)
        assert torch.equal(getattr(out, name), getattr(sample, name))
        if name not in OPTICAL:
            assert after is before, name
            continue
        tok_b, tok_a = before[:, ::ps, ::ps], after[:, ::ps, ::ps]
        b, h, w, t, nb = tok_a.shape
        assert torch.equal(
            after,
            tok_a[:, :, None, :, None]
            .expand(b, h, ps, w, ps, t, nb)
            .reshape(before.shape),
        )
        flags = reference_cell_flags(
            getattr(sample, name).numpy(),
            name,
            ps,
            None if offsets is None else offsets.numpy(),
        )
        drop = (tok_b == DEC).numpy() & flags[..., None]
        want = np.where(drop, TGT, tok_b.numpy())
        np.testing.assert_array_equal(tok_a.numpy(), want)
        share = drop.sum() / max((tok_b == DEC).sum().item(), 1)
        torch.testing.assert_close(
            metrics["lean/cloudy_targets"][name].float(),
            torch.tensor(share, dtype=torch.float32),
        )
        some_dropped |= bool(drop.any())
    # The fixture's random Sentinel-2 values are often "cloudy".
    assert some_dropped


def test_off_returns_the_batch(compact_dir: Path) -> None:  # noqa: F811
    """Off (default): the hook hands back the same batch and no metrics."""
    module, loader = tiny_lean_module(compact_dir, LeanBucket(2, 3, 5, 1), 4)
    assert module.drop_cloudy_targets == "off"
    sample, _ = assembled(module, loader)
    out, metrics = module._restrict_decode_targets(sample, None, 2)
    assert out is sample and metrics is None
    with pytest.raises(ValueError):
        tiny_lean_module(
            compact_dir, LeanBucket(2, 3, 5, 1), 4, drop_cloudy_targets="snow"
        )


@pytest.mark.parametrize("bucket", [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 3, 1)])
def test_nothing_flagged_is_the_default_step(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On with no flags: bitwise the default step (losses, gradients, random stream).

    So the option changes training only through the tokens it drops. With the real
    flags the loss changes; ``off`` given explicitly is the default.
    """
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    plain, cloudy, batch = lean_pair(
        compact_dir, bucket, "v13", drop_cloudy_targets="cloud_snow", **flags
    )
    _, off, _ = lean_pair(compact_dir, bucket, "v13", drop_cloudy_targets="off")
    _, base, _ = lean_pair(compact_dir, bucket, "v13", **flags)
    out_p, grads_p = step(base, batch)
    out_c, grads_c = step(cloudy, batch)
    names_p, names_c = base._states[0].metric_names, cloudy._states[0].metric_names
    assert "lean/cloudy_targets/sentinel2_l2a" in names_c
    assert not any(n.startswith("lean/cloudy") for n in names_p)
    real = dict(zip(names_c, out_c))
    assert float(real["lean/cloudy_targets/sentinel2_l2a"]) > 0
    assert not torch.equal(real[names_p[0]], out_p[0])

    assembler = cloudy._assembler
    assert assembler is not None
    monkeypatch.setattr(
        assembler,
        "cloud_snow_flags",
        lambda name, x, snow=True: torch.zeros(x.shape[:-1], dtype=torch.bool),
    )
    out_n, grads_n = step(cloudy, batch)
    none = dict(zip(names_c, out_n))
    for i, name in enumerate(names_p):
        assert torch.equal(none[name], out_p[i]), name
    assert float(none["lean/cloudy_targets/sentinel2_l2a"]) == 0.0
    for a, b in zip(grads_p, grads_n):
        assert torch.equal(a, b)
    out_plain, grads_plain = step(plain, batch)
    out_off, grads_off = step(off, batch)
    assert torch.equal(out_plain, out_off)
    for a, b in zip(grads_plain, grads_off):
        assert torch.equal(a, b)
    del grads_c


def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """With the exact flags and compile_glue: the eager step's numbers.

    The hook has no random draw; the pixel offsets it reads stay eager.
    """
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {
        "skip_unused_tokens": True,
        "supervision_direct": True,
        "glue_rewrites": True,
        "drop_cloudy_targets": "cloud_snow",
    }
    _, compiled, batch = lean_pair(
        compact_dir, bucket, "v13", **flags, compile_glue=True
    )
    _, plain, _ = lean_pair(compact_dir, bucket, "v13", **flags)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_recipe_reads_the_env(
    monkeypatch: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_LEAN_DROP_CLOUDY_TARGETS: unset/0 off, 1/cloud_snow, cloud; others fail."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    monkeypatch.delenv("FR_LEAN_DROP_CLOUDY_TARGETS", raising=False)
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.drop_cloudy_targets == "off"
    for value, want in [
        ("0", "off"),
        ("1", "cloud_snow"),
        ("cloud_snow", "cloud_snow"),
        ("cloud", "cloud"),
    ]:
        monkeypatch.setenv("FR_LEAN_DROP_CLOUDY_TARGETS", value)
        assert (
            lc.build_train_module_config(common, 128, 2e-4, 100).drop_cloudy_targets
            == want
        )
    monkeypatch.setenv("FR_LEAN_DROP_CLOUDY_TARGETS", "snow")
    with pytest.raises(ValueError):
        lc.build_train_module_config(common, 128, 2e-4, 100)


# ------------------------------------------------------------------ same-month negatives


def same_month_module(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    threshold: float | None,
    **flags: Any,
) -> tuple[Any, Any]:
    """The tiny v13 lean module (as ``lean_pair``) with the loss's same-month option."""
    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.train.loss import LossConfig
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )
    from tests.unit.train.test_lean import make_loader

    common = lean_bench.common_components("same_month_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    if threshold is not None:
        loss = dict(fields["loss_config"].loss_config)
        loss["same_month_threshold"] = threshold
        fields["loss_config"] = LossConfig(loss_config=loss)
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    loader = make_loader(compact_dir, [bucket], batch=4)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, next(iter(loader))


def test_same_month_metrics_and_compile_glue(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """The step logs the same-month statistics; compile_glue gives the eager numbers.

    A low threshold so that the fixture's random targets have same-month "duplicates";
    both options on, with the exact flags.
    """
    bucket = LeanBucket(1, 4, 3, 1)
    flags = {
        "skip_unused_tokens": True,
        "supervision_direct": True,
        "glue_rewrites": True,
        "drop_cloudy_targets": "cloud_snow",
    }
    plain, batch = same_month_module(compact_dir, bucket, 0.2, **flags)
    compiled, _ = same_month_module(
        compact_dir, bucket, 0.2, compile_glue=True, **flags
    )
    off, _ = same_month_module(compact_dir, bucket, None, **flags)
    names = plain._states[0].metric_names
    assert names == compiled._states[0].metric_names
    stat_names = [n for n in names if n.startswith("pd_same_month/")]
    assert sorted(stat_names) == sorted(
        f"pd_same_month/{k}/{m}"
        for k in ("masked_negatives", "skipped_rows")
        for m in MT
    )
    assert not any(n.startswith("pd_same_month/") for n in off._states[0].metric_names)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    out_off, _ = step(off, batch)
    values = dict(zip(names, out_a))
    assert float(values["pd_same_month/masked_negatives/sentinel2_l2a"]) > 0
    assert not torch.equal(out_a[0], out_off[0])
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)
