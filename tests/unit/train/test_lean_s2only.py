"""Tests of the lean path's opt-in S2-only encoder dropout (CPU)."""

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.train.lean.buckets import (
    EncodableUnit,
    LeanBucket,
    token_bounds,
)
from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MAPS,
    MODALITIES,
    MT,
    compact_dir,
    random_validity,
    tiny_lean_module,
    tokenization,
)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    lean_pair,
    step,
)

ENC, TGT, DEC, MIS = 0, 1, 2, 3
S2 = "sentinel2_l2a"
OTHERS = [n for n in MT if n != S2]
FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"


def assembler(p: float = 0.0) -> GpuBatchAssembler:
    """The v1.3 masking on the test modalities, with S2-only probability ``p``."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    if p == 0.0:
        return GpuBatchAssembler(layouts, 0.5, 0.5, 0.5)
    return GpuBatchAssembler(layouts, 0.5, 0.5, 0.5, encoder_subset_prob=p)


def masks_from_seed(
    asm: GpuBatchAssembler, valid: dict[str, torch.Tensor], grid: int, t: int, seed: int
) -> dict[str, torch.Tensor]:
    """The assembler's token masks, drawn from ``seed``."""
    torch.manual_seed(seed)
    return asm.token_masks(valid, grid, t)


def subset_draw(batch: int, grid: int, t: int, seed: int, p: float) -> torch.Tensor:
    """[B] the samples a seed draws for S2-only (before the S2-data condition)."""
    torch.manual_seed(seed)
    draws = GpuBatchAssembler._draw_mask_randoms(
        batch, t, len(MT), t * grid * grid, torch.device("cpu"), encoder_subset=True
    )
    return draws[4] < p


def encodes(masks: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """[B] whether any token of ``name`` is ONLINE_ENCODER."""
    return (masks[name] == ENC).flatten(1).any(1)


def check_bounds(masks: dict[str, torch.Tensor], grid: int, t: int) -> None:
    """The bucket's static bounds hold for every sample."""
    bounds = token_bounds(
        LeanBucket(1, grid, t),
        [EncodableUnit(n, 0, True) for n in MT],
        {n: (1, 1) for n in MAPS},
        0.5,
        0.5,
        pad_multiple=1,
    )
    enc = sum((masks[n] == ENC).flatten(1).sum(1) for n in MODALITIES)
    dec = sum((masks[n] == DEC).flatten(1).sum(1) for n in MODALITIES)
    assert int(enc.max()) <= bounds.encoder
    assert int(dec.max()) <= bounds.decoder
    for name in MODALITIES:
        decoded = (masks[name] == DEC).flatten(1).sum(1)
        assert int(decoded.max()) <= bounds.decoded_per_modality[name]
    for name in MT:
        per_bandset = (masks[name] == ENC).flatten(1, -2).sum(1)
        assert int(per_bandset.max()) <= bounds.encoded_per_bandset[name]


def check_unit_follows_rules(
    mask: torch.Tensor, valid: torch.Tensor, grid: int, t: int, role: str
) -> None:
    """One sample's band set ``[grid, grid, t, 1]``: its role's random fill or timesteps.

    ``role``: ``"encode"`` (``int(N/2)`` ENC tokens, or whole timesteps), ``"decode"``
    (the same with DEC), or ``"dropped"`` (an encode-role band set of an S2-only
    sample: every valid token TARGET_ENCODER_ONLY).
    """
    cells = grid * grid
    m = mask.reshape(cells, t)
    n = int(valid.sum()) * cells
    assert int((m == MIS).sum()) == cells * t - n
    n_enc, n_dec = int((m == ENC).sum()), int((m == DEC).sum())
    if role == "dropped":
        assert n_enc == 0 and n_dec == 0 and int((m == TGT).sum()) == n
        return
    whole = all(len(set(m[:, j].tolist())) == 1 for j in range(t))
    count = n_enc if role == "encode" else n_dec
    other = n_dec if role == "encode" else n_enc
    assert other == 0
    assert count == n // 2 or (whole and count > 0 and count % cells == 0)


def test_off_is_the_default_masks_and_draws() -> None:
    """P = 0: the default assembler's masks, and exactly its four draws."""
    grid, t, batch = 3, 5, 64
    valid = random_validity(batch, t, np.random.default_rng(0))
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    default = GpuBatchAssembler(layouts, 0.5, 0.5, 0.5)
    off = GpuBatchAssembler(layouts, 0.5, 0.5, 0.5, encoder_subset_prob=0.0)
    assert not hasattr(off, "_unit_kept")
    a = masks_from_seed(default, valid, grid, t, 3)
    after_a = torch.rand(4)
    b = masks_from_seed(off, valid, grid, t, 3)
    after_b = torch.rand(4)
    for name in MODALITIES:
        assert torch.equal(a[name], b[name]), name
    assert torch.equal(after_a, after_b)
    # The RNG advanced by the four mask draws only.
    torch.manual_seed(3)
    GpuBatchAssembler._draw_mask_randoms(
        batch, t, len(MT), t * grid * grid, torch.device("cpu")
    )
    assert torch.equal(torch.rand(4), after_a)


@pytest.mark.parametrize(("grid", "t"), [(3, 6), (2, 1), (4, 12), (1, 4)])
def test_p1_encoder_sees_only_s2(grid: int, t: int) -> None:
    """P = 1: no S1/Landsat encoder token in any sample with S2 data; rules and bounds."""
    batch = 400
    rng = np.random.default_rng(grid * 10 + t)
    valid = random_validity(batch, t, rng)
    seed = 11
    masks = masks_from_seed(assembler(1.0), valid, grid, t, seed)
    base = masks_from_seed(assembler(0.0), valid, grid, t, seed)
    has_s2 = valid[S2].any(1)
    assert has_s2.any() and (~has_s2).any()
    # S2 always encodes; no other modality does.
    assert encodes(masks, S2)[has_s2].all()
    for name in OTHERS:
        assert not encodes(masks, name)[has_s2].any(), name
    # Samples without S2 data: the masks of the default (same seed, same draws).
    for name in MODALITIES:
        assert torch.equal(masks[name][~has_s2], base[name][~has_s2]), name
    # The decode-only maps are as usual.
    for name in MAPS:
        assert torch.equal(masks[name], base[name]), name
    check_bounds(masks, grid, t)
    cells = grid * grid
    n_present = sum(valid[n].any(1).long() for n in MT)
    for b in torch.nonzero(has_s2).flatten().tolist():
        if cells * int(valid[S2][b].sum()) > 1:
            check_unit_follows_rules(masks[S2][b], valid[S2][b], grid, t, "encode")
        decode_units = 0
        for name in OTHERS:
            n = cells * int(valid[name][b].sum())
            if n == 0:
                assert (masks[name][b] == MIS).all()
                continue
            is_decode = bool((masks[name][b] == DEC).any())
            decode_units += is_decode
            if n > 1:
                role = "decode" if is_decode else "dropped"
                check_unit_follows_rules(masks[name][b], valid[name][b], grid, t, role)
        if cells > 1:
            # As many decode roles as without the option: S2 encodes, then the rest.
            n = int(n_present[b])
            assert decode_units == n - math.ceil(n * 0.5)


@pytest.mark.parametrize("p", [0.25, 0.6])
def test_per_sample_rate_and_untouched_samples(p: float) -> None:
    """0 < p < 1: the drawn share of samples is S2-only; the others are unchanged."""
    grid, t, batch = 2, 4, 20000
    seed = 5
    # Every modality present: without the option every sample encodes S1 or Landsat.
    valid = random_validity(batch, t, np.random.default_rng(1), full=True)
    masks = masks_from_seed(assembler(p), valid, grid, t, seed)
    base = masks_from_seed(assembler(0.0), valid, grid, t, seed)
    s2_only = (
        encodes(masks, S2) & ~encodes(masks, OTHERS[0]) & ~encodes(masks, OTHERS[1])
    )
    assert not (
        encodes(base, S2) & ~encodes(base, OTHERS[0]) & ~encodes(base, OTHERS[1])
    ).any()
    rate = float(s2_only.float().mean())
    assert abs(rate - p) < 4 * math.sqrt(p * (1 - p) / batch), rate
    # Exactly the drawn samples, and every other sample has the default's masks.
    drawn = subset_draw(batch, grid, t, seed, p)
    assert torch.equal(s2_only, drawn)
    for name in MODALITIES:
        assert torch.equal(masks[name][~drawn], base[name][~drawn]), name
    check_bounds(masks, grid, t)
    # With partly missing data: the drawn samples with S2 data, and only those.
    valid = random_validity(batch, t, np.random.default_rng(2))
    masks = masks_from_seed(assembler(p), valid, grid, t, seed)
    base = masks_from_seed(assembler(0.0), valid, grid, t, seed)
    changed = torch.zeros(batch, dtype=torch.bool)
    for name in MT:
        changed |= (masks[name] != base[name]).flatten(1).any(1)
    drawn = subset_draw(batch, grid, t, seed, p) & valid[S2].any(1)
    assert not changed[~drawn].any()
    for name in OTHERS:
        assert not encodes(masks, name)[drawn].any()
    check_bounds(masks, grid, t)


def test_settings_are_checked() -> None:
    """A probability outside [0, 1], or a kept modality that is not encodable, fails."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    for p in (-0.1, 1.5):
        with pytest.raises(ValueError):
            GpuBatchAssembler(layouts, 0.5, 0.5, 0.5, encoder_subset_prob=p)
    with pytest.raises(ValueError):
        GpuBatchAssembler(
            layouts, 0.5, 0.5, 0.5, encoder_subset_prob=0.5, encoder_subset=["cdl"]
        )
    no_s2 = build_layouts(
        [n for n in MODALITIES if n != S2], OTHERS, MAPS, tokenization(), []
    )
    GpuBatchAssembler(no_s2, 0.5, 0.5, 0.5)  # off: no check
    with pytest.raises(ValueError):
        GpuBatchAssembler(no_s2, 0.5, 0.5, 0.5, encoder_subset_prob=0.5)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_lean_module_steps_with_s2_only(
    compact_dir: Path,  # noqa: F811
    p: float,
    highest_precision: None,  # noqa: F811
) -> None:
    """The lean step with the option: finite, logs the S2-only share (only when on)."""
    bucket = LeanBucket(2, 3, 5, 1)
    module, loader = tiny_lean_module(compact_dir, bucket, 6, s2_only_prob=p)
    assert module.s2_only_prob == p
    assert module._assembler is not None
    assert module._assembler.encoder_subset_prob == p
    out = module.run_lean_step(next(iter(loader)))
    assert torch.isfinite(out).all()
    names = module._states[0].metric_names
    assert names[0].startswith("train/")
    if p == 0.0:
        assert "lean/encoder_s2_only" not in names
        return
    share = float(out[names.index("lean/encoder_s2_only")])
    assert 0.0 < share <= 1.0


def test_s2_only_with_skip_unused_and_compile_glue(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """The option with the exact flags, and compile_glue: same draws and math.

    The S2-only draw is one of the mask draws, which compile_glue leaves to eager
    code, so the compiled glue gives the eager step's losses and gradients.
    """
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    plain, compiled, batch = lean_pair(
        compact_dir, bucket, "v13", **flags, s2_only_prob=0.5, compile_glue=True
    )
    _, plain, _ = lean_pair(compact_dir, bucket, "v13", **flags, s2_only_prob=0.5)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    names = plain._states[0].metric_names
    assert "lean/encoder_s2_only" in names
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_recipe_reads_fr_lean_s2only_p(
    monkeypatch: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_LEAN_S2ONLY_P sets the train module's s2_only_prob (unset: 0, off)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    monkeypatch.delenv("FR_LEAN_S2ONLY_P", raising=False)
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.s2_only_prob == 0.0
    monkeypatch.setenv("FR_LEAN_S2ONLY_P", "0.25")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.s2_only_prob == 0.25
