"""Tests of the lean path's opt-in target and masking options (CPU).

``time_block`` (``FR_LEAN_TIME_BLOCK``, season-block time masking) and
``target_s1_multilook`` (``FR_TARGET_S1_MULTILOOK``, denoised Sentinel-1 targets).
``FR_PATCH_WHITEN=target`` is tested with the other model options in
``test_fr_model_options.py``.
"""

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.nn.pixel_targets import multilook_db
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from olmoearth_pretrain.train.lean.gpu_batch import (
    GpuBatchAssembler,
    build_layouts,
    normalization_bounds,
)
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MAPS,
    MODALITIES,
    MT,
    compact_dir,
    random_validity,
    tiny_lean_module,
    tokenization,
)
from tests.unit.train.test_lean_s2only import check_bounds
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    lean_pair,
    step,
)

ENC, TGT, DEC, MIS = 0, 1, 2, 3
S1 = "sentinel1"
FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"


def assembler(time_block: int = 0, s2_only: float = 0.0) -> GpuBatchAssembler:
    """The v1.3 masking on the test modalities with the options."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    kwargs: dict[str, Any] = {}
    if time_block:
        kwargs["time_block"] = time_block
    if s2_only:
        kwargs["encoder_subset_prob"] = s2_only
    return GpuBatchAssembler(layouts, 0.5, 0.5, 0.5, **kwargs)


def masks_from_seed(
    asm: GpuBatchAssembler, valid: dict[str, torch.Tensor], grid: int, t: int, seed: int
) -> dict[str, torch.Tensor]:
    """The assembler's token masks, drawn from ``seed``."""
    torch.manual_seed(seed)
    return asm.token_masks(valid, grid, t)


def time_roles(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """A band set's ``[B?, grid, grid, T, 1]`` mask -> (encoded, decoded) ``[T]`` bools.

    None unless the band set is masked by whole timesteps (every cell of a timestep
    has the same value).
    """
    per_t = mask[..., 0].flatten(0, -2)  # [cells, T]
    if not (per_t == per_t[:1]).all():
        return None
    row = per_t[0]
    return row == ENC, row == DEC


def runs(flags: list[bool]) -> list[int]:
    """Lengths of the runs of consecutive True values."""
    out, run = [], 0
    for f in flags:
        if f:
            run += 1
        elif run:
            out.append(run)
            run = 0
    if run:
        out.append(run)
    return out


# ------------------------------------------------------------------ time blocks


@pytest.mark.parametrize("s2_only", [0.0, 0.5])
def test_time_block_off_is_the_default_masks_and_draws(s2_only: float) -> None:
    """K = 0: the masks and RNG stream of the assembler without the option."""
    grid, t, batch = 3, 6, 64
    valid = random_validity(batch, t, np.random.default_rng(0))
    default = assembler(0, s2_only)
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    off = GpuBatchAssembler(
        layouts, 0.5, 0.5, 0.5, encoder_subset_prob=s2_only, time_block=0
    )
    a = masks_from_seed(default, valid, grid, t, 3)
    after_a = torch.rand(4)
    b = masks_from_seed(off, valid, grid, t, 3)
    after_b = torch.rand(4)
    for name in MODALITIES:
        assert torch.equal(a[name], b[name]), name
    assert torch.equal(after_a, after_b)


@pytest.mark.parametrize("k", [1, 2, 3, 6])
def test_full_year_decodes_alternating_blocks(k: int) -> None:
    """12 months with data, 2k | 12: decode exactly the months of one phase of k-blocks.

    The other draws are those of the default: the random-fill samples, every band
    set's role and every per-unit token count are the default's; only which months of
    a time-masked sample decode changes. Every month decodes half the time.
    """
    grid, t, batch = 2, 12, 2000
    valid = random_validity(batch, t, np.random.default_rng(1), full=True)
    blocks = masks_from_seed(assembler(k), valid, grid, t, 7)
    base = masks_from_seed(assembler(0), valid, grid, t, 7)
    patterns = []
    for off in range(2 * k):
        patterns.append(torch.tensor([(i + off) % (2 * k) >= k for i in range(t)]))
    decoded_months = torch.zeros(t)
    time_samples = 0
    for name in MODALITIES:
        for value in (ENC, TGT, DEC, MIS):
            assert torch.equal(
                (blocks[name] == value).flatten(1).sum(1),
                (base[name] == value).flatten(1).sum(1),
            ), (name, value)
    for b in range(batch):
        roles = [time_roles(blocks[name][b]) for name in MT]
        base_roles = [time_roles(base[name][b]) for name in MT]
        if any(r is None for r in roles):
            # A random-fill sample: untouched.
            assert all(r is None for r in base_roles)
            for name in MODALITIES:
                assert torch.equal(blocks[name][b], base[name][b])
            continue
        time_samples += 1
        decoded = torch.zeros(t, dtype=torch.bool)
        encoded = torch.zeros(t, dtype=torch.bool)
        for r in roles:
            assert r is not None
            encoded |= r[0]
            decoded |= r[1]
        # A sample has one set of encode months and one of decode months.
        assert int(encoded.sum()) == 6 and int(decoded.sum()) == 6
        assert not (encoded & decoded).any()
        assert any(torch.equal(decoded, p) for p in patterns), decoded.tolist()
        decoded_months += decoded.float()
    assert time_samples > batch // 3
    share = decoded_months / time_samples
    assert ((share - 0.5).abs() < 5 * math.sqrt(0.25 / time_samples)).all(), share


@pytest.mark.parametrize("t", [2, 4, 6, 7, 8, 12])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_block_keys_keep_counts_and_choose_blocks(t: int, k: int) -> None:
    """Any window, missing months: the same counts, and the months the rule picks.

    Decoded: the decode-block months (phase >= k) when they are enough, the last ones
    of a block encoded first; otherwise all of them plus the encode-block months with
    the lowest phases (those right after a decode block).
    """
    rng = np.random.default_rng(t * 10 + k)
    batch = 3000
    steps = torch.arange(t)
    for full in (True, False):
        present = torch.from_numpy(rng.random((batch, t)) > (0.0 if full else 0.25))
        torch.manual_seed(t + k)
        draw_time = torch.rand(batch, t)
        draw_phase = torch.rand(batch)
        keys = GpuBatchAssembler._time_block_keys(draw_time, draw_phase, k)
        assert ((keys >= 0) & (keys < 1)).all()
        rank = GpuBatchAssembler._ranks(torch.where(present, keys, 2.0))
        n_t = present.sum(-1)
        n_enc = torch.ceil(n_t.double() * 0.5).long()
        encode = present & (rank < n_enc[:, None])
        decode = present & ~encode
        assert torch.equal(encode.sum(-1), n_enc)
        assert torch.equal(decode.sum(-1), n_t - n_enc)
        off = (draw_phase * 2 * k).long().clamp(max=2 * k - 1)
        phase = (steps[None, :] + off[:, None]) % (2 * k)
        block = present & (phase >= k)
        for b in range(batch):
            d, blk, ph = decode[b], block[b], phase[b]
            if int(blk.sum()) >= int(d.sum()):
                assert not (d & ~blk).any()
                # Within the blocks, the decoded months are the earliest positions.
                kept, dropped = ph[d], ph[blk & ~d]
                if len(dropped) and len(kept):
                    assert int(kept.max()) <= int(dropped.min())
            else:
                assert not (blk & ~d).any()
                extra = ph[d & ~blk]
                rest = ph[present[b] & ~blk & ~d]
                if len(rest):
                    assert int(extra.max()) <= int(rest.min())
        if full and t == 12 and 12 % (2 * k) == 0:
            assert torch.equal(decode, block)
            lengths = [r for row in decode.tolist() for r in runs(row)]
            assert set(lengths) <= set(range(1, k + 1))


@pytest.mark.parametrize(("grid", "t"), [(3, 6), (2, 1), (4, 12), (1, 4), (5, 7)])
def test_time_block_bounds_hold_with_missing_data(grid: int, t: int) -> None:
    """Partly missing data: the static bucket bounds still hold (k = 3, with S2-only)."""
    valid = random_validity(600, t, np.random.default_rng(grid + t))
    for asm in (assembler(3), assembler(3, s2_only=0.5)):
        masks = masks_from_seed(asm, valid, grid, t, 9)
        check_bounds(masks, grid, t)
        for name in MT:
            missing = ~valid[name][:, None, None, :, None].expand_as(masks[name])
            assert torch.equal(masks[name] == MIS, missing), name


def test_time_block_is_drawn_after_the_other_draws() -> None:
    """The phase is one more [B] draw after the four (and the S2-only one)."""
    batch, t, units, tokens = 5, 4, 3, 16
    torch.manual_seed(0)
    plain = GpuBatchAssembler._draw_mask_randoms(
        batch, t, units, tokens, torch.device("cpu"), encoder_subset=True
    )
    torch.manual_seed(0)
    both = GpuBatchAssembler._draw_mask_randoms(
        batch, t, units, tokens, torch.device("cpu"), True, True
    )
    assert len(both) == len(plain) + 1 and both[-1].shape == (batch,)
    for a, b in zip(plain, both):
        assert torch.equal(a, b)


def test_settings_are_checked() -> None:
    """Negative block sizes and even or non-positive multilook windows fail."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    with pytest.raises(ValueError):
        GpuBatchAssembler(layouts, 0.5, 0.5, 0.5, time_block=-1)
    x = torch.zeros(1, 4, 4, 1, 2)
    lo, hi = torch.zeros(2), torch.ones(2)
    for k in (0, 2):
        with pytest.raises(ValueError):
            multilook_db(x, k, lo, hi)


# ------------------------------------------------------------------ multilook


def reference_multilook(
    x: np.ndarray, k: int, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """Loop reference: mean linear power over the edge-replicated k x k window."""
    b, h, w, t, c = x.shape
    r = k // 2
    out = x.copy()
    valid = x != MISSING_VALUE
    power = np.where(valid, 10 ** ((x * (hi - lo) + lo) / 10), 0.0)
    for i in range(h):
        for j in range(w):
            rows = np.clip(np.arange(i - r, i + r + 1), 0, h - 1)
            cols = np.clip(np.arange(j - r, j + r + 1), 0, w - 1)
            win_p = power[:, rows][:, :, cols]  # [B, k, k, T, C]
            win_v = valid[:, rows][:, :, cols]
            mean = win_p.sum((1, 2)) / np.maximum(win_v.sum((1, 2)), 1)
            db = 10 * np.log10(np.maximum(mean, 1e-10))
            out[:, i, j] = np.where(valid[:, i, j], (db - lo) / (hi - lo), x[:, i, j])
    return out


@pytest.mark.parametrize("k", [3, 5])
def test_multilook_matches_reference(k: int) -> None:
    """Linear-power k x k mean with edge replication; missing slots kept; k = 1 no-op."""
    lo, hi = (np.asarray(v, dtype=np.float64) for v in normalization_bounds(S1))
    rng = np.random.default_rng(k)
    # dB values around the data's: VV ~ -12, VH ~ -18, with exponential speckle.
    db = np.stack(
        [
            -12 + 10 * np.log10(rng.exponential(size=(2, 7, 6, 3))),
            -18 + 10 * np.log10(rng.exponential(size=(2, 7, 6, 3))),
        ],
        -1,
    )
    x = ((db - lo) / (hi - lo)).astype(np.float32)
    x[1, :, :, 1] = MISSING_VALUE  # a missing timestep
    got = multilook_db(
        torch.from_numpy(x), k, torch.tensor(lo).float(), torch.tensor(hi).float()
    )
    want = reference_multilook(x.astype(np.float64), k, lo, hi)
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-4, atol=1e-5)
    assert (got[1, :, :, 1] == MISSING_VALUE).all()
    # Speckle down: the spatial variance of a band drops.
    assert float(got[0, ..., 0, 0].var()) < 0.5 * float(
        torch.from_numpy(x)[0, ..., 0, 0].var()
    )
    # A constant field is unchanged; k = 1 is the identity.
    flat = torch.full((1, 5, 5, 2, 2), 0.4)
    torch.testing.assert_close(
        multilook_db(flat, k, torch.tensor(lo).float(), torch.tensor(hi).float()), flat
    )
    assert multilook_db(flat, 1, torch.zeros(2), torch.ones(2)) is flat


def capture_inputs(module: Any) -> dict[str, list[Any]]:
    """Record the encoder's and the target projection's input samples."""
    seen: dict[str, list[Any]] = {"encoder": [], "target": []}
    encoder, target = module.model.encoder, module.model.target_encoder
    enc_forward, tgt_forward = encoder.forward, target.forward

    def enc(x: Any, *args: Any, **kwargs: Any) -> Any:
        seen["encoder"].append(x)
        return enc_forward(x, *args, **kwargs)

    def tgt(x: Any, *args: Any, **kwargs: Any) -> Any:
        seen["target"].append(x)
        return tgt_forward(x, *args, **kwargs)

    encoder.forward = enc
    target.forward = tgt
    return seen


@pytest.mark.parametrize("bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 4, 3, 1)])
def test_multilook_only_changes_the_target_s1(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
) -> None:
    """Same seed: the encoder input is the same; the target's S1 alone is multilooked."""
    off, loader = tiny_lean_module(compact_dir, bucket, 6)
    on, _ = tiny_lean_module(compact_dir, bucket, 6, target_s1_multilook=3)
    batch = next(iter(loader))
    seen_off, seen_on = capture_inputs(off), capture_inputs(on)
    for module in (off, on):
        torch.manual_seed(5)
        out = module.run_lean_step(batch)
        assert torch.isfinite(out).all()
    enc_off, enc_on = seen_off["encoder"][0], seen_on["encoder"][0]
    tgt_off, tgt_on = seen_off["target"][0], seen_on["target"][0]
    for name, value in enc_off._asdict().items():
        if value is not None:
            assert torch.equal(getattr(enc_on, name), value), name
    changed = {
        name
        for name, value in tgt_off._asdict().items()
        if value is not None and not torch.equal(getattr(tgt_on, name), value)
    }
    assert changed == {S1}
    # The step's other targets and losses see the same batch: the masks agree.
    assert torch.equal(tgt_on.sentinel1_mask, tgt_off.sentinel1_mask)
    s1_off, s1_on = tgt_off.sentinel1, tgt_on.sentinel1
    missing = s1_off == MISSING_VALUE
    assert torch.equal(s1_on == MISSING_VALUE, missing)
    assert not torch.equal(s1_on[~missing], s1_off[~missing])


def test_multilook_is_not_shared_with_the_encoder_resize(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """glue_rewrites + multilook: the same step as the exact flags alone.

    At patch size 1 the encoder and the pixel target projection resize Sentinel-1 at
    the same key; the target must not take the encoder's (raw) resize.
    """
    bucket = LeanBucket(1, 4, 3, 1)
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    _, plain, batch = lean_pair(
        compact_dir, bucket, "v13", target_s1_multilook=3, **flags
    )
    _, glue, _ = lean_pair(
        compact_dir, bucket, "v13", target_s1_multilook=3, glue_rewrites=True, **flags
    )
    target = glue.model.target_encoder.patch_embeddings
    assert target.unshared_resize_modalities == frozenset({S1})
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(glue, batch)
    names = plain._states[0].metric_names
    for name, a, b in zip(names, out_a, out_b):
        torch.testing.assert_close(b, a, rtol=2e-5, atol=2e-6, msg=name)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
    # Sharing S1's resize would give the target the raw S1: a different loss.
    target.unshared_resize_modalities = frozenset()
    out_c, _ = step(glue, batch)
    assert not torch.allclose(out_c[0], out_a[0], rtol=1e-6, atol=0)


def test_options_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """Both options with the exact flags and compile_glue: the eager step's numbers.

    The block phase is a mask draw, which compile_glue leaves to eager code; the
    multilook is deterministic.
    """
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {
        "skip_unused_tokens": True,
        "supervision_direct": True,
        "glue_rewrites": True,
        "time_block": 2,
        "target_s1_multilook": 3,
    }
    _, compiled, batch = lean_pair(
        compact_dir, bucket, "v13", **flags, compile_glue=True
    )
    _, plain, _ = lean_pair(compact_dir, bucket, "v13", **flags)
    assert compiled._assembler is not None and compiled._assembler.time_block == 2
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_lean_module_steps_with_both_options(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """Defaults off; both on: the assembler and module carry them, the step is finite."""
    bucket = LeanBucket(2, 3, 5, 1)
    module, _ = tiny_lean_module(compact_dir, bucket, 6)
    assert module.time_block == 0 and module.target_s1_multilook == 1
    assert module._assembler is not None and module._assembler.time_block == 0
    assert module._s1_db_bounds is None
    module, loader = tiny_lean_module(
        compact_dir, bucket, 6, time_block=3, target_s1_multilook=5
    )
    assert module._assembler is not None and module._assembler.time_block == 3
    out = module.run_lean_step(next(iter(loader)))
    assert torch.isfinite(out).all()


def test_recipe_reads_the_env(
    monkeypatch: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_LEAN_TIME_BLOCK / FR_TARGET_S1_MULTILOOK set the module fields (unset: off)."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    monkeypatch.delenv("FR_LEAN_TIME_BLOCK", raising=False)
    monkeypatch.delenv("FR_TARGET_S1_MULTILOOK", raising=False)
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.time_block == 0 and config.target_s1_multilook == 1
    monkeypatch.setenv("FR_LEAN_TIME_BLOCK", "3")
    monkeypatch.setenv("FR_TARGET_S1_MULTILOOK", "3")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.time_block == 3 and config.target_s1_multilook == 3
