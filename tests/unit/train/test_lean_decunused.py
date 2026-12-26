"""Tests of the lean path's opt-in "decode the unused tokens" masking (CPU).

``FR_LEAN_DECODE_UNUSED=<f>`` (``decode_unused``) turns a fraction ``f`` of the valid
TARGET_ENCODER_ONLY tokens of the encodable band sets (S2 / S1 / Landsat) DECODER, from
the same encoder pass: ``temporal`` (encode-role band sets at their hidden timesteps),
``cross`` (decode-role band sets at the encoded timesteps) or ``both``.
``FR_LEAN_MAP_DECODE_FRAC=<g>`` (``map_decode_frac``) decodes a random fraction ``g`` of
each decode-only map's tokens. Off, the masks, the random stream, the bounds and the
steps are pinned to digests computed before the options existed.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.train.lean.buckets import (
    BUCKET_PRESETS,
    EncodableUnit,
    LeanBucket,
    TokenBounds,
    token_bounds,
)
from olmoearth_pretrain.train.lean.gpu_batch import (
    KIND_CROSS,
    KIND_ORIG,
    KIND_TEMPORAL,
    GpuBatchAssembler,
    build_layouts,
)
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec
from tests.unit.train.test_lean import (
    MAPS,
    MODALITIES,
    MT,
    random_validity,
    tokenization,
    write_compact_set,
)
from tests.unit.train.test_lean_allsensors import (
    C0_FLAGS,
    forced_batch,
    lean_modules,
    preset_loader,
)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    step,
)

ENC, TGT, DEC, MIS = 0, 1, 2, 3
S2 = "sentinel2_l2a"
KINDS = ("temporal", "cross", "both")
PRESET = "v13_like_wide2_all3"
FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"

# Off cases of the token masks: (grid, t, time_block, encoder_subset_prob, all_sensors).
OFF_MASK_CASES = [
    (4, 12, 0, 0.0, False),
    (4, 12, 0, 0.0, True),
    (4, 12, 3, 0.5, False),
    (4, 12, 2, 0.5, True),
    (3, 7, 0, 0.0, False),
    (3, 7, 0, 0.5, True),
    (1, 4, 0, 0.0, False),
    (1, 4, 3, 0.0, True),
    (2, 1, 0, 0.5, False),
    (16, 2, 0, 0.0, False),
]
# Off cases of the lean step on the C0 flags over the all-sensor preset's fixture sets:
# (bucket name, extra flags name).
OFF_STEP_CASES = [
    ("ps1_g4_t12_q1", "c0"),
    ("ps3_g8_t6_q3", "c0"),
    ("ps4_g4_t12_q1_f0.6_all", "c0"),
    ("ps4_g16_t2_q4_f0.25@wide", "c0"),
    ("ps2_g4_t12_q2", "c0_block3_s2only"),
    ("ps2_g4_t12_q2_f0.6_all", "c0_block3_s2only"),
]
# Intra-op threads of the step digests (see off_step_digests).
DIGEST_THREADS = 4
STEP_FLAGS: dict[str, dict[str, Any]] = {
    "c0": dict(C0_FLAGS),
    "c0_block3_s2only": {**C0_FLAGS, "time_block": 3, "s2_only_prob": 0.5},
}

# Digests from the code before the options existed (commit 753656e5a, the
# josiah/fast-recipe head this branch starts from), computed with the helpers below:
# the token masks and the draw after them per OFF_MASK_CASES entry, the bounds of every
# bucket of every preset (plus three extra buckets), and one lean step (metric names,
# values, named gradients; DIGEST_THREADS intra-op threads, full fp32 matmuls) per
# OFF_STEP_CASES entry.
GOLDEN_MASKS = {
    (4, 12, 0, 0.0, False): "4e78a4254a3662e0",
    (4, 12, 0, 0.0, True): "c0b166e19c680d2f",
    (4, 12, 3, 0.5, False): "0d70e1a0fc42aaac",
    (4, 12, 2, 0.5, True): "6637a830f08c0eef",
    (3, 7, 0, 0.0, False): "a6783fb9a43450b4",
    (3, 7, 0, 0.5, True): "5bbf5c186dd2bff7",
    (1, 4, 0, 0.0, False): "9a1fafe57fab84b8",
    (1, 4, 3, 0.0, True): "f55868ece09991cc",
    (2, 1, 0, 0.5, False): "6217c8fc73e548d6",
    (16, 2, 0, 0.0, False): "22d616aac3eb0594",
}
GOLDEN_BOUNDS = "3a0c4f86740dbe3e"
GOLDEN_STEPS = {
    ("ps1_g4_t12_q1", "c0"): "5989d329b901c471",
    ("ps3_g8_t6_q3", "c0"): "f61f8df35fcbb79c",
    ("ps4_g4_t12_q1_f0.6_all", "c0"): "33d910b70e51edde",
    ("ps4_g16_t2_q4_f0.25@wide", "c0"): "acad68397b46fa6f",
    ("ps2_g4_t12_q2", "c0_block3_s2only"): "2abc36888534fc37",
    ("ps2_g4_t12_q2_f0.6_all", "c0_block3_s2only"): "f8d27597212beb89",
}
# The options at their off values (a non-default kind too: it must not matter).
OFF_MODULE_OPTIONS: dict[str, Any] = {
    "decode_unused": 0.0,
    "decode_unused_kind": "temporal",
    "map_decode_frac": 1.0,
}


# ------------------------------------------------------------------ helpers


def assembler(
    time_block: int = 0,
    s2_only: float = 0.0,
    random_ratio: float = 0.5,
    **options: Any,
) -> GpuBatchAssembler:
    """The v1.3 masking on the test modalities with the options."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    return GpuBatchAssembler(
        layouts,
        0.5,
        0.5,
        random_ratio,
        encoder_subset_prob=s2_only,
        time_block=time_block,
        **options,
    )


def masks_digest(masks: dict[str, torch.Tensor], after: torch.Tensor) -> str:
    """Digest of token masks (names, shapes, values) and the next random draw."""
    h = hashlib.sha256()
    for name in sorted(masks):
        h.update(name.encode())
        h.update(str(tuple(masks[name].shape)).encode())
        h.update(masks[name].contiguous().numpy().tobytes())
    h.update(after.numpy().tobytes())
    return h.hexdigest()[:16]


def off_mask_digest(
    grid: int,
    t: int,
    time_block: int,
    s2_only: float,
    all_sensors: bool,
    **options: Any,
) -> str:
    """The masks (and the draw after them) of one off case, from a fixed seed."""
    valid = random_validity(64, t, np.random.default_rng(100 + 10 * grid + t))
    asm = assembler(time_block, s2_only, **options)
    torch.manual_seed(13)
    masks = asm.token_masks(valid, grid, t, all_sensors=all_sensors)
    return masks_digest(masks, torch.rand(4))


def bounds_of(bucket: LeanBucket, pad_multiple: int = 1, **options: Any) -> TokenBounds:
    """The bucket's bounds for the test modalities (maps: one band set, one step)."""
    return token_bounds(
        bucket,
        [EncodableUnit(n, 0, True) for n in MT],
        {n: (1, 1) for n in MAPS},
        0.5,
        0.5,
        pad_multiple=pad_multiple,
        **options,
    )


def bounds_digest(**options: Any) -> str:
    """Digest of the bounds of every bucket of every preset (test modalities)."""
    h = hashlib.sha256()
    extra = [LeanBucket(1, 1, 1), LeanBucket(1, 1, 4), LeanBucket(2, 3, 7)]
    for name, preset in [*sorted(BUCKET_PRESETS.items()), ("extra", extra)]:
        for b in preset:
            bd = bounds_of(b, pad_multiple=8, **options)
            h.update(
                f"{name}/{b}:{bd.encoder},{bd.decoder},"
                f"{sorted(bd.decoded_per_modality.items())},"
                f"{sorted(bd.tokens_per_modality.items())},"
                f"{sorted(bd.encoded_per_bandset.items())}".encode()
            )
    return h.hexdigest()[:16]


def preset_dirs_at(root: Path) -> tuple[Path, Path]:
    """The all-sensor tests' fixture sets: 32 px (main) and 64 px (wide)."""
    main = write_compact_set(root / "main32", crop=32, rows=12)
    wide = write_compact_set(root / "wide64", crop=64, rows=6, seed=5)
    return main, wide


def step_digest(module: Any, batch: Any, index: int) -> str:
    """Digest of a lean step's metric names, values and named gradients."""
    values, grads = step(module, batch)
    h = hashlib.sha256()
    h.update(json.dumps(module._states[index].metric_names).encode())
    h.update(values.numpy().tobytes())
    names = {id(p): n for n, p in module.model.named_parameters()}
    for p, g in zip(module._grad_params, grads):
        h.update(names[id(p)].encode())
        h.update(g.numpy().tobytes())
    return h.hexdigest()[:16]


def off_step_digests(
    dirs: tuple[Path, Path], **options: Any
) -> dict[tuple[str, str], str]:
    """Step digests of :data:`OFF_STEP_CASES` (``options``: extra module flags).

    With :data:`DIGEST_THREADS` intra-op threads (CPU reductions split by the thread
    count, so the bits depend on it, not on the machine's core count, here) and full
    fp32 matmuls (set after the module build: the recipe imports set "medium").
    """
    loader = preset_loader(dirs, PRESET)
    names = [str(b) for b in loader.buckets]
    out = {}
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    torch.set_num_threads(DIGEST_THREADS)
    try:
        for flags_name in dict.fromkeys(f for _, f in OFF_STEP_CASES):
            (module,) = lean_modules(loader, {**STEP_FLAGS[flags_name], **options})
            torch.set_float32_matmul_precision("highest")
            for bucket_name, f in OFF_STEP_CASES:
                if f != flags_name:
                    continue
                index = names.index(bucket_name)
                batch = forced_batch(loader, index, step=1)
                out[(bucket_name, flags_name)] = step_digest(module, batch, index)
                assert not any(
                    n.startswith("pd_kind") for n in module._states[index].metric_names
                )
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)
    return out


def f32_floor(n: torch.Tensor, ratio: float) -> torch.Tensor:
    """``floor(n * ratio)`` in float32, as the masking computes it."""
    return torch.floor(n.float() * ratio).long()


def on_and_base(
    grid: int,
    t: int,
    seed: int,
    batch: int = 200,
    full: bool = False,
    random_ratio: float = 0.5,
    time_block: int = 0,
    s2_only: float = 0.0,
    all_sensors: bool = False,
    **options: Any,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    """Validity, the masks without the options, with them, and the token kinds.

    Both from the same seed, so the draws the options do not add are the same.
    """
    valid = random_validity(batch, t, np.random.default_rng(seed), full=full)
    torch.manual_seed(seed)
    base = assembler(time_block, s2_only, random_ratio).token_masks(
        valid, grid, t, all_sensors=all_sensors
    )
    torch.manual_seed(seed)
    on, kinds = assembler(time_block, s2_only, random_ratio, **options).token_masks(
        valid, grid, t, all_sensors=all_sensors, return_kinds=True
    )
    return valid, base, on, kinds


def check_added(
    base: dict[str, torch.Tensor],
    on: dict[str, torch.Tensor],
    kinds: dict[str, torch.Tensor],
    kind: str,
    fraction: float,
    counts: bool = True,
) -> dict[str, int]:
    """The options only turn eligible target-only tokens DECODER; returns kind totals.

    (The test modalities have one band set each, so a modality is a band set.) A band
    set with a DECODER token of its own has the decode role (an encode-role one never
    decodes, but in full-sensor samples, which leave nothing unused), one without has
    the encode role (or is a decode-role band set with a single, encoded token, which
    leaves nothing unused either). A present band set with neither (the encoder
    subset dropout hid it: an encode-role band set without encoder tokens) is no
    encoded sensor: no temporal kind, and with ``both`` its added tokens are cross.
    ``counts``: also each band set's number of added tokens, ``floor(f * n)`` of its
    ``n`` eligible ones (not with the encoder subset dropout, whose dropped encoder
    tokens are target-only but not eligible).
    """
    totals = {"temporal": 0, "cross": 0}
    for name in MT:
        b, o, k = base[name], on[name], kinds[name]
        assert k.shape == o.shape and k.dtype == torch.uint8
        changed = b != o
        # Only target-only -> decoder: never an encoded, decoded or missing token.
        assert torch.equal(changed, (b == TGT) & (o == DEC)), name
        assert torch.equal(k != KIND_ORIG, changed), name
        flat_b, flat_k = b.flatten(1), k.flatten(1)
        decode_role = (flat_b == DEC).any(1)
        hidden = (flat_b != MIS).any(1) & ~(flat_b == ENC).any(1) & ~decode_role
        n_temporal = (flat_k == KIND_TEMPORAL).sum(1)
        n_cross = (flat_k == KIND_CROSS).sum(1)
        assert not n_temporal[decode_role | hidden].any(), name
        assert not n_cross[~decode_role & ~hidden].any(), name
        if kind != "both":
            assert not changed.flatten(1)[hidden].any(), name
        if kind == "temporal":
            assert not n_cross.any()
        if kind == "cross":
            assert not n_temporal.any()
        if counts:
            eligible = {
                "temporal": ~decode_role,
                "cross": decode_role,
                "both": torch.ones_like(decode_role),
            }[kind]
            unused = (flat_b == TGT).sum(1)
            expected = torch.where(eligible, f32_floor(unused, fraction), 0)
            assert torch.equal(changed.flatten(1).sum(1), expected), name
        totals["temporal"] += int(n_temporal.sum())
        totals["cross"] += int(n_cross.sum())
    for name in MAPS:
        assert torch.equal(on[name], base[name]), name
    return totals


def check_bounds(
    masks: dict[str, torch.Tensor], bounds: TokenBounds
) -> tuple[int, int]:
    """Every sample's token counts are within the bounds; returns the largest counts."""
    enc = sum((masks[n] == ENC).flatten(1).sum(1) for n in MODALITIES)
    dec = sum((masks[n] == DEC).flatten(1).sum(1) for n in MODALITIES)
    assert int(enc.max()) <= bounds.encoder
    assert int(dec.max()) <= bounds.decoder
    for name in MODALITIES:
        decoded = (masks[name] == DEC).flatten(1).sum(1)
        assert int(decoded.max()) <= bounds.decoded_per_modality[name], name
    for name in MT:
        per_bandset = (masks[name] == ENC).flatten(1, -2).sum(1)
        assert int(per_bandset.max()) <= bounds.encoded_per_bandset[name], name
    return int(enc.max()), int(dec.max())


@pytest.fixture(scope="module")
def dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Fixture sets with the preset's crop sizes: 32 px (main) and 64 px (wide)."""
    return preset_dirs_at(tmp_path_factory.mktemp("decunused"))


def bucket_index(loader: Any, name: str) -> int:
    """The index of the loader's bucket with this name."""
    return [str(b) for b in loader.buckets].index(name)


def assemble(module: Any, loader: Any, index: int, **kwargs: Any) -> Any:
    """The module's assembly of the loader's real batch for bucket ``index``."""
    bucket = loader.buckets[index]
    data = forced_batch(loader, index, step=1).data
    if bucket.all_sensors:
        kwargs["all_sensors"] = True
    return module._assembler(
        data.raw,
        data.col0,
        data.slots,
        data.valid_mt,
        data.present,
        data.timestamps,
        patch_size=bucket.patch_size,
        grid=bucket.grid,
        **kwargs,
    )


# ------------------------------------------------------------------ off: unchanged


@pytest.mark.parametrize("case", OFF_MASK_CASES)
def test_off_masks_are_the_masks_before_the_options(
    case: tuple[int, int, int, float, bool],
) -> None:
    """Default and explicitly off: bitwise the masks and RNG stream from before."""
    assert off_mask_digest(*case) == GOLDEN_MASKS[case]
    assert off_mask_digest(*case, **OFF_MODULE_OPTIONS) == GOLDEN_MASKS[case]


def test_off_bounds_are_the_bounds_before_the_options() -> None:
    """Every preset's bucket bounds, default and explicitly off, as before."""
    assert bounds_digest() == GOLDEN_BOUNDS
    assert bounds_digest(**OFF_MODULE_OPTIONS) == GOLDEN_BOUNDS


def test_off_steps_are_the_steps_before_the_options(
    dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """C0 flags (drop cloudy targets, all-sensor / wide buckets, time blocks, S2-only).

    Default and explicitly off: the step's metric names, values and gradients are
    bitwise the base commit's.
    """
    assert off_step_digests(dirs) == GOLDEN_STEPS
    assert off_step_digests(dirs, **OFF_MODULE_OPTIONS) == GOLDEN_STEPS


def test_settings_are_checked() -> None:
    """Fractions in range, a known kind."""
    bad: list[dict[str, Any]] = [
        {"decode_unused": 1.5},
        {"decode_unused": -0.1},
        {"decode_unused": 0.5, "decode_unused_kind": "spatial"},
        {"map_decode_frac": 0.0},
        {"map_decode_frac": 1.2},
    ]
    for options in bad:
        with pytest.raises(ValueError):
            assembler(**options)
    with pytest.raises(ValueError, match="decode_unused_kind"):
        bounds_of(LeanBucket(1, 2, 3), decode_unused=0.5, decode_unused_kind="x")


# ------------------------------------------------------------------ masks

RULE_CASES = [
    # (grid, t, time_block, s2_only, all_sensors, random_ratio)
    (4, 12, 0, 0.0, False, 0.5),
    (3, 7, 0, 0.0, False, 0.5),
    (1, 4, 0, 0.0, False, 0.5),
    (2, 1, 0, 0.0, False, 0.5),
    (3, 6, 0, 0.0, False, 1.0),
    (3, 6, 0, 0.0, False, 0.0),
    (4, 12, 3, 0.0, False, 0.5),
    (3, 6, 0, 0.0, True, 0.5),
    (4, 12, 0, 0.5, False, 0.5),
    (1, 4, 2, 0.5, True, 0.5),
]


@pytest.mark.parametrize("case", RULE_CASES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fraction", [1.0, 0.5, 0.3])
def test_masks_follow_the_rules(
    case: tuple[int, int, int, float, bool, float], kind: str, fraction: float
) -> None:
    """Missing data, every masking mode: eligible target-only tokens, floor(f * n)."""
    grid, t, time_block, s2_only, all_sensors, random_ratio = case
    _, base, on, kinds = on_and_base(
        grid,
        t,
        seed=grid * 7 + t,
        random_ratio=random_ratio,
        time_block=time_block,
        s2_only=s2_only,
        all_sensors=all_sensors,
        decode_unused=fraction,
        decode_unused_kind=kind,
    )
    totals = check_added(base, on, kinds, kind, fraction, counts=s2_only == 0)
    if fraction == 1.0 and grid * grid * t > 1 and not all_sensors:
        # Something is added, of every enabled kind.
        assert totals["temporal"] > 0 or kind == "cross"
        assert totals["cross"] > 0 or kind == "temporal"


@pytest.mark.parametrize("kind", KINDS)
def test_time_mode_decodes_hidden_months_and_visible_months(kind: str) -> None:
    """Time mode, full data, f = 1: the hidden months, the visible months.

    temporal = the encoded sensors at the hidden months, cross = the decoded sensor at
    the visible months; nothing else.
    """
    grid, t, batch = 3, 6, 64
    _, base, on, kinds = on_and_base(
        grid, t, 5, batch, full=True, random_ratio=0.0, decode_unused=1.0,
        decode_unused_kind=kind,
    )  # fmt: skip
    for b in range(batch):
        encoders = [n for n in MT if (base[n][b] == ENC).any()]
        decoders = [n for n in MT if (base[n][b] == DEC).any()]
        assert len(encoders) == 2 and len(decoders) == 1
        visible = base[encoders[0]][b, 0, 0, :, 0] == ENC  # [T]
        hidden = base[decoders[0]][b, 0, 0, :, 0] == DEC
        assert torch.equal(visible, ~hidden)
        temporal, cross = kind != "cross", kind != "temporal"
        for name in encoders:
            want = torch.where(visible, ENC, DEC if temporal else TGT)
            assert (on[name][b, ..., 0] == want.to(torch.uint8)).all(), (b, name)
            want_kind = torch.where(hidden & temporal, KIND_TEMPORAL, KIND_ORIG)
            assert (kinds[name][b, ..., 0] == want_kind.to(torch.uint8)).all()
        for name in decoders:
            want = torch.where(hidden, DEC, DEC if cross else TGT)
            assert (on[name][b, ..., 0] == want.to(torch.uint8)).all(), (b, name)
            want_kind = torch.where(visible & cross, KIND_CROSS, KIND_ORIG)
            assert (kinds[name][b, ..., 0] == want_kind.to(torch.uint8)).all()


@pytest.mark.parametrize("kind", KINDS)
def test_encoder_subset_dropout_keeps_temporal_same_sensor(kind: str) -> None:
    """S2-only dropout + decode-unused: temporal tokens only in band sets with ENC.

    Every sample is an S2-only one (full data, time mode). The band set the dropout
    hides from the encoder (the other encode-role one) adds nothing with ``temporal``
    or ``cross``; with ``both`` it adds its hidden months, as cross-sensor targets. The
    other band sets are as without the dropout.
    """
    grid, t, batch = 2, 6, 64
    common: dict[str, Any] = dict(
        full=True, random_ratio=0.0, decode_unused=1.0, decode_unused_kind=kind
    )
    _, base, on, kinds = on_and_base(grid, t, 5, batch, s2_only=1.0, **common)
    check_added(base, on, kinds, kind, 1.0, counts=False)
    for b in range(batch):
        encoded = [n for n in MT if (on[n][b] == ENC).any()]
        assert encoded == [S2], b
        hidden = [
            n for n in MT if n != S2 and not (base[n][b] == DEC).any()
        ]  # the dropped encode-role band set
        assert len(hidden) == 1, b
        for name in MT:
            temporal = kinds[name][b] == KIND_TEMPORAL
            assert not temporal.any() or name in encoded, (b, name)
        h = hidden[0]
        visible = base[S2][b, 0, 0, :, 0] == ENC
        added = kinds[h][b, 0, 0, :, 0] != KIND_ORIG
        if kind == "both":
            # Its hidden months, labelled cross; its visible months stay target-only.
            assert torch.equal(added, ~visible), b
            assert (
                kinds[h][b][added.expand_as(kinds[h][b][..., 0])] == KIND_CROSS
            ).all()
            assert (on[h][b, 0, 0, visible, 0] == TGT).all()
        else:
            assert not added.any(), b
        if kind != "cross":
            s2_added = kinds[S2][b, 0, 0, :, 0]
            assert torch.equal(s2_added == KIND_TEMPORAL, ~visible), b


def test_random_fill_decodes_every_unused_token() -> None:
    """Random fill, both, f = 1: no valid token is left unused; the encoded set holds."""
    _, base, on, _ = on_and_base(
        3, 5, 6, full=False, random_ratio=1.0, decode_unused=1.0
    )
    for name in MT:
        assert not (on[name] == TGT).any()
        assert torch.equal(on[name] == ENC, base[name] == ENC)
        assert torch.equal(on[name] == MIS, base[name] == MIS)


def test_full_sensor_samples_gain_nothing() -> None:
    """all_sensors: samples with two or more months leave nothing unused."""
    grid, t = 2, 6
    valid, base, on, kinds = on_and_base(
        grid, t, 8, full=False, all_sensors=True, decode_unused=1.0
    )
    n_t = torch.stack([valid[n] for n in MT]).any(0).sum(1)
    for name in MT:
        full = n_t >= 2
        assert torch.equal(on[name][full], base[name][full])
        assert not kinds[name][full].any()


def test_fraction_draw_is_uniform_and_after_the_others() -> None:
    """The f < 1 draw comes after the others and spreads over the eligible tokens.

    The f = 1 masks (no draw) hold the f < 1 additions.
    """
    grid, t = 4, 12
    _, base, half, _ = on_and_base(grid, t, 9, 400, full=True, decode_unused=0.5)
    _, _, every, _ = on_and_base(grid, t, 9, 400, full=True, decode_unused=1.0)
    for name in MT:
        added = (half[name] == DEC) & (base[name] != DEC)
        assert (every[name][added] == DEC).all()
        eligible = (every[name] == DEC) & (base[name] != DEC)
        # Each eligible position is drawn about half the time.
        rate = added.float().sum(0) / eligible.float().sum(0).clamp(min=1)
        seen = eligible.any(0)
        assert 0.3 < float(rate[seen].min()) and float(rate[seen].max()) < 0.7


@pytest.mark.parametrize("g", [0.5, 0.3, 0.01])
def test_map_decode_fraction(g: float) -> None:
    """Each map decodes ceil(g * n) of its n valid tokens; the rest target-only."""
    grid, t, batch = 3, 5, 300
    valid = random_validity(batch, t, np.random.default_rng(7))
    torch.manual_seed(3)
    base = assembler().token_masks(valid, grid, t)
    torch.manual_seed(3)
    on = assembler(map_decode_frac=g).token_masks(valid, grid, t)
    torch.manual_seed(3)
    both = assembler(decode_unused=0.5, map_decode_frac=g).token_masks(valid, grid, t)
    torch.manual_seed(3)
    unused_only = assembler(decode_unused=0.5).token_masks(valid, grid, t)
    for name in MT:
        assert torch.equal(on[name], base[name])
        assert torch.equal(both[name], unused_only[name])
    for name in MAPS:
        v = valid[name][:, None, None, :, None].expand_as(on[name])
        n_valid = v.flatten(1).sum(1)
        decoded = (on[name] == DEC).flatten(1).sum(1)
        assert torch.equal(decoded, torch.ceil(n_valid.float() * g).long())
        assert torch.equal(on[name] == MIS, ~v)
        assert torch.equal(on[name] == TGT, v & (on[name] != DEC))
        assert torch.equal((both[name] == DEC).flatten(1).sum(1), decoded)
        if g == 0.5:
            # Random positions: every cell is decoded in some samples, not in all.
            share = (on[name] == DEC).float().mean(0).flatten()
            assert (share > 0.2).all() and (share < 0.8).all()


# ------------------------------------------------------------------ bounds


@pytest.mark.parametrize(
    ("grid", "t"), [(1, 1), (1, 4), (2, 3), (3, 7), (4, 12), (5, 7), (16, 2)]
)
@pytest.mark.parametrize("all_sensors", [False, True])
def test_bounds_hold(grid: int, t: int, all_sensors: bool) -> None:
    """No sample exceeds the bounds: every kind, fraction, masking mode, map fraction."""
    if all_sensors and t < 2:
        pytest.skip("all_sensors needs two timesteps")
    bucket = LeanBucket(1, grid, t, all_sensors=all_sensors)
    for kind in KINDS:
        for fraction in (1.0, 0.5, 0.3):
            for seed, full, random_ratio, g in [
                (1, False, 0.5, 1.0),
                (2, True, 0.5, 0.5),
                (3, True, 0.0, 1.0),
                (4, True, 1.0, 0.3),
                (5, False, 0.0, 1.0),
            ]:
                options: dict[str, Any] = dict(
                    decode_unused=fraction, decode_unused_kind=kind, map_decode_frac=g
                )
                valid = random_validity(150, t, np.random.default_rng(seed), full=full)
                torch.manual_seed(seed)
                asm = assembler(random_ratio=random_ratio, **options)
                masks = asm.token_masks(valid, grid, t, all_sensors=all_sensors)
                check_bounds(masks, bounds_of(bucket, **options))
                check_bounds(masks, bounds_of(bucket, pad_multiple=8, **options))


@pytest.mark.parametrize(
    ("kind", "fraction", "decoder", "per_modality"),
    [
        # Full-sensor samples decode 3 x 96 (+ 96 map tokens) and leave nothing
        # unused; the samples with data at one month have 16 tokens per sensor.
        ("temporal", 1.0, 384, 96),
        ("cross", 1.0, 384, 96),
        ("both", 1.0, 384, 96),
        ("both", 0.5, 384, 96),
    ],
)
def test_full_sensor_bounds_with_decode_unused(
    kind: str, fraction: float, decoder: int, per_modality: int
) -> None:
    """all_sensors + decode_unused: the regular rules at one timestep (code review P3).

    Before: the regular rules at all 12 months gave 480 / 192 (both, f = 1) against
    an observed 384 / 96. Without decode_unused the bounds are unchanged (288 / 384 /
    96); the bounds hold and are reached on full data.
    """
    bucket = LeanBucket(1, 4, 12, all_sensors=True)
    options: dict[str, Any] = dict(decode_unused=fraction, decode_unused_kind=kind)
    bounds = bounds_of(bucket, **options)
    assert bounds.decoder == decoder
    assert set(bounds.decoded_per_modality[n] for n in MT) == {per_modality}
    off = bounds_of(bucket)
    assert (off.encoder, off.decoder) == (288, 384)
    assert set(off.decoded_per_modality[n] for n in MT) == {96}
    assert bounds.encoder == off.encoder
    assert bounds.encoded_per_bandset == off.encoded_per_bandset
    valid = random_validity(200, 12, np.random.default_rng(3), full=True)
    torch.manual_seed(3)
    masks = assembler(**options).token_masks(valid, 4, 12, all_sensors=True)
    assert check_bounds(masks, bounds)[1] == decoder
    for seed, full in [(4, False), (5, False)]:
        valid = random_validity(300, 12, np.random.default_rng(seed), full=full)
        for name in MT:
            # Some samples with data at one month only (regular rules).
            valid[name][:100, 1:] = False
        torch.manual_seed(seed)
        masks = assembler(**options).token_masks(valid, 4, 12, all_sensors=True)
        check_bounds(masks, bounds)


@pytest.mark.parametrize(
    ("kind", "fraction", "decoder", "per_modality"),
    [
        # 4x4 x 12 months x 3 sensors: 96 decoded + 96 map tokens without the option.
        ("temporal", 1.0, 384, 96),
        ("temporal", 0.5, 288, 96),
        ("cross", 1.0, 288, 192),
        ("cross", 0.5, 240, 144),
        ("both", 1.0, 480, 192),
        ("both", 0.5, 336, 144),
    ],
)
def test_bounds_are_reached_with_full_data(
    kind: str, fraction: float, decoder: int, per_modality: int
) -> None:
    """Full data in time mode reaches the decoder and per-modality bounds exactly."""
    bucket = LeanBucket(1, 4, 12)
    options: dict[str, Any] = dict(decode_unused=fraction, decode_unused_kind=kind)
    bounds = bounds_of(bucket, **options)
    assert bounds.decoder == decoder
    assert {bounds.decoded_per_modality[n] for n in MT} == {per_modality}
    assert bounds.encoder == bounds_of(bucket).encoder == 192
    _, _, on, _ = on_and_base(4, 12, 2, 64, full=True, random_ratio=0.0, **options)
    _, dec = check_bounds(on, bounds)
    assert dec == decoder
    assert max(int((on[n] == DEC).flatten(1).sum(1).max()) for n in MT) == per_modality


def test_map_fraction_bounds() -> None:
    """ceil(g * n) per map; with decode_unused both f = 1 and g = 0.5 at 4x4 x 12."""
    bucket = LeanBucket(1, 4, 12)
    bounds = bounds_of(bucket, map_decode_frac=0.5)
    assert {bounds.decoded_per_modality[n] for n in MAPS} == {8}
    assert bounds.decoder == 96 + 6 * 8
    both = bounds_of(bucket, decode_unused=1.0, map_decode_frac=0.5)
    assert both.decoder == 384 + 6 * 8
    assert bounds_of(LeanBucket(1, 3, 12), map_decode_frac=0.3).decoded_per_modality[
        MAPS[0]
    ] == math.ceil(9 * np.float32(0.3))


# ------------------------------------------------------------------ the loss's kinds


def kind_batch(
    seed: int, b: int = 4, h: int = 3, w: int = 3, t: int = 4, d: int = 8
) -> tuple[TokensAndMasks, TokensAndMasks, dict[str, torch.Tensor]]:
    """S2 / S1 ``[B, h, w, T, 1, D]`` and a map, random masks, random token kinds."""
    g = torch.Generator().manual_seed(seed)
    fields: dict[str, torch.Tensor] = {}
    tfields: dict[str, torch.Tensor] = {}
    kinds: dict[str, torch.Tensor] = {}
    for name in ("sentinel2_l2a", "sentinel1"):
        mask = torch.randint(0, 4, (b, h, w, t, 1), generator=g)
        fields[name] = torch.randn(b, h, w, t, 1, d, generator=g)
        fields[f"{name}_mask"] = mask
        tfields[name] = torch.randn(b, h, w, t, 1, d, generator=g)
        tfields[f"{name}_mask"] = mask
        kinds[name] = torch.randint(0, 3, (b, h, w, t, 1), generator=g).to(torch.uint8)
    wc_mask = torch.full((b, h, w, 1, 1), DEC)
    fields["worldcover"] = torch.randn(b, h, w, 1, 1, d, generator=g)
    fields["worldcover_mask"] = wc_mask
    tfields["worldcover"] = torch.randn(b, h, w, 1, 1, d, generator=g)
    tfields["worldcover_mask"] = wc_mask
    return TokensAndMasks(**fields), TokensAndMasks(**tfields), kinds


def test_loss_kind_stats_split_the_per_token_losses(
    highest_precision: None,  # noqa: F811
) -> None:
    """The loss is unchanged; per kind, the scored tokens' per-token losses and count."""
    loss = ModalityPatchDiscriminationMaskedNegativesVec(
        tau=0.1,
        same_target_threshold=0.999,
        mask_negatives_for_modalities=["worldcover"],
    )
    pred, target, kinds = kind_batch(0)
    bound = {"sentinel2_l2a": 36, "sentinel1": 36, "worldcover": 9}
    plain = loss.compute(pred, target, max_decoded_tokens=bound)
    stats: dict[str, torch.Tensor] = {}
    with_kinds = loss.compute(
        pred, target, max_decoded_tokens=bound, stats=stats, token_kinds=kinds
    )
    assert torch.equal(plain, with_kinds)
    # Reference: each sample's softmax over its decoded tokens of the modality.
    sums, counts = torch.zeros(3), torch.zeros(3)
    for name in ("sentinel2_l2a", "sentinel1"):
        mask = getattr(pred, f"{name}_mask").flatten(1)
        p = getattr(pred, name).flatten(1, -2)
        q = getattr(target, name).flatten(1, -2)
        k = kinds[name].flatten(1)
        for b in range(mask.shape[0]):
            idx = (mask[b] == DEC).nonzero().squeeze(1)
            if len(idx) == 0:
                continue
            scores = F.normalize(p[b, idx], dim=-1) @ F.normalize(q[b, idx], dim=-1).T
            per_token = -torch.diagonal(F.log_softmax(scores / 0.1, dim=-1)) * 0.2
            for j, i in enumerate(idx.tolist()):
                sums[int(k[b, i])] += per_token[j]
                counts[int(k[b, i])] += 1
    torch.testing.assert_close(stats["pd_kind_loss_sum"], sums, rtol=1e-5, atol=1e-5)
    assert torch.equal(stats["pd_kind_count"], counts)
    # Without a bound (the unbatched path) the same.
    stats2: dict[str, torch.Tensor] = {}
    loss.compute(pred, target, stats=stats2, token_kinds=kinds)
    torch.testing.assert_close(stats2["pd_kind_loss_sum"], sums, rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------ real batches


def test_added_tokens_follow_the_cloudy_target_drop(
    dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_LEAN_DROP_CLOUDY_TARGETS: added S2/Landsat tokens on flagged cells are dropped."""
    loader = preset_loader(dirs, PRESET, batch=6)
    (module,) = lean_modules(
        loader, {**C0_FLAGS, "decode_unused": 1.0, "decode_unused_kind": "both"}
    )
    assert module.drop_cloudy_targets == "cloud_snow"
    flagged_added = kept_added = 0
    for name in ("ps1_g4_t12_q1", "ps4_g4_t12_q1", "ps3_g8_t6_q3"):
        index = bucket_index(loader, name)
        ps = loader.buckets[index].patch_size
        torch.manual_seed(0)
        sample, kinds = assemble(module, loader, index, return_kinds=True)
        offsets = (
            module._draw_pixel_offsets(sample, ps)
            if module.pixel_targets and ps > 1
            else None
        )
        restricted, _ = module._restrict_decode_targets(sample, offsets, ps)
        for modality in (S2, "landsat"):
            flags = module._target_pixel_flags(
                modality, getattr(sample, modality), offsets, ps, True
            )[..., None]  # [B, h, w, T, 1]
            before = getattr(sample, f"{modality}_mask")[:, ::ps, ::ps]
            after = getattr(restricted, f"{modality}_mask")[:, ::ps, ::ps]
            added = kinds[modality] != KIND_ORIG
            assert (before[added] == DEC).all()
            assert not ((after == DEC) & flags).any()
            flagged = flags.expand_as(added)
            assert (after[added & flagged] == TGT).all()
            assert (after[added & ~flagged] == DEC).all()
            flagged_added += int((added & flagged).sum())
            kept_added += int((added & ~flagged).sum())
    assert flagged_added > 0 and kept_added > 0


@pytest.mark.parametrize(
    "name",
    [
        "ps1_g4_t12_q1",
        "ps3_g8_t6_q3",
        "ps4_g4_t12_q1_f0.6_all",
        "ps4_g12_t4_q4_f0.375@wide",
    ],
)
def test_real_batches_fit_the_bounds_and_lose_nothing(
    dirs: tuple[Path, Path],
    name: str,
    highest_precision: None,  # noqa: F811
) -> None:
    """Real batches: dynamic lengths <= the bounds; the static-bound loss = the dynamic."""
    from olmoearth_pretrain.data.collate import count_seq_lengths

    loader = preset_loader(dirs, PRESET, batch=6)
    index = bucket_index(loader, name)
    bucket = loader.buckets[index]
    options = {
        "decode_unused": 1.0,
        "decode_unused_kind": "both",
        "map_decode_frac": 0.5,
    }
    (module,) = lean_modules(loader, options)
    torch.manual_seed(2)
    sample, kinds = assemble(module, loader, index, return_kinds=True)
    assert (
        any(bool((k != KIND_ORIG).any()) for k in kinds.values()) or bucket.all_sensors
    )
    seq = count_seq_lengths(sample, bucket.patch_size, set(sample.modalities))
    seq = seq.amax(0).tolist()
    bounds = module.bounds_for(bucket)
    assert seq[0] <= bounds.encoder and seq[1] <= bounds.decoder
    ps = bucket.patch_size
    for modality in sample.modalities:
        mask = getattr(sample, f"{modality}_mask")[:, ::ps, ::ps]
        decoded = (mask == DEC).flatten(1).sum(1)
        assert int(decoded.max()) <= bounds.decoded_per_modality[modality]
    module.model.train()
    losses = []
    for lengths, active in (
        ((seq[0], seq[1]), None),
        ((bounds.encoder, bounds.decoder), bounds),
    ):
        torch.manual_seed(1)
        module._active_bounds = active
        losses.append(
            module.model_forward(
                sample,
                bucket.patch_size,
                module.token_exit_cfg,
                location_query_patch_size=bucket.query_patch_size,
                max_length_of_unmasked_tokens=lengths[0],
                max_length_of_decoded_tokens=lengths[1],
            )[0]
        )
    module._active_bounds = None
    torch.testing.assert_close(losses[1], losses[0], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["ps1_g4_t12_q1", "ps2_g4_t12_q1_f0.6_all"])
def test_exact_speedups_hold_under_the_raised_bounds(
    dirs: tuple[Path, Path],
    name: str,
    highest_precision: None,  # noqa: F811
) -> None:
    """The exact speed-ups (embed / target within the per-modality bounds) keep the step.

    If an added token fell outside the per-modality decode bound, the fast step's target
    projection would drop it and the two steps would differ.
    """
    loader = preset_loader(dirs, PRESET)
    index = bucket_index(loader, name)
    options = {
        "decode_unused": 1.0,
        "decode_unused_kind": "both",
        "map_decode_frac": 0.5,
    }
    fast_flags = {k: v for k, v in C0_FLAGS.items() if k != "drop_cloudy_targets"}
    plain, fast = lean_modules(loader, options, {**fast_flags, **options})
    batch = forced_batch(loader, index, step=1)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(fast, batch)
    names = plain._states[index].metric_names
    assert names == fast._states[index].metric_names
    for metric, a, b in zip(names, out_a, out_b):
        torch.testing.assert_close(b, a, rtol=2e-5, atol=2e-6, msg=metric)
    param_names = {id(p): n for n, p in plain.model.named_parameters()}
    assert plain._grad_params is not None
    for p, a, b in zip(plain._grad_params, grads_a, grads_b):
        # As test_lean_allsensors: the student path differs by float rounding.
        loose = param_names[id(p)].startswith(
            ("location_token_distillation_head.", "encoder.attention_pooler.student.")
        )
        torch.testing.assert_close(
            b, a, rtol=1e-4, atol=1e-3 if loose else 1e-5, msg=param_names[id(p)]
        )


@pytest.mark.parametrize("kind", KINDS)
def test_lean_steps_per_kind(
    dirs: tuple[Path, Path],
    kind: str,
    highest_precision: None,  # noqa: F811
) -> None:
    """C0 flags + the option: finite steps, raised bounds, per-kind metrics logged."""
    loader = preset_loader(dirs, PRESET)
    fraction = 1.0 if kind != "both" else 0.5
    flags = {**C0_FLAGS, "decode_unused": fraction, "decode_unused_kind": kind}
    (module,) = lean_modules(loader, flags)
    recorded: dict[str, float] = {}

    def record(name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        recorded[name] = float(value)

    module._trainer.record_metric = record  # type: ignore[union-attr]
    shown = {"orig", *({"temporal", "cross"} if kind == "both" else {kind})}
    for name in (
        "ps1_g4_t12_q1",
        "ps4_g4_t12_q1_f0.6_all",
        "ps4_g12_t4_q4_f0.375@wide",
    ):
        index = bucket_index(loader, name)
        batch = forced_batch(loader, index, step=1)
        out = module.run_lean_step(batch)
        assert torch.isfinite(out).all(), name
        module.optim_step()
        recorded.clear()
        module.train_batch(batch)
        kind_metrics = {k for k in recorded if k.startswith("pd_kind/")}
        assert kind_metrics == {
            f"pd_kind/{m}_{s}" for m in ("loss", "tokens") for s in shown
        }
        assert all(math.isfinite(v) for v in recorded.values())
        bucket = loader.buckets[index]
        plain = bounds_of_module(module, bucket)
        raised = module._states[index].bounds.decoder
        # (Full-sensor buckets already have room for every sensor's hidden months.)
        assert raised >= plain.decoder if bucket.all_sensors else raised > plain.decoder
        if name == "ps1_g4_t12_q1":
            for s in shown:
                assert recorded[f"pd_kind/tokens_{s}"] > 0, s


def bounds_of_module(module: Any, bucket: LeanBucket) -> TokenBounds:
    """The module's bounds of a bucket without the options."""
    saved = (module.decode_unused, module.map_decode_frac)
    module.decode_unused, module.map_decode_frac = 0.0, 1.0
    try:
        return module.bounds_for(bucket)
    finally:
        module.decode_unused, module.map_decode_frac = saved


def test_two_views_return_both_views_kinds(
    dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """forward(num_views=2, return_kinds=True): kinds stacked as the views' masks."""
    loader = preset_loader(dirs, PRESET, batch=6)
    (module,) = lean_modules(loader, {"decode_unused": 1.0})
    index = bucket_index(loader, "ps2_g4_t12_q1")
    torch.manual_seed(4)
    sample, kinds = assemble(module, loader, index, num_views=2, return_kinds=True)
    for name in MT:
        mask = getattr(sample, f"{name}_mask")[:, ::2, ::2]
        assert kinds[name].shape == mask.shape and mask.shape[0] == 12
        assert ((kinds[name] != KIND_ORIG) <= (mask == DEC)).all()


def test_step_with_compile_glue(
    dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """compile_glue (the C0 path): the eager step's numbers, no recompile.

    The C0 path compiles the assembler, the draws stay eager; a second step of the
    bucket must not recompile (each recompile would cost the warm-up / capture time).
    """
    loader = preset_loader(dirs, PRESET)
    options = {
        "decode_unused": 0.5,
        "decode_unused_kind": "both",
        "map_decode_frac": 0.5,
    }
    flags = {k: v for k, v in C0_FLAGS.items() if k != "drop_cloudy_targets"}
    plain, compiled = lean_modules(
        loader, {**flags, **options}, {**flags, **options, "compile_glue": True}
    )
    index = bucket_index(loader, "ps1_g4_t12_q1")
    batch = forced_batch(loader, index, step=1)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)
    from torch._dynamo.utils import counters

    before = dict(counters["stats"])
    assert before.get("unique_graphs", 0) > 0  # the first step compiled
    out_c, _ = step(compiled, forced_batch(loader, index, step=2))
    assert torch.isfinite(out_c).all()
    assert dict(counters["stats"]).get("unique_graphs") == before.get("unique_graphs")


def test_recipe_reads_the_env(
    monkeypatch: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_LEAN_DECODE_UNUSED / _KIND and FR_LEAN_MAP_DECODE_FRAC; unset: off."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    names = (
        "FR_LEAN_DECODE_UNUSED",
        "FR_LEAN_DECODE_UNUSED_KIND",
        "FR_LEAN_MAP_DECODE_FRAC",
    )
    for var in names:
        monkeypatch.delenv(var, raising=False)
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert (
        config.decode_unused,
        config.decode_unused_kind,
        config.map_decode_frac,
    ) == (
        0.0,
        "both",
        1.0,
    )
    for var, value in zip(names, ("0.5", "cross", "0.5")):
        monkeypatch.setenv(var, value)
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert (
        config.decode_unused,
        config.decode_unused_kind,
        config.map_decode_frac,
    ) == (
        0.5,
        "cross",
        0.5,
    )
    for var, bad in zip(names, ("2", "spatial", "0")):
        for other, ok in zip(names, ("1", "both", "1")):
            monkeypatch.setenv(other, ok)
        monkeypatch.setenv(var, bad)
        with pytest.raises(ValueError):
            lc.build_train_module_config(common, 128, 2e-4, 100)
