"""Tests of the lean path's opt-in full-sensor encode buckets (``LeanBucket.all_sensors``, CPU).

An ``all_sensors`` bucket's samples encode every present encodable band set (S2, S1 and
Landsat together) at the encoded months and decode every band set at the others. Off
(every existing preset and bucket) the masks, bounds and steps are pinned to digests
computed before the option existed.
"""

import copy
import hashlib
import math
import sys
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
from olmoearth_pretrain.train.lean.buckets import (
    BUCKET_PRESETS,
    V13_LIKE,
    WIDE_SOURCE,
    EncodableUnit,
    LeanBucket,
    cap_location_queries,
    token_bounds,
)
from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts
from tests.unit.train.test_lean import (
    MAPS,
    MODALITIES,
    MT,
    masking_config,
    random_validity,
    tokenization,
    write_compact_set,
)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    step,
)

ENC, TGT, DEC, MIS = 0, 1, 2, 3
S2 = "sentinel2_l2a"
FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
NEW_PRESETS = ("v13_like_wide2_all3", "v13_like_wide2_all3l")
# The full-year eval-patch-size buckets of v13_like the presets copy.
ALL3_KEYS = [
    (1, 4, 12, 1),
    (2, 4, 12, 1),
    (2, 4, 12, 2),
    (4, 4, 12, 4),
    (4, 4, 12, 2),
    (4, 4, 12, 1),
]
# Those with per-pixel queries (the CPU step tests).
PIXEL_QUERY_KEYS = [k for k in ALL3_KEYS if k[3] == 1]

# Digests of the token masks (and of the RNG draw after them) of the assembler before
# ``all_sensors`` existed (commit 8fb7c7287): random_validity(64, t, rng(10 grid + t)),
# torch seed 7, per (grid, t, time_block, encoder_subset_prob).
GOLDEN_MASKS = {
    (3, 6, 0, 0.0): "587187347999c6b2",
    (3, 6, 3, 0.0): "2beb3f748a3b3e5a",
    (3, 6, 0, 0.5): "6c78e1e6509da397",
    (3, 6, 2, 0.5): "a66054361cf443e8",
    (1, 4, 0, 0.0): "4d7d56fe44bf8b73",
    (1, 4, 3, 0.0): "559e60eaa14bd0ba",
    (1, 4, 0, 0.5): "6d347d1f4411a641",
    (1, 4, 2, 0.5): "6d1d95d743632e00",
    (2, 1, 0, 0.0): "4855e24e1bfda8b3",
    (2, 1, 3, 0.0): "5e9f18a8f4028fc0",
    (2, 1, 0, 0.5): "ed4e8ca4487d6ace",
    (2, 1, 2, 0.5): "1c2fc4d70ce6d73b",
    (4, 12, 0, 0.0): "61955a2fa8f81d3d",
    (4, 12, 3, 0.0): "602e6668a55e1881",
    (4, 12, 0, 0.5): "7f6d3f034295c2c0",
    (4, 12, 2, 0.5): "def579e9a87b36c6",
    (5, 7, 0, 0.0): "5c5815cff45c9931",
    (5, 7, 3, 0.0): "d3a8640187900f39",
    (5, 7, 0, 0.5): "c19d70b9b984a4d3",
    (5, 7, 2, 0.5): "b7fd61a71e2257b5",
}
# Digest of token_bounds of every bucket of every preset that existed before (same
# commit; the test modalities, decode-only maps at one band set).
GOLDEN_BOUNDS = "f843c549b550bbca"


def assembler(time_block: int = 0, s2_only: float = 0.0) -> GpuBatchAssembler:
    """The v1.3 masking on the test modalities with the options."""
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    return GpuBatchAssembler(
        layouts, 0.5, 0.5, 0.5, encoder_subset_prob=s2_only, time_block=time_block
    )


def masks_from_seed(
    asm: GpuBatchAssembler,
    valid: dict[str, torch.Tensor],
    grid: int,
    t: int,
    seed: int,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    """The assembler's token masks, drawn from ``seed``."""
    torch.manual_seed(seed)
    return asm.token_masks(valid, grid, t, **kwargs)


def bounds_of(bucket: LeanBucket, pad_multiple: int = 1) -> Any:
    """The bucket's bounds for the test modalities (maps: one band set, one step)."""
    return token_bounds(
        bucket,
        [EncodableUnit(n, 0, True) for n in MT],
        {n: (1, 1) for n in MAPS},
        0.5,
        0.5,
        pad_multiple=pad_multiple,
    )


def check_bounds(
    masks: dict[str, torch.Tensor], bucket: LeanBucket, pad_multiple: int = 1
) -> None:
    """Every sample's token counts are within the bucket's static bounds."""
    bounds = bounds_of(bucket, pad_multiple)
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


def check_full_sensor_masks(
    masks: dict[str, torch.Tensor],
    default: dict[str, torch.Tensor],
    valid: dict[str, torch.Tensor],
    grid: int,
    t: int,
) -> int:
    """Per sample: the full-sensor rules, or the default masks (data at <= 1 step).

    Returns the number of full-sensor samples.
    """
    cells = grid * grid
    batch = next(iter(valid.values())).shape[0]
    time_present = torch.stack([valid[n] for n in MT]).any(0)  # [B, T]
    n_t = time_present.sum(1)
    for name in MAPS:
        expected = torch.where(valid[name], DEC, MIS)[:, None, None, :, None]
        assert torch.equal(masks[name], expected.expand_as(masks[name]).to(torch.uint8))
    full = 0
    for b in range(batch):
        if int(n_t[b]) <= 1:
            for name in MODALITIES:
                assert torch.equal(masks[name][b], default[name][b]), (b, name)
            continue
        full += 1
        role = torch.full((t,), -1)  # per month: ENC or DEC, shared by every sensor
        for name in MT:
            per_t = masks[name][b, ..., 0].reshape(cells, t)
            for j in range(t):
                values = set(per_t[:, j].tolist())
                assert len(values) == 1, (b, name, j)  # whole timesteps
                (value,) = values
                if not valid[name][b, j]:
                    assert value == MIS
                    continue
                # Every valid token is seen (encoded) or decoded: no target-only.
                assert value in (ENC, DEC), (b, name, j, value)
                assert int(role[j]) in (-1, value), (b, name, j)  # no cross-sensor leak
                role[j] = value
        present = time_present[b]
        assert torch.equal(role >= 0, present)
        n_enc = int((role == ENC).sum())
        assert n_enc == math.ceil(int(n_t[b]) * 0.5)
        assert int((role == DEC).sum()) == int(n_t[b]) - n_enc
        # Every sensor with data at an encoded month is encoded there.
        for name in MT:
            seen = int((masks[name][b] == ENC).sum())
            assert seen == cells * int((valid[name][b] & (role == ENC)).sum())
    return full


# ------------------------------------------------------------------ off: unchanged


@pytest.mark.parametrize(("grid", "t", "time_block", "s2_only"), list(GOLDEN_MASKS))
def test_off_masks_are_the_masks_before_the_option(
    grid: int, t: int, time_block: int, s2_only: float
) -> None:
    """Default and all_sensors=False: bitwise the masks and RNG stream from before."""
    valid = random_validity(64, t, np.random.default_rng(grid * 10 + t))
    asm = assembler(time_block, s2_only)
    variants: list[dict[str, Any]] = [{}, {"all_sensors": False}]
    for kwargs in variants:
        masks = masks_from_seed(asm, valid, grid, t, 7, **kwargs)
        after = torch.rand(4)
        h = hashlib.sha256()
        for name in sorted(masks):
            h.update(name.encode())
            h.update(str(tuple(masks[name].shape)).encode())
            h.update(masks[name].contiguous().numpy().tobytes())
        h.update(after.numpy().tobytes())
        assert h.hexdigest()[:16] == GOLDEN_MASKS[(grid, t, time_block, s2_only)]


def test_existing_presets_keep_their_buckets_and_bounds() -> None:
    """Every preset from before: the same bounds; no bucket has all_sensors."""
    h = hashlib.sha256()
    for name, preset in sorted(BUCKET_PRESETS.items()):
        if name in NEW_PRESETS:
            continue
        for b in preset:
            assert not b.all_sensors
            bd = bounds_of(b, pad_multiple=8)
            h.update(
                f"{name}/{b}:{bd.encoder},{bd.decoder},"
                f"{sorted(bd.decoded_per_modality.items())},"
                f"{sorted(bd.tokens_per_modality.items())},"
                f"{sorted(bd.encoded_per_bandset.items())}".encode()
            )
    assert h.hexdigest()[:16] == GOLDEN_BOUNDS


# ------------------------------------------------------------------ masks


@pytest.mark.parametrize(
    ("grid", "t"), [(3, 6), (1, 4), (4, 12), (5, 7), (2, 2), (1, 12)]
)
@pytest.mark.parametrize(("time_block", "s2_only"), [(0, 0.0), (3, 0.0), (0, 1.0)])
def test_full_sensor_masks_follow_the_rules(
    grid: int, t: int, time_block: int, s2_only: float
) -> None:
    """Missing data: all sensors encoded at shared months, the rest decoded; bounds."""
    valid = random_validity(500, t, np.random.default_rng(grid * 7 + t))
    asm = assembler(time_block, s2_only)
    masks = masks_from_seed(asm, valid, grid, t, 11, all_sensors=True)
    after = torch.rand(4)
    default = masks_from_seed(asm, valid, grid, t, 11)
    # The same draws as without the option: the RNG stream ends at the same place.
    assert torch.equal(torch.rand(4), after)
    full = check_full_sensor_masks(masks, default, valid, grid, t)
    assert full > 0.5 * len(masks[S2])
    check_bounds(masks, LeanBucket(1, grid, t, all_sensors=True))
    check_bounds(masks, LeanBucket(1, grid, t, all_sensors=True), pad_multiple=8)


def test_full_data_reaches_the_bounds() -> None:
    """Every token present: each sensor encodes half the months, decodes the rest."""
    grid, t = 3, 4
    valid = random_validity(64, t, np.random.default_rng(0), full=True)
    masks = masks_from_seed(assembler(), valid, grid, t, 0, all_sensors=True)
    bounds = bounds_of(LeanBucket(1, grid, t, all_sensors=True))
    cells = grid * grid
    for name in MT:
        assert ((masks[name] == ENC).flatten(1).sum(1) == cells * 2).all()
        assert ((masks[name] == DEC).flatten(1).sum(1) == cells * 2).all()
    enc = sum((masks[n] == ENC).flatten(1).sum(1) for n in MODALITIES)
    dec = sum((masks[n] == DEC).flatten(1).sum(1) for n in MODALITIES)
    assert (enc == bounds.encoder).all()
    assert (dec == bounds.decoder).all()


def test_time_blocks_apply_to_full_sensor_samples() -> None:
    """time_block = 2, 12 full months: every sensor decodes the same 2-month blocks."""
    grid, t = 2, 12
    valid = random_validity(32, t, np.random.default_rng(1), full=True)
    masks = masks_from_seed(assembler(2), valid, grid, t, 4, all_sensors=True)
    for b in range(32):
        rows = [masks[n][b, 0, 0, :, 0] for n in MT]
        assert all(torch.equal(rows[0], r) for r in rows[1:])
        decoded = (rows[0] == DEC).tolist()
        runs = "".join("d" if d else "e" for d in decoded).replace("e", " ").split()
        assert sum(decoded) == 6 and all(1 <= len(r) <= 2 for r in runs)


def test_s2_only_dropout_skips_full_sensor_samples() -> None:
    """encoder_subset_prob = 1: full-sensor samples still encode S1 and Landsat."""
    grid, t = 2, 6
    valid = random_validity(64, t, np.random.default_rng(2), full=True)
    masks = masks_from_seed(assembler(s2_only=1.0), valid, grid, t, 0, all_sensors=True)
    for name in MT:
        assert (masks[name] == ENC).flatten(1).any(1).all(), name


# ------------------------------------------------------------------ bounds


def test_token_bounds_of_full_sensor_buckets() -> None:
    """1.5x the encoder bound and every sensor's decoded months.

    Per modality: each sensor's decoded months (``grid^2 x hidden``), as the plain
    bucket's at t = 12; at odd t the plain bucket's random fill decodes more (31 > 9 x
    3), which only samples with data at one timestep (9 tokens) could use in a
    full-sensor bucket.
    """
    for grid, t, std, full, hidden in [
        (4, 12, (192, 192), (288, 384), 6),  # ps*_g4_t12: 3 x 16 x 6 (+ 6 maps x 16)
        (3, 7, (72, 85), (108, 135), 3),  # odd t: random fill decodes 31 > 9 x 3
        (1, 2, (2 + 1, 1 + 6), (3, 3 + 6), 1),  # grid 1: the single-token quirk
    ]:
        plain = bounds_of(LeanBucket(1, grid, t))
        alls = bounds_of(LeanBucket(1, grid, t, all_sensors=True))
        assert (plain.encoder, plain.decoder) == std
        assert (alls.encoder, alls.decoder) == full
        assert alls.decoded_per_modality == {
            **plain.decoded_per_modality,
            **{name: grid * grid * hidden for name in MT},
        }
        assert alls.encoded_per_bandset == plain.encoded_per_bandset
        assert alls.tokens_per_modality == plain.tokens_per_modality


def test_bucket_name_validation_and_query_cap() -> None:
    """Names carry _all; one timestep is refused; the cap never merges across masking."""
    bucket = LeanBucket(4, 4, 12, 1, batch_fraction=0.6, all_sensors=True)
    assert str(bucket) == "ps4_g4_t12_q1_f0.6_all"
    assert str(LeanBucket(4, 4, 12, 1)) == "ps4_g4_t12_q1"
    bucket.validate(crop_px=32)
    with pytest.raises(ValueError, match="one timestep"):
        LeanBucket(4, 4, 1, 4, all_sensors=True).validate()
    capped = cap_location_queries(
        [
            LeanBucket(4, 4, 12, 1, weight=1.0, batch_fraction=0.6),
            LeanBucket(4, 4, 12, 2, weight=1.0, batch_fraction=0.6),
            LeanBucket(4, 4, 12, 1, weight=0.5, batch_fraction=0.6, all_sensors=True),
        ],
        64,
    )
    assert [(str(b), b.weight) for b in capped] == [
        ("ps4_g4_t12_q2_f0.6", 2.0),
        ("ps4_g4_t12_q2_f0.6_all", 0.5),
    ]


# ------------------------------------------------------------------ presets


@pytest.mark.parametrize(
    ("name", "share", "sample_share"),
    [(NEW_PRESETS[0], 0.20, 0.149), (NEW_PRESETS[1], 0.09, 0.065)],
)
def test_presets(name: str, share: float, sample_share: float) -> None:
    """v13_like_wide2 plus all-sensor copies of the full-year eval-patch-size buckets."""
    base, preset = BUCKET_PRESETS["v13_like_wide2"], BUCKET_PRESETS[name]
    assert [str(b) for b in preset[: len(base)]] == [str(b) for b in base]
    assert [b.weight for b in preset[: len(base)]] == [b.weight for b in base]
    assert preset[0] is not base[0]
    extra = preset[len(base) :]
    assert [b.key for b in extra] == ALL3_KEYS
    originals = {b.key: b for b in V13_LIKE}
    scale = extra[0].weight / originals[ALL3_KEYS[0]].weight
    for b in extra:
        assert b.all_sensors and b.source is None and b.batch_fraction == 0.6
        # In proportion to v13_like's weights.
        assert b.weight == pytest.approx(scale * originals[b.key].weight, abs=1e-5)
        assert b.resolved_batch_size(256) == 154
        b.validate(crop_px=32)
    assert len({str(b) for b in preset}) == len(preset)
    weights = np.array([b.weight for b in preset])
    assert weights[len(base) :].sum() / weights.sum() == pytest.approx(share, abs=1e-4)
    rows = np.array([b.resolved_batch_size(256) for b in preset])
    samples = (weights * rows)[len(base) :].sum() / (weights * rows).sum()
    assert samples == pytest.approx(sample_share, abs=0.001)
    config = LeanDataLoaderConfig(
        work_dir="/tmp/x",
        global_batch_size=256,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=0,
        bucket_preset=name,
        masking_config=masking_config(),
    )
    assert [str(b) for b in config.resolved_buckets()] == [str(b) for b in preset]


def test_recipe_selects_the_preset(
    monkeypatch: pytest.MonkeyPatch,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_LEAN_BUCKETS=v13_like_wide2_all3: the preset, with the wide set attached."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    for var in ("FR_LEAN_BUCKETS", "FR_LEAN_MAX_QUERIES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide2_all3")
    config = lc.build_dataloader_config(common, 256)
    assert config.bucket_preset == "v13_like_wide2_all3"
    assert config.extra_sources is not None and WIDE_SOURCE in config.extra_sources
    names = [str(b) for b in config.resolved_buckets() if b.all_sensors]
    assert names == [
        "ps1_g4_t12_q1_f0.6_all",
        "ps2_g4_t12_q1_f0.6_all",
        "ps2_g4_t12_q2_f0.6_all",
        "ps4_g4_t12_q4_f0.6_all",
        "ps4_g4_t12_q2_f0.6_all",
        "ps4_g4_t12_q1_f0.6_all",
    ]
    # Config round trip (the trainer saves the experiment config).
    assert config.as_config_dict()["bucket_preset"] == "v13_like_wide2_all3"


# ------------------------------------------------------------------ CPU steps


@pytest.fixture(scope="module")
def preset_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Fixture sets with the preset's crop sizes: 32 px (main) and 64 px (wide)."""
    main = write_compact_set(tmp_path_factory.mktemp("main32"), crop=32, rows=12)
    wide = write_compact_set(tmp_path_factory.mktemp("wide64"), crop=64, rows=6, seed=5)
    return main, wide


def preset_loader(dirs: tuple[Path, Path], name: str, batch: int = 4) -> LeanDataLoader:
    """A lean loader with a named preset over the fixture sets."""
    main, wide = dirs
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        bucket_preset=name,
        num_io_threads=2,
        prefetch_batches=2,
        extra_sources={
            WIDE_SOURCE: CompactSourceConfig(
                compact_dir=str(wide), training_modalities=MODALITIES
            )
        },
    )
    source = CompactSourceConfig(
        compact_dir=str(main), training_modalities=MODALITIES
    ).build()
    loader = config.build(source)
    loader.reshuffle(1)
    return loader


def forced_batch(loader: LeanDataLoader, index: int, step: int = 0) -> Any:
    """The loader's batch at ``step`` with bucket ``index`` (real rows and windows)."""
    draw = loader.draw_bucket
    loader.draw_bucket = lambda s, rng: (index, None)  # type: ignore[method-assign]
    try:
        return loader._make_batch(step)
    finally:
        loader.draw_bucket = draw  # type: ignore[method-assign]


def lean_modules(loader: LeanDataLoader, *variants: dict[str, Any]) -> list[Any]:
    """The same small v1.3 model on the lean module (eager, fp32, CPU), per variant."""
    sys.path.insert(0, str(FAST_RECIPE))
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
    modules = []
    for flags in variants:
        module = LeanLatentMIMTrainModuleConfig(
            **fields, cuda_graphs=False, **flags
        ).build(copy.deepcopy(model), device=torch.device("cpu"))
        module._trainer = lean_bench.StubTrainer(loader)
        module.attach_lean_loader(loader)
        modules.append(module)
    return modules


# The C0 recipe's exact flags that the CPU step can run.
C0_FLAGS = {
    "skip_unused_tokens": True,
    "supervision_direct": True,
    "glue_rewrites": True,
    "drop_cloudy_targets": "cloud_snow",
}


def test_lean_steps_with_the_preset(
    preset_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """v13_like_wide2_all3 on the C0 flags: finite steps, shared grads, logged steps."""
    loader = preset_loader(preset_dirs, "v13_like_wide2_all3")
    buckets = loader.buckets
    full = [i for i, b in enumerate(buckets) if b.all_sensors]
    original = next(i for i, b in enumerate(buckets) if b.key == ALL3_KEYS[0])
    wide = next(i for i, b in enumerate(buckets) if b.source == WIDE_SOURCE)
    (module,) = lean_modules(loader, C0_FLAGS)
    grads = None
    recorded: dict[str, float] = {}

    def record(name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        recorded[name] = float(value)

    module._trainer.record_metric = record  # type: ignore[union-attr]
    for k, index in enumerate([*full, original, wide, full[0]]):
        batch = forced_batch(loader, index, step=k % loader.total_batches)
        out = module.run_lean_step(batch)
        assert torch.isfinite(out).all(), buckets[index]
        assert module._grad_params is not None
        current = [p.grad for p in module._grad_params]
        grads = grads or current
        assert all(a is b for a, b in zip(grads, current))
        module.optim_step()
        recorded.clear()
        module.train_batch(batch)
        assert recorded["lean/all_sensors"] == float(index in full)
        assert recorded["lean/extra_source"] == float(index == wide)
    for index in full:
        state = module._states[index]
        assert state.bounds == module.bounds_for(buckets[index])
        assert state.inputs["raw/sentinel2_l2a"].shape[0] == 2  # 0.6 x 4 rows
        plain = module.bounds_for(buckets[original])
        assert state.bounds.encoder == 3 * plain.encoder // 2


def test_off_presets_do_not_log_all_sensors(
    preset_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """v13_like_wide2: no lean/all_sensors metric (the step's metrics as before)."""
    loader = preset_loader(preset_dirs, "v13_like_wide2")
    (module,) = lean_modules(loader, C0_FLAGS)
    recorded: dict[str, float] = {}

    def record(name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        recorded[name] = float(value)

    module._trainer.record_metric = record  # type: ignore[union-attr]
    module.train_batch(forced_batch(loader, 0))
    assert "lean/all_sensors" not in recorded and "lean/patch_size" in recorded


@pytest.mark.parametrize("key", PIXEL_QUERY_KEYS)
def test_full_sensor_steps_are_exact_under_the_static_bounds(
    preset_dirs: tuple[Path, Path],
    key: tuple[int, int, int, int],
    highest_precision: None,  # noqa: F811
) -> None:
    """The exact speed-ups (static per-band-set/modality bounds) keep losses and grads.

    The plain step truncates nothing but the padding to the bucket bounds, the fast
    one also embeds and targets within the per-band-set and per-modality bounds: if a
    full-sensor mask exceeded them, the two would differ.
    """
    loader = preset_loader(preset_dirs, "v13_like_wide2_all3")
    index = next(
        i for i, b in enumerate(loader.buckets) if b.key == key and b.all_sensors
    )
    plain, fast = lean_modules(
        loader, {}, {k: v for k, v in C0_FLAGS.items() if k != "drop_cloudy_targets"}
    )
    batch = forced_batch(loader, index, step=1)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(fast, batch)
    names = plain._states[index].metric_names
    for name, a, b in zip(names, out_a, out_b):
        torch.testing.assert_close(b, a, rtol=2e-5, atol=2e-6, msg=name)
    assert len(grads_a) == len(grads_b)
    names = {id(p): n for n, p in plain.model.named_parameters()}
    assert plain._grad_params is not None
    for p, a, b in zip(plain._grad_params, grads_a, grads_b):
        # Float rounding (a dropped token would move whole gradients). The student
        # path (pooler student, distillation head) differs by up to ~2e-4 at ps4 with
        # per-pixel queries under skip_unused_tokens, on the default-masked bucket
        # too (~3e-5); the encoder and decoder agree to ~1e-6.
        loose = names[id(p)].startswith(
            ("location_token_distillation_head.", "encoder.attention_pooler.student.")
        )
        atol = 1e-3 if loose else 1e-5
        torch.testing.assert_close(b, a, rtol=1e-4, atol=atol, msg=names[id(p)])


def test_full_sensor_sample_lengths_fit_the_bounds(
    preset_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """The assembled full-sensor batch: dynamic lengths <= bounds, the same loss."""
    from olmoearth_pretrain.data.collate import count_seq_lengths

    loader = preset_loader(preset_dirs, "v13_like_wide2_all3", batch=6)
    index = next(i for i, b in enumerate(loader.buckets) if b.all_sensors)
    bucket = loader.buckets[index]
    (module,) = lean_modules(loader, {})
    data = forced_batch(loader, index, step=1).data
    assert module._assembler is not None
    sample = module._assembler(
        data.raw,
        data.col0,
        data.slots,
        data.valid_mt,
        data.present,
        data.timestamps,
        patch_size=bucket.patch_size,
        grid=bucket.grid,
        all_sensors=True,
    )
    encoded = torch.stack(
        [(getattr(sample, f"{n}_mask") == ENC).flatten(1).any(1) for n in MT]
    )
    assert encoded.all(0).any()  # some sample's encoder sees all three sensors
    seq = count_seq_lengths(sample, bucket.patch_size, set(sample.modalities))
    seq = seq.amax(0).tolist()
    bounds = module.bounds_for(bucket)
    assert seq[0] <= bounds.encoder and seq[1] <= bounds.decoder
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


def test_full_sensor_step_with_compile_glue(
    preset_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """compile_glue (the C0 path compiles the assembler): the eager step's numbers."""
    loader = preset_loader(preset_dirs, "v13_like_wide2_all3")
    index = next(i for i, b in enumerate(loader.buckets) if b.all_sensors)
    original = next(
        i
        for i, b in enumerate(loader.buckets)
        if b.key == loader.buckets[index].key and not b.all_sensors
    )
    flags = {k: v for k, v in C0_FLAGS.items() if k != "drop_cloudy_targets"}
    plain, compiled = lean_modules(loader, flags, {**flags, "compile_glue": True})
    for i in (index, original):
        batch = forced_batch(loader, i, step=1)
        out_a, grads_a = step(plain, batch)
        out_b, grads_b = step(compiled, batch)
        torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
        assert len(grads_a) == len(grads_b)
        for a, b in zip(grads_a, grads_b):
            torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)
