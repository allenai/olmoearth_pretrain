"""Tests of the legend-driven label heads on the lean path (FR_LABELHEADS; CPU).

``FR_LABELHEADS`` adds, per named side layer (``lcside`` on the main sets, ``tropics``
on an extra-rows set, ...), a zero-initialized head on the location tokens scored by a
class-balanced soft-target cross-entropy per legend channel (255 = ignore). A row of a
set without the layer is invalid for that head. The fixture layers here follow the two
builders' ``meta.json`` styles: LCSIDE (``channels`` at the top level) and TROPICS
(``legend.channels``).

The ``test_real_*`` tests read the built layers on Weka (skipped without them).
"""

import copy
import hashlib
import json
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
from olmoearth_pretrain.nn.supervision_head import class_balance_weights
from olmoearth_pretrain.train.lean.buckets import WIDE_SOURCE, LeanBucket
from olmoearth_pretrain.train.lean.eucrop import EUCROP, eucrop_ce_sums
from olmoearth_pretrain.train.lean.eucrop import head_dim as eucrop_head_dim
from olmoearth_pretrain.train.lean.labelhead import (
    IGNORE,
    HeadOptions,
    LabelHead,
    LabelTargets,
    head_config,
    parse_spec,
    read_legend,
    read_meta,
)
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
    write_compact_set,
)
from tests.unit.train.test_lean_eucrop import (
    EC_ROWS,
    ec_module,
    first_batch,
    perturb,
    reference_shares,
    write_eucrop_layer,
)
from tests.unit.train.test_lean_eucrop import tiny_model as eucrop_tiny_model
from tests.unit.train.test_lean_osmlu import lean_module as osmlu_lean_module
from tests.unit.train.test_lean_osmlu import tiny_model as osmlu_tiny_model
from tests.unit.train.test_lean_osmlu import write_side_layer
from tests.unit.train.test_lean_pheno import EXACT
from tests.unit.train.test_lean_pheno import lean_module as pheno_lean_module
from tests.unit.train.test_lean_pheno import tiny_model as pheno_tiny_model
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    step,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402

DATASETS = Path("/weka/dfive-default/josiah/fast_recipe/datasets")
LC, TP = "lcside", "tropics"
# The fixture legends: LCSIDE's channels and TROPICS's (class counts as built).
LC_CHANNELS = (("glance_l2", 14), ("glance_l1", 7), ("leaf_type", 3), ("leaf_form", 3))
TP_CHANNELS = (("palm", 3), ("palm_any", 2), ("fine", 18), ("crop", 2))
TP_ROWS = 30

# Digests of one lean step of the tiny model with every flag of this option off (every
# metric name and value, every named gradient; 1 intra-op thread, full fp32 matmuls),
# from the base commit 535448019 (josiah/fast-recipe before the option; scratch script
# lh_off_digests.py, the same computation as :func:`off_step_digests`).
GOLDEN_OFF = {
    "2,3,5,1,plain": "04efb9abf3824e3c",
    "2,3,5,1,pheno": "6fc47c5ad328a1b3",
    "2,3,5,1,osmlu": "d1320abd6a51b39a",
    "2,3,5,1,eucrop_extra": "3084a716fce0f5aa",
    "2,3,5,1,eucrop_main": "a44f9289877f362d",
    "4,2,6,2,plain": "703d3eff3e96f7e0",
    "4,2,6,2,pheno": "fc0c38e82158bf63",
    "4,2,6,2,osmlu": "936914d6984f095d",
    "4,2,6,2,eucrop_extra": "6c0fbd771d8b0f67",
    "4,2,6,2,eucrop_main": "1e82dddaab06e4d7",
}


# ------------------------------------------------------------------ fixtures


def write_label_layer(
    compact: Path,
    root: Path,
    layer: str,
    channels: tuple[tuple[str, int], ...],
    seed: int = 0,
    style: str = "legend",
    empty: tuple[str, ...] = (),
    skew: float = 0.0,
) -> Path:
    """A label-head side layer on ``compact`` in a builder's ``meta.json`` style.

    Channel ``k`` holds ``(worldcover + cdl + 3k) % (K + 3)`` (so values ``K..K+2``
    fall outside the legend), class 0 at a random share ``skew`` of the pixels, 255 at
    random pixels, and 255 everywhere for ``empty`` channels. ``style``: ``"legend"``
    (TROPICS: ``legend.channels``) or ``"channels"`` (LCSIDE: top-level ``channels``,
    ``legend.channels`` a name -> classes dict).
    """
    meta = json.loads((compact / "meta.json").read_text())
    rows, crop = meta["num_rows"], meta["crop_px"]
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    wc = np.load(compact / "worldcover.npy")[..., 0, 0].astype(np.int64)
    cdl = np.load(compact / "cdl.npy")[..., 0, 0].astype(np.int64)
    planes = []
    for k, (name, num) in enumerate(channels):
        plane = (wc + cdl + 3 * k) % (num + 3)
        plane[rng.random(plane.shape) < skew] = 0
        plane[rng.random(plane.shape) < 0.15] = IGNORE
        if name in empty:
            plane[:] = IGNORE
        planes.append(plane)
    array = np.stack(planes, -1).astype(np.uint8)[:, :, :, None, :]
    np.save(root / f"{layer}.npy", array)
    valid = rng.random(rows) > 0.25
    np.save(root / "valid.npy", valid)
    classes = {name: [f"{name}_{c}" for c in range(num)] for name, num in channels}
    (root / "stats").mkdir()
    stats: dict[str, Any] = {}
    for k, (name, num) in enumerate(channels):
        values = array[valid][..., 0, k]
        stats[f"{name}_px"] = np.bincount(values[values < num], minlength=num)
        stats[f"{name}_classes"] = np.array(classes[name])
    np.savez(root / "stats" / f"{layer}_px.npz", **stats)
    entries = [
        {"channel": k, "name": name, "classes": classes[name], "description": "x"}
        for k, (name, _) in enumerate(channels)
    ]
    side_meta: dict[str, Any] = {
        "format_version": 1,
        "layer": layer,
        "build_id": f"{layer}-{seed}",
        "parent_build_id": meta["build_id"],
        "num_rows": rows,
        "crop_px": crop,
        "array": {
            "file": f"{layer}.npy",
            "shape": list(array.shape),
            "dtype": "uint8",
        },
    }
    if style == "legend":
        side_meta["legend"] = {"ignore": IGNORE, "channels": entries}
    else:
        side_meta["ignore"] = IGNORE
        side_meta["channels"] = [{**e, "ignore": IGNORE} for e in entries]
        side_meta["legend"] = {"ignore": IGNORE, "channels": classes}
    (root / "meta.json").write_text(json.dumps(side_meta))
    return root


@pytest.fixture(scope="module")
def lc_dir(compact_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:  # noqa: F811
    """An LCSIDE-style layer on the main fixture set."""
    root = tmp_path_factory.mktemp("lc") / "compact_lcside"
    return write_label_layer(compact_dir, root, LC, LC_CHANNELS, style="channels")


@pytest.fixture(scope="module")
def tp_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """An 8 px extra set and its TROPICS-style layer (crop channel all 255)."""
    tp = write_compact_set(tmp_path_factory.mktemp("tp"), rows=TP_ROWS, seed=13)
    side = write_label_layer(
        tp, Path(f"{tp}_{TP}"), TP, TP_CHANNELS, seed=1, empty=("crop",)
    )
    return tp, side


@pytest.fixture(scope="module")
def ec_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """An 8 px extra set and its eucrop layer (as test_lean_eucrop's)."""
    ec = write_compact_set(tmp_path_factory.mktemp("ec"), rows=EC_ROWS, seed=11)
    return ec, write_eucrop_layer(ec, Path(f"{ec}_{EUCROP}"))


def config_of(side: Path, layer: str, **options: Any) -> dict[str, Any]:
    """The train module's ``label_heads`` entry of a fixture layer."""
    opts = HeadOptions(layer, **options)
    stats = str(side / "stats" / f"{layer}_px.npz") if opts.class_balance else None
    return head_config(opts, read_meta(str(side)), stats)


def tiny_model(heads: dict[str, dict[str, int]] | None, eucrop: bool = False) -> Any:
    """The tiny v1.3 model of the lean tests (2 encoder blocks), with these heads."""
    common = lean_bench.common_components("labelheads_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    config.label_heads = heads
    if eucrop:
        config.eucrop_head_dim = eucrop_head_dim()
    torch.manual_seed(0)
    model = config.build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


def model_for(
    configs: list[dict[str, Any]], eucrop: bool = False, hidden: int = 0
) -> Any:
    """The tiny model with a head per config (perturbed off zero)."""
    heads = {
        c["layer"]: {"dim": LabelHead.from_config(c).dim, "hidden": hidden}
        for c in configs
    }
    model = tiny_model(heads, eucrop)
    for k, c in enumerate(configs):
        perturb(model.label_heads[c["layer"]], seed=7 + k)
    if eucrop:
        perturb(model.eucrop_head)
    return model


def make_loader(
    main: Path,
    main_side: dict[str, str] | None,
    extra: dict[str, CompactSourceConfig] | None = None,
    extra_rows: dict[str, float] | None = None,
    buckets: list[LeanBucket] | None = None,
    batch: int = 24,
) -> LeanDataLoader:
    """A loader over the main fixture set (with ``main_side``) and extra sources."""
    loader = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=buckets or [LeanBucket(2, 3, 5, 1)],
        num_io_threads=2,
        prefetch_batches=2,
        extra_sources=extra,
        extra_rows=extra_rows,
    ).build(
        CompactSourceConfig(
            compact_dir=str(main),
            training_modalities=MODALITIES,
            side_layers=main_side,
        ).build()
    )
    loader.reshuffle(1)
    return loader


def source(compact: Path, side: dict[str, str] | None) -> CompactSourceConfig:
    """An extra source config with these side layers."""
    return CompactSourceConfig(
        compact_dir=str(compact), training_modalities=MODALITIES, side_layers=side
    )


def lh_module(loader: LeanDataLoader, model: Any, **flags: Any) -> Any:
    """The lean module (eager, fp32, CPU) on the loader, bucket 0 prepared."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("labelheads_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module


def batch_from(loader: LeanDataLoader, source_name: str | None) -> Any:
    """The first batch (over a few epochs) whose rows come from ``source_name``."""
    for epoch in range(1, 8):
        loader.reshuffle(epoch)
        for i in range(loader.total_batches):
            batch = loader._make_batch(i)
            if batch.data.extra_rows == source_name:
                return batch
    raise AssertionError(f"no batch from {source_name}")


def metrics_of(module: Any, out: torch.Tensor) -> dict[str, float]:
    """The step's metrics by name."""
    return {n: float(v) for n, v in zip(module._states[0].metric_names, out)}


# ------------------------------------------------------------------ spec and legend


def test_parse_spec() -> None:
    """Defaults, every key, several layers; bad entries are refused."""
    assert parse_spec("") == []
    (a,) = parse_spec("lcside")
    assert a == HeadOptions("lcside")
    assert (a.weight, a.hidden, a.class_balance, a.class_balance_cap) == (
        0.1,
        0,
        0.0,
        10.0,
    )
    a, b = parse_spec(
        "lcside:w=0.2:hidden=64:cb=0.5:cbcap=none:dir=/d/fr_c32_lcside:"
        "dirwide=/d/fr_c64_lcside:chw=glance_l2=1+glance_l1=0.5, "
        "tropics:stats=/s.npz:dir=none:chw=crop=0"
    )
    assert a == HeadOptions(
        "lcside", 0.2, 64, 0.5, None, "/d/fr_c32_lcside", "/d/fr_c64_lcside", None,
        {"glance_l2": 1.0, "glance_l1": 0.5},
    )  # fmt: skip
    assert b == HeadOptions("tropics", stats="/s.npz", channel_weights={"crop": 0.0})
    for bad, match in (
        ("eucrop", "must match"),
        ("Bad", "must match"),
        ("lcside:nope=1", "bad option"),
        ("lcside:w", "bad option"),
        ("lcside:w=1:w=2", "bad option"),
        ("lcside:w=0", "w must be > 0"),
        ("lcside:cbcap=0.5", "cbcap"),
        ("lcside:chw=a", "bad chw"),
        ("lcside:chw=a=1+a=2", "bad chw"),
        ("lcside:chw=a=-1", "channel weights"),
        ("lcside,lcside", "twice"),
    ):
        with pytest.raises(ValueError, match=match):
            parse_spec(bad)


def test_read_legend_both_styles_and_checks(
    lc_dir: Path, tp_dirs: tuple[Path, Path]
) -> None:
    """LCSIDE (top-level channels) and TROPICS (legend.channels) metas; bad legends."""
    lc = read_legend(read_meta(str(lc_dir)), LC)
    assert [(c.name, c.channel, len(c.classes)) for c in lc] == [
        (name, k, num) for k, (name, num) in enumerate(LC_CHANNELS)
    ]
    tp = read_legend(read_meta(str(tp_dirs[1])), TP)
    assert [c.name for c in tp] == [name for name, _ in TP_CHANNELS]
    assert all(c.weight == 1.0 for c in lc + tp)
    base = read_meta(str(tp_dirs[1]))
    entries = base["legend"]["channels"]

    def with_channels(channels: list[dict[str, Any]]) -> dict[str, Any]:
        return {**base, "legend": {"ignore": IGNORE, "channels": channels}}

    weighted: list[dict[str, Any]] = [dict(entries[0], weight=0.25), *entries[1:]]
    assert read_legend(with_channels(weighted), TP)[0].weight == 0.25
    cases: list[tuple[list[dict[str, Any]], str]] = [
        ([], "no channel list"),
        ([dict(entries[0], ignore=1)], "is a class index"),
        ([entries[0], dict(entries[1], name="palm")], "repeated channel names"),
        ([entries[0], dict(entries[1], channel=0)], "repeated channel indices"),
        ([dict(entries[0], channel=4)], "is channel 4"),
        ([dict(entries[0], classes=["a", "a"])], "repeats a class"),
        ([dict(entries[0], name="Bad name")], "bad channel name"),
        ([{"name": "x"}], "needs a name and classes"),
    ]
    for channels, match in cases:
        with pytest.raises(ValueError, match=match):
            read_legend(with_channels(channels), TP)


def test_head_config_weights_and_checks(lc_dir: Path) -> None:
    """Chw overrides the legend's weights; 0 drops a channel; names are checked."""
    meta = read_meta(str(lc_dir))
    cfg = head_config(HeadOptions(LC, weight=0.3), meta, None)
    head = LabelHead.from_config(cfg)
    assert head.weight == 0.3 and head.dim == sum(n for _, n in LC_CHANNELS)
    assert [c.weight for c in head.channels] == [1.0] * 4
    cfg = head_config(
        HeadOptions(LC, channel_weights={"glance_l1": 0.5, "leaf_type": 0}), meta, None
    )
    head = LabelHead.from_config(cfg)
    assert [(c.name, c.channel, c.weight) for c in head.channels] == [
        ("glance_l2", 0, 1.0),
        ("glance_l1", 1, 0.5),
        ("leaf_form", 3, 1.0),
    ]
    assert head.dim == 14 + 7 + 3
    with pytest.raises(ValueError, match="chw names"):
        head_config(HeadOptions(LC, channel_weights={"nope": 1}), meta, None)
    zero = {name: 0.0 for name, _ in LC_CHANNELS}
    with pytest.raises(ValueError, match="every channel weight is 0"):
        head_config(HeadOptions(LC, channel_weights=zero), meta, None)
    with pytest.raises(ValueError, match="needs >= 0"):
        LabelHead.from_config({**cfg, "class_balance": 0.5, "stats": None})
    with pytest.raises(ValueError, match="needs layer and channels"):
        LabelHead.from_config({**cfg, "extra_key": 1})


def test_legend_check_refuses_mismatched_layers(
    lc_dir: Path, tp_dirs: tuple[Path, Path]
) -> None:
    """Another legend (classes, channel index, missing channel) is refused."""
    head = LabelHead.from_config(config_of(lc_dir, LC))
    meta = read_meta(str(lc_dir))
    head.check_legend(meta, "same")
    renamed = copy.deepcopy(meta)
    renamed["channels"][1]["classes"][0] = "other"
    moved = copy.deepcopy(meta)
    moved["channels"][0]["channel"], moved["channels"][1]["channel"] = 1, 0
    fewer = copy.deepcopy(meta)
    fewer["channels"] = fewer["channels"][:2]
    for bad in (renamed, moved, fewer):
        with pytest.raises(ValueError, match="one legend for every set"):
            head.check_legend(bad, "bad")
    with pytest.raises(ValueError, match="one legend for every set"):
        head.check_legend(read_meta(str(tp_dirs[1])), "tropics")
    # A dropped channel need not match.
    cfg = config_of(lc_dir, LC, channel_weights={"leaf_form": 0})
    LabelHead.from_config(cfg).check_legend(
        fewer | {"channels": meta["channels"][:3]}, ""
    )


# ------------------------------------------------------------------ targets and loss


@pytest.mark.parametrize(("pixels", "q"), [(8, 1), (8, 4), (12, 2), (16, 8)])
def test_targets_match_the_reference(pixels: int, q: int) -> None:
    """Per scored channel its class shares; 255, out-of-legend and invalid rows: none."""
    rng = np.random.default_rng(pixels * 7 + q)
    b, s = 5, pixels + 3
    side = rng.integers(0, 20, size=(b, pixels, s, 1, 4)).astype(np.uint8)
    side[rng.random(side.shape) < 0.2] = IGNORE
    col0 = rng.integers(0, s - pixels + 1, size=b)
    valid = rng.random(b) > 0.3
    valid[0] = True
    channels = [
        {"name": "a", "channel": 2, "classes": [f"a{i}" for i in range(5)]},
        {"name": "b", "channel": 0, "classes": [f"b{i}" for i in range(17)]},
    ]
    head = LabelHead.from_config({"layer": "x", "channels": channels})
    out = LabelTargets(head)(
        torch.from_numpy(side),
        torch.from_numpy(col0),
        torch.from_numpy(valid),
        pixels,
        q,
    )
    assert out.shape == (b, (pixels // q) ** 2, 5 + 17 + 1)
    a, bb = head.split(out[..., :-1])
    want_a = reference_shares(side, col0, valid, pixels, q, 2, 5)
    want_b = reference_shares(side, col0, valid, pixels, q, 0, 17)
    np.testing.assert_allclose(a.numpy(), want_a, atol=1e-6)
    np.testing.assert_allclose(bb.numpy(), want_b, atol=1e-6)
    # The labelled share: pixels with a class in channel a or b.
    crop = np.stack([side[i, :, col0[i] : col0[i] + pixels, 0] for i in range(b)])
    any_px = ((crop[..., 2] < 5) | (crop[..., 0] < 17)) & valid[:, None, None]
    n = pixels // q
    want = any_px.reshape(b, n, q, n, q).mean((2, 4)).reshape(b, n * n)
    np.testing.assert_allclose(out[..., -1].numpy(), want, atol=1e-6)
    assert not out[~torch.from_numpy(valid)].any()


def test_class_weights_from_the_stats(lc_dir: Path, tmp_path: Path) -> None:
    """class_balance_weights of each channel's counts; names checked; empty: ones."""
    head = LabelHead.from_config(config_of(lc_dir, LC, class_balance=0.5))
    weights = head.class_weights()
    with np.load(lc_dir / "stats" / f"{LC}_px.npz") as f:
        for c, w in zip(head.channels, weights):
            np.testing.assert_allclose(
                w, class_balance_weights(f[f"{c.name}_px"], 0.5, 10.0)
            )
    assert any(w.std() > 0 for w in weights)
    plain = LabelHead.from_config(config_of(lc_dir, LC))
    assert all((w == 1).all() for w in plain.class_weights())
    with np.load(lc_dir / "stats" / f"{LC}_px.npz") as f:
        stats = dict(f)
    stats["glance_l1_px"] = np.zeros(7)
    stats["leaf_type_classes"] = np.array(["x", "y", "z"])
    np.savez(tmp_path / "s.npz", **stats)
    cfg = config_of(lc_dir, LC, class_balance=0.5, channel_weights={"leaf_type": 0})
    cfg["stats"] = str(tmp_path / "s.npz")
    w = LabelHead.from_config(cfg).class_weights()
    assert (w[1] == 1).all()
    cfg = config_of(lc_dir, LC, class_balance=0.5)
    cfg["stats"] = str(tmp_path / "s.npz")
    with pytest.raises(ValueError, match="leaf_type's classes"):
        LabelHead.from_config(cfg).class_weights()


# ------------------------------------------------------------------ off


def full_digest(module: Any, batch: Any) -> str:
    """Every metric name and value and every named gradient of one step."""
    values, grads = step(module, batch)
    h = hashlib.sha256()
    h.update(json.dumps(module._states[0].metric_names).encode())
    h.update(values.numpy().tobytes())
    names = {id(p): n for n, p in module.model.named_parameters()}
    for p, g in zip(module._grad_params, grads):
        h.update(names[id(p)].encode())
        h.update(g.numpy().tobytes())
    return h.hexdigest()[:16]


def off_step_digests(root: Path) -> dict[str, str]:
    """The off cases: plain / phenology / OSM land use / EuroCrops (extra + main step).

    1 intra-op thread and full fp32 matmuls (CPU reductions split by the thread count).
    """
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    try:
        compact = write_compact_set(root / "compact")
        osm_side = write_side_layer(compact, root / "osm_side")
        ec = write_compact_set(root / "ec", rows=EC_ROWS, seed=11)
        ec_side = write_eucrop_layer(ec, root / "ec_side" / "eucrop")
        out = {}
        for p, g, t, q in ((2, 3, 5, 1), (4, 2, 6, 2)):
            bucket = LeanBucket(p, g, t, q)
            key = f"{p},{g},{t},{q}"
            model = pheno_tiny_model(False)
            module, batch = pheno_lean_module(compact, bucket, model, **EXACT)
            assert not module.label_heads and module.model.label_heads is None
            out[f"{key},plain"] = full_digest(module, batch)
            model = pheno_tiny_model(True)
            perturb(model.pheno_head)
            module, batch = pheno_lean_module(
                compact, bucket, model, pheno_target=True, **EXACT
            )
            out[f"{key},pheno"] = full_digest(module, batch)
            model = osmlu_tiny_model(True)
            perturb(model.landuse_head)
            module, batch = osmlu_lean_module(
                compact, osm_side, bucket, model, osm_landuse=True, **EXACT
            )
            out[f"{key},osmlu"] = full_digest(module, batch)
            model = eucrop_tiny_model(True)
            perturb(model.eucrop_head)
            module, loader = ec_module(
                compact, ec, ec_side, bucket, copy.deepcopy(model), eucrop=True, **EXACT
            )
            for kind in ("extra", "main"):
                batch = first_batch(loader, extra=kind == "extra")
                out[f"{key},eucrop_{kind}"] = full_digest(module, batch)
        return out
    finally:
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)


def test_off_is_the_step_before_the_option(tmp_path: Path) -> None:
    """Off: every step (metrics, values, gradients) is bitwise the base commit's."""
    assert off_step_digests(tmp_path) == GOLDEN_OFF


def test_default_off_builds_nothing() -> None:
    """No label heads by default: the model's module tree is the one before."""
    model = tiny_model(None)
    assert model.label_heads is None
    assert not any(n.startswith("label_heads") for n, _ in model.named_parameters())


# ------------------------------------------------------------------ the module


def test_settings_are_checked(
    compact_dir: Path,  # noqa: F811
    lc_dir: Path,
    tp_dirs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """On: needs the model's head of the legend's width, a labelled source, one view."""
    cfg = config_of(lc_dir, LC)
    loader = make_loader(compact_dir, {LC: str(lc_dir)})
    with pytest.raises(ValueError, match="model built with label_heads"):
        lh_module(loader, tiny_model(None), label_heads=[cfg])
    with pytest.raises(ValueError, match="no such head"):
        lh_module(
            loader, tiny_model({"other": {"dim": 3, "hidden": 0}}), label_heads=[cfg]
        )
    with pytest.raises(ValueError, match="must output 27"):
        lh_module(loader, tiny_model({LC: {"dim": 5, "hidden": 0}}), label_heads=[cfg])
    with pytest.raises(ValueError, match="num_views"):
        lh_module(
            loader, model_for([cfg]), label_heads=[cfg], num_views=2,
            view_contrast="none",
        )  # fmt: skip
    with pytest.raises(ValueError, match="twice"):
        lh_module(loader, model_for([cfg]), label_heads=[cfg, cfg])
    with pytest.raises(ValueError, match="needs a loader source"):
        lh_module(make_loader(compact_dir, None), model_for([cfg]), label_heads=[cfg])
    # A second set with the layer under another legend (glance_l1 with 6 classes).
    tp, _ = tp_dirs
    channels = (LC_CHANNELS[0], ("glance_l1", 6), *LC_CHANNELS[2:])
    tp_lc = write_label_layer(tp, tmp_path / "tp_lc", LC, channels, style="channels")
    other = make_loader(
        compact_dir, {LC: str(lc_dir)}, {"tp": source(tp, {LC: str(tp_lc)})}
    )
    with pytest.raises(ValueError, match="one legend for every set"):
        lh_module(other, model_for([cfg]), label_heads=[cfg])


def test_head_is_zero_init_and_keeps_the_other_weights(lc_dir: Path) -> None:
    """Zero output at init; forked RNG: every other weight as without the heads."""
    heads = {LC: {"dim": 27, "hidden": 0}, TP: {"dim": 25, "hidden": 16}}
    with_heads = tiny_model(heads)
    without = dict(tiny_model(None).named_parameters())
    named = dict(with_heads.named_parameters())
    extra = [n for n in named if n not in without]
    assert extra and all(n.startswith("label_heads.") for n in extra)
    assert [n for n in named if not n.startswith("label_heads.")] == list(without)
    for name, p in without.items():
        assert torch.equal(p, named[name]), name
    assert list(with_heads.label_heads) == [LC, TP]
    assert len(with_heads.label_heads[TP]) == 4  # LN, Linear, GELU, Linear
    for name, spec in heads.items():
        out = with_heads.label_heads[name](torch.randn(3, 5, 192))
        assert out.shape == (3, 5, spec["dim"]) and not out.any()


@pytest.mark.parametrize("bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(4, 2, 6, 2)])
def test_zero_init_head_keeps_the_step_but_the_term(
    compact_dir: Path,  # noqa: F811
    lc_dir: Path,
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
) -> None:
    """At init: everything but the term bitwise unchanged; the term is log K per channel.

    The v1.3 losses, metrics and every other gradient; only the head's last Linear gets
    a gradient (its LayerNorm sits behind a zero Linear).
    """
    cfg = config_of(lc_dir, LC)
    loader = make_loader(compact_dir, {LC: str(lc_dir)}, buckets=[bucket])
    plain = lh_module(loader, tiny_model(None), **EXACT)
    on = lh_module(
        loader, tiny_model({LC: {"dim": 27, "hidden": 0}}), label_heads=[cfg], **EXACT
    )
    batch = batch_from(loader, None)
    assert batch.data.side_valid[LC].any()
    out_p, _ = step(plain, batch)
    out_o, _ = step(on, batch)
    names_p, names_o = plain._states[0].metric_names, on._states[0].metric_names
    lc_names = [n for n in names_o if n.startswith(f"{LC}/")]
    ch = [name for name, _ in LC_CHANNELS]
    assert lc_names == [
        *(f"{LC}/loss_{c}" for c in ch),
        *(f"{LC}/acc_{c}" for c in ch),
        f"{LC}/valid_rows",
        f"{LC}/valid_frac",
        f"{LC}/labelled",
        *(f"{LC}/{kind}_{c}" for kind in ("nll", "hit", "px") for c in ch),
    ]
    assert [n for n in names_o if n not in lc_names] == names_p
    values = dict(zip(names_o, out_o))
    for i, name in enumerate(names_p):
        assert torch.equal(values[name], out_p[i]), name
    grads_p = {
        n: p.grad for n, p in plain.model.named_parameters() if p.grad is not None
    }
    grads_o = {n: p.grad for n, p in on.model.named_parameters() if p.grad is not None}
    head = {n for n, _ in on.model.named_parameters() if n.startswith("label_heads.")}
    assert set(grads_o) - set(grads_p) == head
    for name, g in grads_p.items():
        assert torch.equal(g, grads_o[name]), name
    for name in head:
        if name.startswith(f"label_heads.{LC}.1."):
            assert grads_o[name].abs().max() > 0, name
        else:
            assert not grads_o[name].any(), name
    for name, num in LC_CHANNELS:
        torch.testing.assert_close(
            values[f"{LC}/loss_{name}"], torch.tensor(float(np.log(num)))
        )
    assert float(values[f"{LC}/valid_rows"]) > 0
    assert 0 < float(values[f"{LC}/valid_frac"]) < 1


def test_invalid_rows_carry_no_loss(
    compact_dir: Path,  # noqa: F811
    lc_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """Invalid rows (whatever their labels) carry nothing; all invalid: no term."""
    cfg = config_of(lc_dir, LC)
    model = model_for([cfg])
    loader = make_loader(compact_dir, {LC: str(lc_dir)})
    a = lh_module(loader, copy.deepcopy(model), label_heads=[cfg])
    b = lh_module(loader, copy.deepcopy(model), label_heads=[cfg])
    batch = batch_from(loader, None)
    data = batch.data
    invalid = ~data.side_valid[LC]
    assert invalid.any() and (~invalid).any()
    out_a, grads_a = step(a, batch)
    data.side[LC][invalid] = (data.side[LC][invalid] + 5) % 9
    out_b, grads_b = step(b, batch)
    assert torch.equal(out_a, out_b)
    for x, y in zip(grads_a, grads_b):
        assert torch.equal(x, y)
    data.side_valid[LC][:] = False
    out, grads = step(b, batch)
    values = metrics_of(b, out)
    for name, _ in LC_CHANNELS:
        assert values[f"{LC}/loss_{name}"] == 0.0
        assert values[f"{LC}/px_{name}"] == 0.0
    assert values[f"{LC}/valid_frac"] == 0.0 and values[f"{LC}/labelled"] == 0.0
    names = [n for n, p in b.model.named_parameters() if p.grad is not None]
    for name, g in zip(names, grads):
        if name.startswith("label_heads."):
            assert not g.any(), name


def test_mixed_sets_give_each_head_its_own_rows(
    compact_dir: Path,  # noqa: F811
    lc_dir: Path,
    tp_dirs: tuple[Path, Path],
    ec_dirs: tuple[Path, Path],
    highest_precision: None,  # noqa: F811
) -> None:
    """Main rows (lcside), EuroCrops rows and tropics rows: each head its own rows only.

    Each step reads one source; a source's rows are valid only for the heads whose
    layer it carries (the batch's validity, the metrics and the heads' gradients).
    """
    tp, tp_side = tp_dirs
    ec, ec_side = ec_dirs
    lc_cfg, tp_cfg = config_of(lc_dir, LC), config_of(tp_side, TP)
    loader = make_loader(
        compact_dir,
        {LC: str(lc_dir)},
        {
            "ec": source(ec, {EUCROP: str(ec_side)}),
            "tp": source(tp, {TP: str(tp_side)}),
        },
        {"ec": 0.3, "tp": 0.3},
    )
    files = {
        (None, LC): np.load(lc_dir / "valid.npy"),
        ("ec", EUCROP): np.load(ec_side / "valid.npy"),
        ("tp", TP): np.load(tp_side / "valid.npy"),
    }
    seen = set()
    for epoch in (1, 2, 3):
        loader.reshuffle(epoch)
        for i in range(loader.total_batches):
            data = loader._make_batch(i).data
            seen.add(data.extra_rows)
            for layer in (LC, EUCROP, TP):
                got = data.side_valid[layer].numpy()
                want = files.get((data.extra_rows, layer))
                if want is None:
                    assert not got.any(), (data.extra_rows, layer)
                else:
                    np.testing.assert_array_equal(got, want[data.rows])
    assert seen == {None, "ec", "tp"}
    module = lh_module(
        loader, model_for([lc_cfg, tp_cfg], eucrop=True), eucrop=True,
        label_heads=[lc_cfg, tp_cfg],
    )  # fmt: skip
    owner = {None: LC, "ec": "eucrop", "tp": TP}
    for name in (None, "ec", "tp"):
        out, grads = step(module, batch_from(loader, name))
        values = metrics_of(module, out)
        for head in (LC, "eucrop", TP):
            if head == owner[name]:
                assert values[f"{head}/valid_rows"] > 0, (name, head)
            else:
                assert values[f"{head}/valid_rows"] == 0, (name, head)
                assert values[f"{head}/labelled"] == 0, (name, head)
        params = [n for n, p in module.model.named_parameters() if p.grad is not None]
        for pname, g in zip(params, grads):
            for head, prefix in (
                (LC, f"label_heads.{LC}."),
                (TP, f"label_heads.{TP}."),
                ("eucrop", "eucrop_head."),
            ):
                if pname.startswith(prefix):
                    assert bool(g.any()) == (head == owner[name]), (name, pname)
    # The tropics crop channel is all 255: never labelled.
    values = metrics_of(module, step(module, batch_from(loader, "tp"))[0])
    assert values[f"{TP}/px_crop"] == 0 and values[f"{TP}/px_fine"] > 0


def test_class_balance_and_weights_set_the_term(
    compact_dir: Path,  # noqa: F811
    lc_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """The term is w x sum_c chw_c x CE_c, CE_c with the stats' class-balance weights."""
    options = dict(weight=0.3, class_balance=0.5, channel_weights={"glance_l1": 0.5})
    cfg = config_of(lc_dir, LC, **options)
    head = LabelHead.from_config(cfg)
    model = model_for([cfg])
    loader = make_loader(compact_dir, {LC: str(lc_dir)})
    module = lh_module(loader, model, label_heads=[cfg])
    batch = batch_from(loader, None)
    out, _ = step(module, batch)
    values = metrics_of(module, out)
    # The reference from the module's own targets and tokens.
    captured: dict[str, Any] = {}
    original = module._labelhead_term

    def spy(layer: str, tokens: torch.Tensor, targets: torch.Tensor) -> Any:
        captured["tokens"], captured["targets"] = tokens.detach(), targets.detach()
        term, metrics = original(layer, tokens, targets)
        captured["term"] = term.detach()
        return term, metrics

    module._labelhead_term = spy  # type: ignore[method-assign]
    module.aux_terms = module._build_aux_terms()
    step(module, batch)
    with torch.no_grad():
        logits = model.label_heads[LC](captured["tokens"])
    want = 0.0
    for c, lg, sh, w in zip(
        head.channels,
        head.split(logits),
        head.split(captured["targets"][..., :-1]),
        head.class_weights(),
    ):
        loss, *_ = eucrop_ce_sums(lg, sh, torch.tensor(w, dtype=torch.float32))
        torch.testing.assert_close(float(loss), values[f"{LC}/loss_{c.name}"])
        want += 0.3 * c.weight * float(loss)
    torch.testing.assert_close(float(captured["term"]), want, rtol=1e-5, atol=1e-6)
    plain = lh_module(loader, copy.deepcopy(model), label_heads=[config_of(lc_dir, LC)])
    plain_values = metrics_of(plain, step(plain, batch)[0])
    assert plain_values[f"{LC}/loss_glance_l2"] != values[f"{LC}/loss_glance_l2"]


def test_a_synthetic_layer_trains(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """From the zero init, AdamW steps on one batch lower every channel's loss.

    The layer's classes are skewed (class 0 at ~80% of the pixels), so even the
    location tokens of a model at init carry a learnable signal (the marginal).
    """
    side = write_label_layer(
        compact_dir, tmp_path / "skewed", LC, LC_CHANNELS, seed=3, skew=0.8
    )
    cfg = config_of(side, LC, weight=1.0)
    loader = make_loader(compact_dir, {LC: str(side)})
    module = lh_module(
        loader, tiny_model({LC: {"dim": 27, "hidden": 0}}), label_heads=[cfg]
    )
    batch = batch_from(loader, None)
    head = list(module.model.label_heads.parameters())
    rest = [p for n, p in module.model.named_parameters() if "label_heads" not in n]
    optim = torch.optim.AdamW(
        [{"params": head, "lr": 3e-2}, {"params": rest, "lr": 1e-3}],
        weight_decay=0.0,
    )
    first = last = None
    for _ in range(15):
        out, _ = step(module, batch)
        values = metrics_of(module, out)
        last = [values[f"{LC}/loss_{name}"] for name, _ in LC_CHANNELS]
        first = first or last
        optim.step()
    assert first is not None and last is not None
    for name, a, b in zip(LC_CHANNELS, first, last):
        assert b < 0.8 * a, (name, a, b)


def test_checkpoint_loads_without_the_heads(tmp_path: Path) -> None:
    """Training-only: a model rebuilt without the heads loads a checkpoint saved with them."""
    from olmo_core.distributed.checkpoint import (
        load_model_and_optim_state,
        save_model_and_optim_state,
    )

    trained = tiny_model({LC: {"dim": 27, "hidden": 8}, TP: {"dim": 25, "hidden": 0}})
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(0.01)
    save_model_and_optim_state(tmp_path / "model_and_optim", trained)
    fresh = tiny_model(None)
    load_model_and_optim_state(tmp_path / "model_and_optim", fresh)
    named = dict(trained.named_parameters())
    for name, p in fresh.named_parameters():
        assert torch.equal(p, named[name]), name


def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    lc_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """With the exact flags and compile_glue: the eager step's numbers."""
    cfg = config_of(lc_dir, LC, class_balance=0.5)
    flags = {**EXACT, "glue_rewrites": True, "label_heads": [cfg]}
    model = model_for([cfg])
    loader = make_loader(
        compact_dir, {LC: str(lc_dir)}, buckets=[LeanBucket(2, 2, 4, 1)]
    )
    plain = lh_module(loader, copy.deepcopy(model), **flags)
    compiled = lh_module(loader, copy.deepcopy(model), **flags, compile_glue=True)
    batch = batch_from(loader, None)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    assert plain._states[0].metric_names == compiled._states[0].metric_names
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


# ------------------------------------------------------------------ the recipe


ENV = (
    "FR_LABELHEADS",
    "FR_LEAN_EXTRA_ROWS",
    "FR_EUCROP",
    "FR_EUCROP_STATS",
    "FR_EUCROP_DIR",
    "FR_LEAN_BUCKETS",
    "FR_OSM_LANDUSE",
    "FR_ENVCTX",
    "FR_SUP_MASK_NEAR_EVAL",
)


def test_recipe_reads_the_env(
    monkeypatch: pytest.MonkeyPatch,
    lc_dir: Path,
    tp_dirs: tuple[Path, Path],
    ec_dirs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """FR_LABELHEADS: unset off everywhere; set: heads, side layers and module fields.

    LCSIDE on the main and wide sets (``dir=`` / ``dirwide=``), TROPICS on its extra
    set (``<set>_tropics``) next to the EuroCrops set, each attached where it exists.
    """
    import lean_common as lc

    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    common = lean_bench.common_components("labelheads_test")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.label_heads is None
    assert lc.build_dataset_config(common).side_layers is None
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.label_heads is None
    tp, tp_side = tp_dirs
    ec, ec_side = ec_dirs
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide2")
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", f"eu={ec}:0.2,tp={tp}:0.06")
    monkeypatch.setenv("FR_EUCROP", "1")
    # Without FR_LABELHEADS, FR_EUCROP reads <set>_eucrop of every extra set (as before).
    loader = lc.build_dataloader_config(common, 8)
    assert loader.extra_sources["tp"].side_layers == {EUCROP: f"{tp}_{EUCROP}"}
    monkeypatch.setenv(
        "FR_LABELHEADS",
        f"{LC}:dir={lc_dir}:dirwide=none:cb=0.5:chw=leaf_form=0,"
        f"{TP}:w=0.05:hidden=32:chw=crop=0",
    )
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.label_heads == {
        LC: {"dim": 14 + 7 + 3, "hidden": 0},
        TP: {"dim": 3 + 2 + 18, "hidden": 32},
    }
    loader = lc.build_dataloader_config(common, 8)
    assert lc.build_dataset_config(common).side_layers == {LC: str(lc_dir)}
    assert loader.extra_sources[WIDE_SOURCE].side_layers is None
    assert loader.extra_sources["eu"].side_layers == {EUCROP: str(ec_side)}
    assert loader.extra_sources["tp"].side_layers == {TP: str(tp_side)}
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.eucrop and config.eucrop_stats == f"{ec_side}/stats/eucrop_px.npz"
    lc_cfg, tp_cfg = config.label_heads
    assert lc_cfg == config_of(
        lc_dir, LC, class_balance=0.5, channel_weights={"leaf_form": 0}
    )
    assert lc_cfg["stats"] == f"{lc_dir}/stats/{LC}_px.npz"
    assert tp_cfg["layer"] == TP and tp_cfg["weight"] == 0.05
    assert [c["name"] for c in tp_cfg["channels"]] == ["palm", "palm_any", "fine"]
    assert tp_cfg["stats"] is None
    # The EuroCrops default stats: the first extra set that has the layer.
    monkeypatch.setenv("FR_LEAN_EXTRA_ROWS", f"tp={tp}:0.06,eu={ec}:0.2")
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.eucrop_stats == f"{ec_side}/stats/eucrop_px.npz"
    # A layer with no side directory anywhere is refused.
    monkeypatch.setenv("FR_LABELHEADS", "nowhere")
    with pytest.raises(ValueError, match="no side layer"):
        rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    monkeypatch.setenv("FR_LABELHEADS", "0")
    assert rc.labelhead_options() == []


# ------------------------------------------------------------------ real layers


REAL_LAYERS = [
    ("fr_c32", "fr_c32_lcside", LC),
    ("fr_c64", "fr_c64_lcside", LC),
    ("fr_c32x2", "fr_c32x2_lcside", LC),
    ("fr_tp32", "fr_tp32_tropics", TP),
    (
        "tropics_work/pilot/fr_tp32_pilot",
        "tropics_work/pilot/fr_tp32_pilot_tropics",
        TP,
    ),
]


@pytest.mark.parametrize(("parent", "side", "layer"), REAL_LAYERS)
def test_real_layers(parent: str, side: str, layer: str) -> None:
    """A built layer: legend read, its parent's rows, stats with the legend's classes."""
    side_dir = DATASETS / side
    if not (side_dir / "meta.json").exists():
        pytest.skip(f"{side_dir} not built")
    meta = read_meta(str(side_dir))
    parent_meta = json.loads((DATASETS / parent / "meta.json").read_text())
    assert meta["parent_build_id"] == parent_meta["build_id"]
    assert meta["num_rows"] == parent_meta["num_rows"]
    legend = read_legend(meta, layer)
    shape = np.load(side_dir / f"{layer}.npy", mmap_mode="r").shape
    assert shape[:4] == (meta["num_rows"], meta["crop_px"], meta["crop_px"], 1)
    assert max(c.channel for c in legend) < shape[-1]
    assert np.load(side_dir / "valid.npy", mmap_mode="r").shape == (meta["num_rows"],)
    head = LabelHead.from_config(
        head_config(
            HeadOptions(layer, class_balance=0.5),
            meta,
            str(side_dir / "stats" / f"{layer}_px.npz"),
        )
    )
    weights = head.class_weights()
    assert len(weights) == len(head.channels)
