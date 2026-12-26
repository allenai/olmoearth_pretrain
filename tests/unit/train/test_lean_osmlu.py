"""Tests of the lean path's OSM land-use supervision (``osm_landuse``, CPU).

``FR_OSM_LANDUSE``: a side layer of OSM land-use bit flags, built per compact set by
``scripts/fast_recipe/build_osm_landuse.py`` (``research/eurolu_feasibility.md``), is read
with the set's maps; a zero-initialized head on the location tokens predicts each
location cell's class shares, scored by a cell-weighted BCE in which rows within 5 km of
France and over the PASTIS tiles carry no weight.

The ``test_real_*`` tests read the built side layers on Weka (skipped without them).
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
    CompactSource,
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train.lean.buckets import WIDE_SOURCE, LeanBucket
from olmoearth_pretrain.train.lean.gpu_batch import crop_columns, pool_cells
from olmoearth_pretrain.train.lean.osm_landuse import (
    BITS,
    DEFAULT_CLASSES,
    OSM_LANDUSE,
    LandUseTargets,
    check_bit_table,
    landuse_bce,
    parse_classes,
)
from olmoearth_pretrain.train.train_module.lean_latent_mim import HEAD_SUM_METRICS
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
    write_compact_set,
)
from tests.unit.train.test_lean_pheno import EXACT
from tests.unit.train.test_lean_pheno import lean_module as pheno_lean_module
from tests.unit.train.test_lean_pheno import tiny_model as pheno_tiny_model
from tests.unit.train.test_lean_speedups import (  # noqa: F401  (fixtures)
    digest_threads,
    highest_precision,
    step,
)
from tests.unit.train.test_lean_startup import (
    GOLDEN,
    GOLDEN_MOCKS,
    NUM_SAMPLES,
    build_loader,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
sys.path.insert(0, str(FAST_RECIPE))

import build_osm_landuse as builder  # noqa: E402
import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402

DATASETS = Path("/weka/dfive-default/josiah/fast_recipe/datasets")
EUROLU_DATA = Path("/weka/dfive-default/josiah/fast_recipe/research/eurolu_data")
NATURAL_EARTH = EUROLU_DATA / "naturalearth" / "ne_10m_admin_0_countries.shp"
# Digests (metric names + values + gradients, per parameter name) of one lean step of
# the tiny model, from the code before the option existed (commit a6846b27b, the
# josiah/fast-recipe head this branch starts from): the plain step and the step with
# the phenology target, per bucket (patch size, grid, timesteps, query patch size).
# With test_lean_speedups.DIGEST_THREADS (4) intra-op threads and full fp32 matmuls.
GOLDEN_STEPS = {
    "2,3,5,1,plain": "e39bbf17dde10952",
    "2,3,5,1,pheno": "8a7efcbefd4516b9",
    "1,4,3,1,plain": "05a4e1637e93f65a",
    "1,4,3,1,pheno": "c58d18667d21f79c",
    "4,2,6,2,plain": "db81d9133f044f69",
    "4,2,6,2,pheno": "1fb65e7a9d5d13ee",
}
WIDE_CROP = 16
WIDE_ROWS = 40


# ------------------------------------------------------------------ fixtures


def write_side_layer(
    compact: Path,
    root: Path,
    seed: int = 0,
    parent_build_id: str | None = None,
    num_rows: int | None = None,
) -> Path:
    """A side layer whose channel 0 is the set's worldcover, channel 1 its cdl.

    So a batch's side crop must equal the batch's raw maps (where present): the same
    rows and window. ``valid.npy`` is random; ``meta.json`` the builder's keys.
    """
    meta = json.loads((compact / "meta.json").read_text())
    rows, crop = meta["num_rows"], meta["crop_px"]
    root.mkdir(parents=True)
    wc = np.load(compact / "worldcover.npy")[..., 0, 0]
    cdl = np.load(compact / "cdl.npy")[..., 0, 0]
    layer = np.stack([wc, cdl], axis=-1)[:, :, :, None, :].astype(np.uint8)
    np.save(root / f"{OSM_LANDUSE}.npy", layer)
    valid = np.random.default_rng(seed).random(rows) > 0.3
    np.save(root / "valid.npy", valid)
    side_meta = {
        "format_version": 1,
        "layer": OSM_LANDUSE,
        "build_id": f"side-{seed}",
        "parent_build_id": parent_build_id or meta["build_id"],
        "num_rows": num_rows if num_rows is not None else rows,
        "crop_px": crop,
        "bits": [
            {"name": name, "channel": c, "bit": b} for name, (c, b) in BITS.items()
        ],
    }
    (root / "meta.json").write_text(json.dumps(side_meta))
    return root


@pytest.fixture(scope="module")
def side_dir(compact_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:  # noqa: F811
    """The fixture set's side layer (worldcover / cdl as channels)."""
    return write_side_layer(compact_dir, tmp_path_factory.mktemp("side") / "osmlu")


@pytest.fixture(scope="module")
def wide_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A 16 px compact set and its side layer."""
    wide = write_compact_set(
        tmp_path_factory.mktemp("compact_wide"), crop=WIDE_CROP, rows=WIDE_ROWS, seed=5
    )
    return wide, write_side_layer(
        wide, tmp_path_factory.mktemp("side_wide") / "osmlu", seed=1
    )


def side_source(
    compact: Path, side: Path | None, num_samples: int | None = NUM_SAMPLES, **kw: Any
) -> CompactSource:
    """The fixture set as a source, with the side layer or not."""
    return CompactSourceConfig(
        compact_dir=str(compact),
        training_modalities=MODALITIES,
        num_samples=num_samples,
        side_layers=None if side is None else {OSM_LANDUSE: str(side)},
        **kw,
    ).build()


def digests_without_side(loader: LeanDataLoader) -> list[tuple[int, int, str]]:
    """``test_lean_startup.batch_digests`` over every tensor but the side layers'."""
    out = []
    for epoch in (1, 2):
        loader.reshuffle(epoch)
        loader.batches_processed = 0
        for batch in loader:
            h = hashlib.sha256()
            h.update(np.asarray(batch.data.rows).tobytes())
            for key, value in sorted(batch.data.tensors().items()):
                if key.startswith("side"):
                    continue
                h.update(key.encode())
                h.update(str(tuple(value.shape)).encode())
                h.update(value.numpy().tobytes())
            out.append((epoch, batch.data.bucket_index, h.hexdigest()[:16]))
    return out


def check_side_batch(
    batch: Any, src: CompactSource, side: Path | None, has_layer: bool = True
) -> int:
    """The side crop is the maps' crop (where present); validity is the file's.

    Returns how many (row, map) pairs were compared.
    """
    data = batch.data
    tensors = data.tensors()
    x = tensors[f"side/{OSM_LANDUSE}"]
    valid = tensors[f"side_valid/{OSM_LANDUSE}"]
    assert x.dtype == torch.uint8 and valid.dtype == torch.bool
    assert x.shape == (*data.raw["worldcover"].shape[:3], 1, 2)
    if not has_layer:
        assert not x.any() and not valid.any()
        return 0
    assert side is not None
    file_valid = np.load(side / "valid.npy")
    np.testing.assert_array_equal(valid.numpy(), file_valid[data.rows])
    compared = 0
    for j, name in enumerate(("worldcover", "cdl")):
        present = data.present[:, src.static.index(name)]
        raw = data.raw[name][..., 0, 0]
        for i in range(x.shape[0]):
            if present[i]:
                assert torch.equal(x[i, :, :, 0, j], raw[i]), (name, i)
                compared += 1
    return compared


# ------------------------------------------------------------------ the loader


@pytest.mark.parametrize(
    "mode",
    [
        {},
        {"in_memory": True},
        {"in_memory": True, "background_load": True, "load_threads": 3},
        {"local_cache": True},
    ],
)
def test_side_layer_is_read_at_the_maps_window(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    tmp_path: Path,
    mode: dict[str, Any],
) -> None:
    """Pread / RAM / background / local copy: the side crop is the maps' crop.

    Every other tensor (and every mock tensor) is the loader's without side layers.
    """
    kw = dict(mode)
    if kw.pop("local_cache", False):
        kw.update(
            local_cache_dir=str(tmp_path / "cache"),
            local_cache_threads=2,
            local_cache_chunk_mib=4096 / 2**20,
        )
    source = side_source(compact_dir, side_dir, **kw)
    loader = build_loader(source)
    try:
        assert loader.side_layers == {OSM_LANDUSE: ("uint8", (1, 2))}
        assert digests_without_side(loader) == GOLDEN
        compared = 0
        for epoch in (1, 2):
            loader.reshuffle(epoch)
            loader.batches_processed = 0
            for batch in loader:
                compared += check_side_batch(batch, source, side_dir)
        assert compared > 100
        # Mock batches: the same other values, random side bits, every row valid.
        h = hashlib.sha256()
        for i in range(len(loader.buckets)):
            tensors = loader.get_mock_batch(i).data.tensors()
            for key, value in sorted(tensors.items()):
                if not key.startswith("side"):
                    h.update(value.numpy().tobytes())
            assert tensors[f"side_valid/{OSM_LANDUSE}"].all()
            assert tensors[f"side/{OSM_LANDUSE}"].any()
        assert h.hexdigest()[:16] == GOLDEN_MOCKS
    finally:
        source.close()


def test_without_side_layers_nothing_changes(compact_dir: Path) -> None:  # noqa: F811
    """No side layer: no side tensors and the fingerprint from before."""
    plain = side_source(compact_dir, None)
    loader = build_loader(plain)
    assert loader.side_layers == {}
    loader.reshuffle(1)
    batch = next(iter(loader))
    assert batch.data.side == {} and batch.data.side_valid == {}
    assert not any(k.startswith("side") for k in batch.data.tensors())
    assert plain.read_names == MODALITIES
    # The fingerprint formula from before the option.
    h = hashlib.sha256()
    h.update(
        f"{str(compact_dir)},{plain.meta.get('build_id')},"
        f"{sorted(MODALITIES)},{NUM_SAMPLES}".encode()
    )
    assert plain.fingerprint == h.hexdigest()


def test_side_layer_meta_is_checked(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    tmp_path: Path,
) -> None:
    """A side layer built for another set (build_id, rows, crop) is refused."""
    with_side = side_source(compact_dir, side_dir)
    assert with_side.fingerprint != side_source(compact_dir, None).fingerprint
    other = write_side_layer(compact_dir, tmp_path / "a", parent_build_id="other")
    with pytest.raises(ValueError, match="was built for"):
        side_source(compact_dir, other)
    rows = write_side_layer(compact_dir, tmp_path / "b", num_rows=7)
    with pytest.raises(ValueError, match="was built for"):
        side_source(compact_dir, rows)
    with pytest.raises(ValueError, match="modality's name"):
        CompactSourceConfig(
            compact_dir=str(compact_dir),
            training_modalities=MODALITIES,
            side_layers={"worldcover": str(side_dir)},
        ).build()


def wide_loader(
    compact: Path,
    side: Path | None,
    wide: Path,
    wide_side: Path | None,
    buckets: list[LeanBucket],
) -> LeanDataLoader:
    """A loader over the main fixture set and the 16 px set (each with its layer)."""
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=4,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=buckets,
        num_io_threads=2,
        prefetch_batches=2,
        extra_sources={
            WIDE_SOURCE: CompactSourceConfig(
                compact_dir=str(wide),
                training_modalities=MODALITIES,
                side_layers=None
                if wide_side is None
                else {OSM_LANDUSE: str(wide_side)},
            )
        },
    )
    loader = config.build(side_source(compact, side, num_samples=None))
    loader.reshuffle(1)
    return loader


@pytest.mark.parametrize("wide_has_layer", [True, False])
def test_extra_source_side_layer(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    wide_dirs: tuple[Path, Path],
    wide_has_layer: bool,
) -> None:
    """The wide set's own side layer, or zeros and invalid rows without one."""
    wide, wide_side = wide_dirs
    buckets = [
        LeanBucket(2, 2, 4, 1),
        LeanBucket(4, 4, 3, 2, batch_fraction=0.5, source=WIDE_SOURCE),
    ]
    loader = wide_loader(
        compact_dir, side_dir, wide, wide_side if wide_has_layer else None, buckets
    )
    seen = set()
    for step_index in range(loader.total_batches):
        batch = loader._make_batch(step_index)
        src = loader.source_of(batch.data.bucket)
        is_wide = batch.data.bucket.source is not None
        seen.add(is_wide)
        check_side_batch(
            batch,
            src,
            wide_side if is_wide else side_dir,
            has_layer=wide_has_layer or not is_wide,
        )
    assert seen == {True, False}


# ------------------------------------------------------------------ targets and loss


def reference_targets(
    side: np.ndarray,
    col0: np.ndarray,
    valid: np.ndarray,
    pixels: int,
    q: int,
    classes: tuple[str, ...],
    neg: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Numpy reference of LandUseTargets: crop, bits, cell means, weights."""
    b = side.shape[0]
    n = (pixels // q) ** 2
    targets = np.zeros((b, n, len(classes)))
    weight = np.zeros((b, n))
    for i in range(b):
        crop = side[i, :, col0[i] : col0[i] + pixels, 0, :].astype(np.int64)
        mapped = (crop[..., BITS["mapped"][0]] >> BITS["mapped"][1]) & 1
        for cy in range(pixels // q):
            for cx in range(pixels // q):
                cell = crop[cy * q : (cy + 1) * q, cx * q : (cx + 1) * q]
                m = mapped[cy * q : (cy + 1) * q, cx * q : (cx + 1) * q]
                k = cy * (pixels // q) + cx
                for j, name in enumerate(classes):
                    ch, bit = BITS[name]
                    share = ((cell[..., ch] >> bit) & 1).mean()
                    if neg == "all":
                        targets[i, k, j] = share
                    elif m.mean() > 0:
                        targets[i, k, j] = min(share / m.mean(), 1.0)
                weight[i, k] = float(valid[i]) * (1.0 if neg == "all" else m.mean())
    return targets, weight


@pytest.mark.parametrize("neg", ["all", "mapped"])
@pytest.mark.parametrize(("pixels", "q"), [(8, 1), (8, 4), (12, 2), (16, 8)])
def test_targets_match_the_reference(neg: str, pixels: int, q: int) -> None:
    """Crop, bit unpacking and cell pooling (both negative modes) vs numpy."""
    rng = np.random.default_rng(pixels * 10 + q)
    b, s = 5, 20
    side = rng.integers(0, 256, size=(b, pixels, s, 1, 2)).astype(np.uint8)
    # Some cells without a mapped pixel, some fully mapped.
    side[0, :, :, 0, 1] &= 0xFE
    side[1, :, :, 0, 1] |= 1
    col0 = rng.integers(0, s - pixels + 1, size=b)
    valid = np.array([True, True, False, True, True])
    classes = ("vineyard", "meadow", "plantation", "farmland_crop", "orchard")
    module = LandUseTargets(classes, neg)
    targets, weight = module(
        torch.from_numpy(side),
        torch.from_numpy(col0),
        torch.from_numpy(valid),
        pixels,
        q,
    )
    want_t, want_w = reference_targets(side, col0, valid, pixels, q, classes, neg)
    np.testing.assert_allclose(targets.numpy(), want_t, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(weight.numpy(), want_w, rtol=1e-6, atol=1e-6)
    assert not weight[2].any()
    if neg == "mapped":
        assert not weight[0].any() and torch.equal(
            weight[1], torch.ones_like(weight[1])
        )


def test_crop_and_pool_helpers() -> None:
    """crop_columns is assemble's column crop; pool_cells is row-major cell means."""
    x = torch.arange(2 * 4 * 9 * 3).view(2, 4, 9, 3)
    out = crop_columns(x, torch.tensor([0, 5]), 4)
    assert torch.equal(out[0], x[0, :, 0:4]) and torch.equal(out[1], x[1, :, 5:9])
    y = torch.rand(2, 6, 6, 3)
    pooled = pool_cells(y, 3)
    assert pooled.shape == (2, 4, 3)
    torch.testing.assert_close(pooled[1, 2], y[1, 3:6, 0:3].mean((0, 1)))
    with pytest.raises(ValueError, match="does not divide"):
        pool_cells(y, 4)


def test_bce_matches_the_reference_and_masks() -> None:
    """Per-class pos_weight from the weighted batch, weighted mean, invalid cells inert."""
    torch.manual_seed(0)
    b, n, k = 4, 9, 3
    logits = torch.randn(b, n, k, requires_grad=True)
    targets = (torch.rand(b, n, k) < 0.2).float() * torch.rand(b, n, k)
    targets[..., 2] = 0.0  # a class with no positive: pos_weight capped
    weight = torch.rand(b, n)
    weight[1] = 0.0  # an invalid row
    loss, per_class, pos_frac, prior = landuse_bce(logits, targets, weight, 50.0)
    w = weight[..., None]
    p_want = (targets * w).sum((0, 1)) / weight.sum()
    torch.testing.assert_close(pos_frac, p_want)
    p = p_want.clamp(min=1 / 51, max=1 - 1e-3)
    pw = (1 - p) / p
    sig = torch.sigmoid(logits)
    elem = -(pw * targets * torch.log(sig) + (1 - targets) * torch.log(1 - sig))
    want = (elem * w).sum((0, 1)) / weight.sum()
    torch.testing.assert_close(per_class, want, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(loss, want.mean(), rtol=1e-5, atol=1e-6)
    # The prior: the best constant logit's loss.
    for j in range(k):
        z = torch.linspace(-12, 12, 4001)
        s = torch.sigmoid(z)
        a, c = float(pw[j] * p_want[j]), float(1 - p_want[j])
        best = (-(a * torch.log(s) + c * torch.log(1 - s))).min()
        torch.testing.assert_close(prior[j], best, rtol=2e-3, atol=2e-3)
    # Invalid rows: their logits get no gradient and their targets change nothing.
    loss.backward()
    assert logits.grad is not None and not logits.grad[1].any()
    other = targets.clone()
    other[1] = 1.0
    again, *_ = landuse_bce(logits.detach(), other, weight, 50.0)
    torch.testing.assert_close(again, loss.detach())
    zero, per, _, _ = landuse_bce(logits.detach(), targets, torch.zeros(b, n), 50.0)
    assert float(zero) == 0.0 and not per.any()


def test_class_and_bit_checks() -> None:
    """Class names, the default list and the side layer's bit table are checked."""
    assert parse_classes(None) == DEFAULT_CLASSES
    bad_lists: list[list[str]] = [["mapped"], ["vineyard", "vineyard"], ["corn"], []]
    for bad in bad_lists:
        with pytest.raises(ValueError, match="distinct names"):
            parse_classes(bad)
    with pytest.raises(ValueError, match="neg must be"):
        LandUseTargets(None, "some")
    table = [{"name": n, "channel": c, "bit": b} for n, (c, b) in BITS.items()]
    check_bit_table(table)
    table[0] = {"name": "vineyard", "channel": 0, "bit": 3}
    with pytest.raises(ValueError, match="rebuild"):
        check_bit_table(table)
    # The builder writes the same table.
    assert {n: (c, b) for n, c, b, _ in builder.BITS} == BITS


# ------------------------------------------------------------------ the module


def tiny_model(head: bool, classes: int = len(DEFAULT_CLASSES), hidden: int = 0) -> Any:
    """The tiny v1.3 model of the lean tests (2 encoder blocks), with the head or not."""
    common = lean_bench.common_components("osmlu_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    if head:
        config.landuse_head_dim = classes
        config.landuse_head_hidden = hidden
    torch.manual_seed(0)
    model = config.build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


def side_loader(compact: Path, side: Path | None, bucket: LeanBucket) -> Any:
    """The pheno tests' loader (batch 24, seed 3) with the side layer or not."""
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
    ).build(side_source(compact, side, num_samples=None))
    loader.reshuffle(1)
    return loader


def lean_module(
    compact: Path,
    side: Path | None,
    bucket: LeanBucket,
    model: Any,
    **flags: Any,
) -> tuple[Any, Any]:
    """The lean module (eager, fp32, CPU) on ``model``, bucket 0 prepared; a batch."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("osmlu_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    loader = side_loader(compact, side, bucket)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, next(iter(loader))


# Metrics added after the goldens (code review B5: logging only), left out of digests.
NOT_IN_GOLDEN = frozenset(n for names in HEAD_SUM_METRICS.values() for n in names)


def step_digest(module: Any, batch: Any) -> str:
    """Digest of a step's metric names, values and named gradients.

    The metrics added after the goldens (:data:`NOT_IN_GOLDEN`) are left out.
    """
    values, grads = step(module, batch)
    h = hashlib.sha256()
    names = module._states[0].metric_names
    keep = [i for i, n in enumerate(names) if n not in NOT_IN_GOLDEN]
    h.update(json.dumps([names[i] for i in keep]).encode())
    h.update(values[keep].numpy().tobytes())
    names = {id(p): n for n, p in module.model.named_parameters()}
    for p, g in zip(module._grad_params, grads):
        h.update(names[id(p)].encode())
        h.update(g.numpy().tobytes())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("key", list(GOLDEN_STEPS))
def test_off_is_the_step_before_the_option(
    compact_dir: Path,  # noqa: F811
    key: str,
    highest_precision: None,  # noqa: F811
    digest_threads: None,  # noqa: F811
) -> None:
    """Off: the step (metrics, values, gradients) is bitwise the base commit's."""
    p, g, t, q, kind = key.split(",")
    bucket = LeanBucket(int(p), int(g), int(t), int(q))
    flags = dict(EXACT)
    model = pheno_tiny_model(kind == "pheno")
    if kind == "pheno":
        flags["pheno_target"] = True
        with torch.no_grad():
            gen = torch.Generator().manual_seed(5)
            for param in model.pheno_head.parameters():
                param.add_(0.05 * torch.randn(param.shape, generator=gen))
    module, batch = pheno_lean_module(compact_dir, bucket, model, **flags)
    assert not module.osm_landuse and module._landuse is None
    assert module.model.landuse_head is None
    assert step_digest(module, batch) == GOLDEN_STEPS[key]


def test_default_off_builds_nothing(compact_dir: Path, side_dir: Path) -> None:  # noqa: F811
    """Off (even with the side layer loaded): no head, no target, metric names as before."""
    module, batch = lean_module(
        compact_dir, side_dir, LeanBucket(2, 3, 5, 1), tiny_model(False)
    )
    assert not module.osm_landuse and module._landuse is None
    assert not any(n.startswith("osmlu") for n in module._states[0].metric_names)
    assert f"side/{OSM_LANDUSE}" in batch.data.tensors()


def test_settings_are_checked(compact_dir: Path, side_dir: Path) -> None:  # noqa: F811
    """On: needs the head (of the classes' width), the side layer and one view."""
    bucket = LeanBucket(2, 3, 5, 1)
    with pytest.raises(ValueError, match="landuse_head_dim"):
        lean_module(compact_dir, side_dir, bucket, tiny_model(False), osm_landuse=True)
    with pytest.raises(ValueError, match="must output 3 values"):
        lean_module(
            compact_dir,
            side_dir,
            bucket,
            tiny_model(True),
            osm_landuse=True,
            osm_landuse_classes=["vineyard", "orchard", "olive"],
        )
    with pytest.raises(ValueError, match="side layer"):
        lean_module(compact_dir, None, bucket, tiny_model(True), osm_landuse=True)
    with pytest.raises(ValueError, match="num_views"):
        lean_module(
            compact_dir,
            side_dir,
            bucket,
            tiny_model(True),
            osm_landuse=True,
            num_views=2,
            view_contrast="none",
        )
    with pytest.raises(ValueError, match="osm_landuse_weight"):
        lean_module(
            compact_dir,
            side_dir,
            bucket,
            tiny_model(True),
            osm_landuse=True,
            osm_landuse_weight=0.0,
        )


def test_head_is_zero_init_and_keeps_the_other_weights() -> None:
    """Zero output at init; a forked RNG: every other weight as without the head."""
    with_head = tiny_model(True)
    without = dict(tiny_model(False).named_parameters())
    named = dict(with_head.named_parameters())
    extra = [n for n in named if n not in without]
    assert extra and all(n.startswith("landuse_head.") for n in extra)
    # The other parameters keep their order.
    assert [n for n in named if not n.startswith("landuse_head.")] == list(without)
    for name, p in without.items():
        assert torch.equal(p, named[name]), name
    out = with_head.landuse_head(torch.randn(3, 5, 192))
    assert out.shape == (3, 5, len(DEFAULT_CLASSES)) and not out.any()
    linears = [m for m in with_head.landuse_head if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 1
    assert len([m for m in tiny_model(True, hidden=16).landuse_head]) == 4


@pytest.mark.parametrize("neg", ["all", "mapped"])
@pytest.mark.parametrize(
    "bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 6, 2)]
)
def test_zero_init_head_keeps_the_step_but_the_term(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    bucket: LeanBucket,
    neg: str,
    highest_precision: None,  # noqa: F811
) -> None:
    """At init: the v1.3 losses, metrics and every other gradient bitwise unchanged.

    The term is the BCE of logit 0 against the targets; only the head's Linear gets a
    gradient, and it scales with the weight.
    """
    plain, batch = lean_module(
        compact_dir, side_dir, bucket, tiny_model(False), **EXACT
    )
    on, _ = lean_module(
        compact_dir,
        side_dir,
        bucket,
        tiny_model(True),
        osm_landuse=True,
        osm_landuse_neg=neg,
        **EXACT,
    )
    heavy, _ = lean_module(
        compact_dir,
        side_dir,
        bucket,
        tiny_model(True),
        osm_landuse=True,
        osm_landuse_neg=neg,
        osm_landuse_weight=0.2,
        **EXACT,
    )
    out_p, _ = step(plain, batch)
    torch.manual_seed(1234)
    out_o = on.run_lean_step(batch)
    names_p, names_o = plain._states[0].metric_names, on._states[0].metric_names
    lu_names = [n for n in names_o if n.startswith("osmlu/")]
    assert lu_names == [
        "osmlu/loss",
        *(f"osmlu/loss_{c}" for c in DEFAULT_CLASSES),
        *(f"osmlu/pos_frac_{c}" for c in DEFAULT_CLASSES),
        "osmlu/skill",
        "osmlu/valid_rows",
        "osmlu/valid_frac",
        *HEAD_SUM_METRICS["osmlu"],
    ]
    assert [n for n in names_o if n not in lu_names] == names_p
    values = dict(zip(names_o, out_o))
    for i, name in enumerate(names_p):
        assert torch.equal(values[name], out_p[i]), name
    grads_p = {
        n: p.grad for n, p in plain.model.named_parameters() if p.grad is not None
    }
    grads_o = {n: p.grad for n, p in on.model.named_parameters() if p.grad is not None}
    head = {n for n, _ in on.model.named_parameters() if n.startswith("landuse_head.")}
    assert set(grads_o) - set(grads_p) == head
    for name, g in grads_p.items():
        assert torch.equal(g, grads_o[name]), name
    for name in head:
        if name.startswith("landuse_head.1."):
            assert grads_o[name].abs().max() > 0, name
        else:  # the LayerNorm: behind a zero Linear
            assert not grads_o[name].any(), name
    # The term at init: logit 0 against the step's targets.
    tensors = batch.data.tensors()
    targets, weight = on._landuse_targets(
        tensors[f"side/{OSM_LANDUSE}"],
        tensors["col0"],
        tensors[f"side_valid/{OSM_LANDUSE}"],
        bucket.pixels,
        bucket.query_patch_size,
    )
    want, *_ = landuse_bce(torch.zeros_like(targets), targets, weight)
    torch.testing.assert_close(values["osmlu/loss"], want)
    assert float(want) > 0
    rows_valid = tensors[f"side_valid/{OSM_LANDUSE}"].float().mean()
    if neg == "all":
        torch.testing.assert_close(values["osmlu/valid_frac"], rows_valid)
        torch.testing.assert_close(values["osmlu/valid_rows"], rows_valid)
    else:
        assert float(values["osmlu/valid_frac"]) < float(rows_valid)
    torch.manual_seed(1234)
    heavy.run_lean_step(batch)
    for name, p in heavy.model.named_parameters():
        if name.startswith("landuse_head.1."):
            torch.testing.assert_close(p.grad, 2 * grads_o[name])


def test_invalid_rows_carry_no_loss(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """France / PASTIS rows (valid False): no term, no head gradient, whatever the bits."""
    bucket = LeanBucket(2, 3, 5, 1)
    model = tiny_model(True)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(5)
        for p in model.landuse_head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    on, batch = lean_module(
        compact_dir, side_dir, bucket, copy.deepcopy(model), osm_landuse=True
    )
    flipped, _ = lean_module(
        compact_dir, side_dir, bucket, copy.deepcopy(model), osm_landuse=True
    )
    data = batch.data
    invalid = ~data.side_valid[OSM_LANDUSE]
    assert invalid.any() and (~invalid).any()
    out_a, grads_a = step(on, batch)
    # Other bits in the invalid rows: the same step.
    data.side[OSM_LANDUSE][invalid] = 255 - data.side[OSM_LANDUSE][invalid]
    out_b, grads_b = step(flipped, batch)
    assert torch.equal(out_a, out_b)
    for a, b in zip(grads_a, grads_b):
        assert torch.equal(a, b)
    # Every row invalid: a zero term and zero head gradients.
    data.side_valid[OSM_LANDUSE][:] = False
    out_c, grads_c = step(flipped, batch)
    values = dict(zip(flipped._states[0].metric_names, out_c))
    assert float(values["osmlu/loss"]) == 0.0 and float(values["osmlu/valid_rows"]) == 0
    names = [n for n, p in flipped.model.named_parameters() if p.grad is not None]
    for name, g in zip(names, grads_c):
        if name.startswith("landuse_head."):
            assert not g.any(), name


def test_the_term_trains_the_head_and_reaches_the_encoder(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """Once the head's Linear is nonzero, the term's gradient reaches the encoder."""
    bucket = LeanBucket(2, 3, 5, 1)
    plain, batch = lean_module(
        compact_dir, side_dir, bucket, tiny_model(True), osm_landuse=True
    )
    moved, _ = lean_module(
        compact_dir, side_dir, bucket, tiny_model(True), osm_landuse=True
    )
    with torch.no_grad():
        gen = torch.Generator().manual_seed(5)
        for p in moved.model.landuse_head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    _, grads_a = step(plain, batch)
    out_b, grads_b = step(moved, batch)
    names = [n for n, p in moved.model.named_parameters() if p.grad is not None]
    assert len(names) == len(grads_a) == len(grads_b)
    diff = {n for n, a, b in zip(names, grads_a, grads_b) if not torch.equal(a, b)}
    assert any(n.startswith("encoder.") for n in diff)
    assert not any(n.startswith("decoder.") for n in diff)
    assert torch.isfinite(out_b).all()


def test_with_the_phenology_target(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """Both on: at init the phenology step's numbers, plus the land-use term."""
    bucket = LeanBucket(2, 3, 5, 1)
    from olmoearth_pretrain.train.lean.phenology import PHENO_DIM

    def both_model(landuse: bool) -> Any:
        model = pheno_tiny_model(True)
        if landuse:
            common = lean_bench.common_components("osmlu_test")
            config = rc.build_v13_sized_model_config(
                common, "tiny_shallow_decoder", 192
            )
            config.pheno_head_dim = PHENO_DIM
            config.landuse_head_dim = len(DEFAULT_CLASSES)
            torch.manual_seed(0)
            model = config.build()
            model.encoder.blocks = model.encoder.blocks[:2]
        return model

    pheno_only, batch = pheno_lean_module(
        compact_dir, bucket, both_model(False), pheno_target=True, **EXACT
    )
    # The same rows (seed 3, batch 24) with the side layer and the timeline inputs.
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("osmlu_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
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
        timeline_inputs=True,
    ).build(side_source(compact_dir, side_dir, num_samples=None))
    loader.reshuffle(1)
    flags: dict[str, Any] = {**EXACT, "pheno_target": True, "osm_landuse": True}
    both = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        both_model(True), device=torch.device("cpu")
    )
    both._trainer = lean_bench.StubTrainer(loader)
    both.attach_lean_loader(loader)
    both._state(0)
    batch_both = next(iter(loader))
    out_p, grads_p = step(pheno_only, batch)
    out_b, grads_b = step(both, batch_both)
    names_p, names_b = pheno_only._states[0].metric_names, both._states[0].metric_names
    assert [n for n in names_b if not n.startswith("osmlu/")] == names_p
    assert names_b.index("osmlu/loss") > max(
        names_b.index(n) for n in names_p if n.startswith("pheno/")
    )
    values = dict(zip(names_b, out_b))
    for i, name in enumerate(names_p):
        assert torch.equal(values[name], out_p[i]), name
    # The land-use head's LayerNorm and Linear (weights and biases) come last.
    assert len(grads_b) == len(grads_p) + 4
    for a, b in zip(grads_p, grads_b):
        assert torch.equal(a, b)


def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    side_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """With the exact flags and compile_glue: the eager step's numbers."""
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {**EXACT, "glue_rewrites": True, "osm_landuse": True}
    model = tiny_model(True)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(5)
        for p in model.landuse_head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    plain, batch = lean_module(
        compact_dir, side_dir, bucket, copy.deepcopy(model), **flags
    )
    compiled, _ = lean_module(
        compact_dir, side_dir, bucket, copy.deepcopy(model), **flags, compile_glue=True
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
    tmp_path: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """FR_OSM_LANDUSE*: unset off everywhere; set: head, side layers, module fields."""
    import lean_common as lc

    for name in (
        "FR_OSM_LANDUSE",
        "FR_OSM_LANDUSE_DIR",
        "FR_OSM_LANDUSE_DIR_WIDE",
        "FR_OSM_LANDUSE_W",
        "FR_OSM_LANDUSE_CLASSES",
        "FR_OSM_LANDUSE_NEG",
        "FR_OSM_LANDUSE_HIDDEN",
        "FR_LEAN_BUCKETS",
    ):
        monkeypatch.delenv(name, raising=False)
    common = lean_bench.common_components("osmlu_test")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.landuse_head_dim is None
    assert lc.build_dataset_config(common).side_layers is None
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert not config.osm_landuse and config.osm_landuse_classes is None
    assert config.osm_landuse_weight == pytest.approx(0.1)
    monkeypatch.setenv("FR_OSM_LANDUSE", "1")
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide2")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.landuse_head_dim == len(DEFAULT_CLASSES)
    assert model.landuse_head_hidden == 0
    assert lc.build_dataset_config(common).side_layers == {
        OSM_LANDUSE: str(Path(lc.COMPACT_DIR)) + "_osmlu"
    }
    wide = lc.build_dataloader_config(common, 8).extra_sources[WIDE_SOURCE]
    assert wide.side_layers == {OSM_LANDUSE: str(Path(lc.COMPACT_DIR_WIDE)) + "_osmlu"}
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.osm_landuse and config.osm_landuse_classes == list(DEFAULT_CLASSES)
    assert config.osm_landuse_neg == "all"
    monkeypatch.setenv("FR_OSM_LANDUSE_DIR", str(tmp_path / "main"))
    monkeypatch.setenv("FR_OSM_LANDUSE_DIR_WIDE", "none")
    monkeypatch.setenv("FR_OSM_LANDUSE_W", "0.3")
    monkeypatch.setenv("FR_OSM_LANDUSE_CLASSES", "vineyard, orchard")
    monkeypatch.setenv("FR_OSM_LANDUSE_NEG", "mapped")
    monkeypatch.setenv("FR_OSM_LANDUSE_HIDDEN", "64")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.landuse_head_dim == 2 and model.landuse_head_hidden == 64
    assert lc.build_dataset_config(common).side_layers == {
        OSM_LANDUSE: str(tmp_path / "main")
    }
    wide = lc.build_dataloader_config(common, 8).extra_sources[WIDE_SOURCE]
    assert wide.side_layers is None
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.osm_landuse_weight == 0.3 and config.osm_landuse_neg == "mapped"
    assert config.osm_landuse_classes == ["vineyard", "orchard"]
    monkeypatch.setenv("FR_OSM_LANDUSE_CLASSES", "vineyard,corn")
    with pytest.raises(ValueError, match="distinct names"):
        rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)


# ------------------------------------------------------------------ the builder


def test_builder_tags_and_tiles() -> None:
    """The builder's tag classes, overlay tags and tile names."""
    assert builder.classify({"landuse": "vineyard", "crop": "grape"}) == (
        "vineyard",
        "grape",
        True,
    )
    assert builder.classify({"landuse": "orchard", "trees": "olive_trees"})[:2] == (
        "orchard",
        "olive_trees",
    )
    assert builder.classify({"building": "greenhouse", "landuse": "farmland"})[0] == (
        "farmland"
    )
    assert builder.classify({"building": "greenhouse"})[0] == "greenhouse_building"
    assert builder.classify({"natural": "wood"}) == (None, "", True)
    assert builder.classify({"leisure": "nature_reserve"}) == (None, "", False)
    assert builder.classify({"natural": "peninsula"})[2] is False
    assert builder.classify({"building": "yes"})[2] is False
    for lon, lat in [(10.5, 44.2), (-121.3, 36.9), (-61.5, 16.2), (147.0, -35.5)]:
        key = int(builder.tile_of(np.array([lon]), np.array([lat]))[0])
        lon0, lat0 = (int(v) for v in builder.tile_name(key).split("_")[1:])
        assert lon0 <= lon < lon0 + 2 and lat0 <= lat < lat0 + 2
    assert builder.is_olive("Olea europaea; OLIVE") and not builder.is_olive("apple")


def test_builder_burns_the_window_convention() -> None:
    """Row 0 is the window's north edge, column 0 its west edge, pixel centres burn."""
    from pyproj import Transformer

    epsg, x0, y0, crop = 32632, 40000, -530000, 8  # pixel row = -northing / 10
    to_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    west, north = x0 * 10.0, -y0 * 10.0

    def ll_box(e0: float, e1: float, n0: float, n1: float) -> Any:
        import shapely

        xs = np.linspace(e0, e1, 9)
        ys = np.linspace(n0, n1, 9)
        ring = (
            [(x, n0) for x in xs]
            + [(e1, y) for y in ys]
            + [(x, n1) for x in xs[::-1]]
            + [(e0, y) for y in ys[::-1]]
        )
        lon, lat = to_ll.transform(*np.array(ring).T)
        return shapely.Polygon(np.stack([lon, lat], 1))

    # The north-west quarter plus a 4 m sliver of the next column (no pixel centre).
    nw = ll_box(west, west + 44, north - 40, north)
    lon, lat = to_ll.transform([west - 50, west + 130], [north - 130, north + 50])
    bbox = np.array([min(lon), min(lat), max(lon), max(lat)])
    mask = builder.burn([nw], bbox, epsg, x0, y0, crop, 10.0)
    want = np.zeros((crop, crop), np.uint8)
    want[:4, :4] = 1
    np.testing.assert_array_equal(mask, want)
    # Outside the window: nothing.
    far = ll_box(west + 200, west + 300, north - 300, north - 200)
    assert builder.burn([far], bbox, epsg, x0, y0, crop, 10.0) is None


def test_builder_pastis_and_france_masks() -> None:
    """Windows over the PASTIS tiles (T32ULU reaches into Germany) and near France."""
    from pyproj import Transformer

    points = {  # lon, lat, (in a PASTIS tile, within 5 km of France)
        "germany_in_T32ULU": (7.72, 48.10, True, False),  # ~11 km east of the Rhine
        "freiburg": (7.85, 47.99, False, False),  # east of T32ULU (~7.79 there)
        "kehl": (7.815, 48.575, False, True),  # across the Rhine from Strasbourg
        "avignon_T31TFJ": (4.80, 43.95, True, True),
        "paris": (2.35, 48.85, False, True),
        "basel": (7.588, 47.56, False, True),  # south of T32ULU, at the border
        "zurich": (8.54, 47.37, False, False),
        "guadeloupe": (-61.55, 16.25, False, True),  # overseas department
    }
    lon = np.array([v[0] for v in points.values()])
    lat = np.array([v[1] for v in points.values()])
    crop = 32
    win: dict[str, Any] = {"lon": lon, "lat": lat}
    corners_lon, corners_lat = np.zeros((len(lon), 4)), np.zeros((len(lon), 4))
    for i, (lo, la) in enumerate(zip(lon, lat)):
        zone = int((lo + 180) // 6) + 1
        epsg = (32600 if la >= 0 else 32700) + zone
        fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        back = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        x, y = fwd.transform(lo, la)
        for k, (dx, dy) in enumerate(((0, 0), (crop, 0), (0, crop), (crop, crop))):
            corners_lon[i, k], corners_lat[i, k] = back.transform(
                x - 160 + dx * 10, y + 160 - dy * 10
            )
    win.update(corners_lon=corners_lon, corners_lat=corners_lat)
    in_pastis, counts = builder.pastis_mask(win)
    np.testing.assert_array_equal(in_pastis, [v[2] for v in points.values()])
    assert counts["T32ULU"] == 1 and counts["T31TFJ"] == 1
    if not NATURAL_EARTH.exists():
        pytest.skip(f"{NATURAL_EARTH} not found")
    in_france = builder.france_mask(lon, lat, str(NATURAL_EARTH))
    np.testing.assert_array_equal(in_france, [v[3] for v in points.values()])


# ------------------------------------------------------------------ the built layers

SETS = ["fr_c32", "fr_c64", "fr_c32x2"]


@pytest.mark.parametrize("name", SETS)
def test_real_side_layers(name: str) -> None:
    """The built layers: tied to their set, aligned with its OSM building band, masks."""
    side = DATASETS / f"{name}_osmlu"
    if not (side / "meta.json").exists():
        pytest.skip(f"{side} not built")
    meta = json.loads((side / "meta.json").read_text())
    parent = json.loads((DATASETS / name / "meta.json").read_text())
    assert meta["parent_build_id"] == parent["build_id"]
    assert (
        meta["num_rows"] == parent["num_rows"] and meta["crop_px"] == parent["crop_px"]
    )
    check_bit_table(meta["bits"])
    assert meta["failed_tiles"] == []
    # The builder's round trip against the stored building band (report section 2.5).
    assert meta["alignment_check"], "no alignment check recorded"
    for tile, check in meta["alignment_check"].items():
        assert check["rows"] >= 100, tile
        assert check["best_shift"] == [0, 0], tile
        assert check["iou_shift_0"] >= 0.75, tile
        assert check["iou_transposed"] < 0.3, tile
    stats = np.load(side / "stats.npz")
    valid = np.load(side / "valid.npy")
    assert valid.shape == (parent["num_rows"],)
    np.testing.assert_array_equal(
        valid, ~stats["in_france"] & ~stats["in_pastis"] & stats["tile_ok"]
    )
    lon, lat = stats["lon"], stats["lat"]
    # No valid window centre well inside a PASTIS tile (its lon/lat box shrunk by
    # 0.06 deg: the tiles are UTM squares), nor in mainland France.
    boxes = [(-1.64, -0.10, 48.63, 49.64), (4.23, 5.63, 43.24, 44.25)]
    boxes += [(4.29, 5.76, 45.93, 46.95), (6.28, 7.80, 47.73, 48.75)]
    for lo0, lo1, la0, la1 in boxes:
        inside = (lon > lo0 + 0.06) & (lon < lo1 - 0.06)
        inside &= (lat > la0 + 0.06) & (lat < la1 - 0.06)
        assert inside.any() and not valid[inside].any()
    france = (lon > -1.0) & (lon < 4.0) & (lat > 44.0) & (lat < 48.5)
    assert france.sum() > 1000 and not valid[france].any()
    assert 0.9 < valid.mean() < 0.97


def test_real_loader_alignment() -> None:
    """fr_c32 + its layer through the loader: the maps' window, OSM bands agree.

    The side rows sit at the rows of the stored maps (found from SRTM), and the stored
    OSM ``leisure`` band (parks, pitches, gardens: OSM areas) lies inside the side
    layer's ``mapped`` bit far more often at zero shift than transposed.
    """
    side = DATASETS / "fr_c32_osmlu"
    if not (side / "meta.json").exists():
        pytest.skip(f"{side} not built")
    source = CompactSourceConfig(
        compact_dir=str(DATASETS / "fr_c32"),
        training_modalities=MODALITIES,
        num_samples=3000,
        side_layers={OSM_LANDUSE: str(side)},
    ).build()
    loader = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=64,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[LeanBucket(2, 12, 1, 2), LeanBucket(4, 8, 1, 4)],
        num_io_threads=8,
        prefetch_batches=2,
    ).build(source)
    loader.reshuffle(1)
    layer = np.load(side / f"{OSM_LANDUSE}.npy", mmap_mode="r")
    srtm = np.load(DATASETS / "fr_c32" / "srtm.npy", mmap_mode="r")
    leisure_band = 13  # Modality.OPENSTREETMAP_RASTER band "leisure"
    hit = hit_t = total = matched = 0
    try:
        for step_index in range(8):
            data = loader._make_batch(step_index).data
            x = data.side[OSM_LANDUSE].numpy()
            pixels = x.shape[1]
            osm = data.raw["openstreetmap_raster"].numpy()[..., 0, leisure_band] > 0
            col0 = data.col0.numpy()
            for i, row in enumerate(data.rows):
                stored = np.asarray(srtm[row][..., 0, 0])
                raw_srtm = data.raw["srtm"].numpy()[i, :, :, 0, 0]
                starts = [
                    h
                    for h in range(stored.shape[0] - pixels + 1)
                    if np.array_equal(stored[h : h + pixels], raw_srtm)
                ]
                if len(starts) == 1:
                    h = starts[0]
                    np.testing.assert_array_equal(
                        x[i], np.asarray(layer[row][h : h + pixels])
                    )
                    matched += 1
                if not data.side_valid[OSM_LANDUSE][i]:
                    continue
                c = col0[i]
                mapped = (x[i, :, c : c + pixels, 0, 1] & 1) > 0
                leisure = osm[i, :, c : c + pixels]
                hit += (leisure & mapped).sum()
                hit_t += (leisure & mapped.T).sum()
                total += leisure.sum()
    finally:
        source.close()
    assert matched > 200
    assert total > 500
    assert hit / total > 0.75 and hit / total > hit_t / total + 0.05


def test_mapped_negatives_numbers_are_recorded() -> None:
    """The bit summary the arms' defaults rest on (fr_c32, valid rows)."""
    side = DATASETS / "fr_c32_osmlu"
    if not (side / "meta.json").exists():
        pytest.skip(f"{side} not built")
    summary = json.loads((side / "meta.json").read_text())["bit_summary_valid_rows"]
    assert summary["vineyard"]["rows_ge_5pct"] > 3000
    assert summary["orchard"]["rows_ge_5pct"] > 3000
    assert 0.3 < summary["mapped"]["pixel_frac"] < 0.7
    for name in DEFAULT_CLASSES:
        assert summary[name]["pixel_frac"] > 0, name
