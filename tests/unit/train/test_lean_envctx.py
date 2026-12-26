"""Tests of the lean path's climate-context supervision (``envctx``, CPU).

``FR_ENVCTX``: row layers built per compact set by ``scripts/fast_recipe/build_envctx.py``
(lever #6 of ``research/big_levers.md``): each row's window's 48-value z-scored ERA5-Land
climate vector and Koppen-Geiger class, gathered by row index into the batch; a
zero-initialized window-level head on the mean of the location tokens predicts them
(smooth-L1 on the vector, cross-entropy on the class), rows without ERA5-Land data
carrying no weight.

The ``test_real_*`` tests read the built row layers on Weka (skipped without them).
"""

import copy
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.data.lean_loader import (
    CompactSource,
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train.lean.buckets import WIDE_SOURCE, LeanBucket
from olmoearth_pretrain.train.lean.envctx import (
    ENVCTX,
    ENVCTX_DIM,
    ENVCTX_GROUPS,
    FEATURE_NAMES,
    KOPPEN,
    KOPPEN_CLASSES,
    NUM_KOPPEN,
    check_features,
    check_koppen,
    envctx_losses,
    head_dim,
    koppen_ce,
    masked_r2,
    masked_smooth_l1,
    pool_tokens,
)
from olmoearth_pretrain.train.train_module.lean_latent_mim import HEAD_SUM_METRICS
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    MODALITIES,
    compact_dir,
    masking_config,
    write_compact_set,
)
from tests.unit.train.test_lean_osmlu import lean_module as osmlu_lean_module
from tests.unit.train.test_lean_osmlu import side_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_osmlu import tiny_model as osmlu_tiny_model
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

import build_envctx as builder  # noqa: E402
import lean_bench  # noqa: E402
import recipe_common as rc  # noqa: E402

DATASETS = Path("/weka/dfive-default/josiah/fast_recipe/datasets")
# Digests (metric names + values + gradients, per parameter name) of one lean step of
# the tiny model, from the code before the option existed (commit 753656e5a, the
# josiah/fast-recipe head this branch starts from): the plain step, the step with the
# phenology target and the step with the OSM land-use term (its head perturbed), per
# bucket (patch size, grid, timesteps, query patch size). With
# test_lean_speedups.DIGEST_THREADS (4) intra-op threads and full fp32 matmuls.
GOLDEN_STEPS = {
    "2,3,5,1,plain": "e39bbf17dde10952",
    "2,3,5,1,pheno": "8a7efcbefd4516b9",
    "2,3,5,1,osmlu": "cd6467e83a1bd708",
    "1,4,3,1,plain": "05a4e1637e93f65a",
    "1,4,3,1,pheno": "c58d18667d21f79c",
    "1,4,3,1,osmlu": "c28c418abee64a75",
    "4,2,6,2,plain": "db81d9133f044f69",
    "4,2,6,2,pheno": "1fb65e7a9d5d13ee",
    "4,2,6,2,osmlu": "1d5454d503dd1a87",
}
WIDE_CROP = 16
WIDE_ROWS = 40
ENVCTX_METRICS = [
    "envctx/loss",
    "envctx/r2",
    *(f"envctx/r2_{g}" for g in ENVCTX_GROUPS),
    "envctx/valid_frac",
]
KOPPEN_METRICS = ["envctx/koppen_loss", "envctx/koppen_acc", "envctx/koppen_valid_frac"]
# The labelled flag and ratio sums (code review B5), after the metrics above.
ENVCTX_SUMS = list(HEAD_SUM_METRICS["envctx"])
KOPPEN_SUMS = list(HEAD_SUM_METRICS["envctx_koppen"])
NOT_IN_GOLDEN = frozenset(n for names in HEAD_SUM_METRICS.values() for n in names)


# ------------------------------------------------------------------ fixtures


def write_row_layer(
    compact: Path,
    root: Path,
    seed: int = 0,
    parent_build_id: str | None = None,
    num_rows: int | None = None,
    koppen: bool = True,
    shape: tuple[int, ...] | None = None,
) -> Path:
    """Random envctx vectors (and Koppen classes 0..30) with random validity."""
    meta = json.loads((compact / "meta.json").read_text())
    rows, crop = meta["num_rows"], meta["crop_px"]
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    values = np.clip(rng.normal(size=shape or (rows, ENVCTX_DIM)), -5, 5)
    np.save(root / f"{ENVCTX}.npy", values.astype(np.float16))
    np.save(root / "valid.npy", rng.random(rows) > 0.3)
    row_meta: dict[str, Any] = {
        "format_version": 1,
        "layer": ENVCTX,
        "build_id": f"row-{seed}",
        "parent_build_id": parent_build_id or meta["build_id"],
        "num_rows": num_rows if num_rows is not None else rows,
        "crop_px": crop,
        "features": [{"name": n} for n in FEATURE_NAMES],
    }
    if koppen:
        cls = rng.integers(0, NUM_KOPPEN + 1, size=(rows, 1)).astype(np.uint8)
        np.save(root / f"{KOPPEN}.npy", cls)
        np.save(
            root / f"{KOPPEN}_valid.npy", (cls[:, 0] > 0) & (rng.random(rows) > 0.2)
        )
        row_meta["koppen"] = {"classes": list(KOPPEN_CLASSES)}
    (root / "meta.json").write_text(json.dumps(row_meta))
    return root


@pytest.fixture(scope="module")
def row_dir(compact_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:  # noqa: F811
    """The fixture set's row layers (envctx and koppen)."""
    return write_row_layer(compact_dir, tmp_path_factory.mktemp("rows") / "envctx")


@pytest.fixture(scope="module")
def wide_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A 16 px compact set and its row layers (envctx only)."""
    wide = write_compact_set(
        tmp_path_factory.mktemp("compact_wide"), crop=WIDE_CROP, rows=WIDE_ROWS, seed=5
    )
    return wide, write_row_layer(
        wide, tmp_path_factory.mktemp("rows_wide") / "envctx", seed=1, koppen=False
    )


def layers_of(row: Path | None, koppen: bool = True) -> dict[str, str] | None:
    """``row_layers`` for a directory (None: none)."""
    if row is None:
        return None
    out = {ENVCTX: str(row)}
    if koppen:
        out[KOPPEN] = str(row)
    return out


def row_source(
    compact: Path,
    row: Path | None,
    num_samples: int | None = NUM_SAMPLES,
    koppen: bool = True,
    **kw: Any,
) -> CompactSource:
    """The fixture set as a source, with the row layers or not."""
    return CompactSourceConfig(
        compact_dir=str(compact),
        training_modalities=MODALITIES,
        num_samples=num_samples,
        row_layers=layers_of(row, koppen),
        **kw,
    ).build()


def digests_without_rows(loader: LeanDataLoader) -> list[tuple[int, int, str]]:
    """``test_lean_startup.batch_digests`` over every tensor but the row layers'."""
    out = []
    for epoch in (1, 2):
        loader.reshuffle(epoch)
        loader.batches_processed = 0
        for batch in loader:
            h = hashlib.sha256()
            h.update(np.asarray(batch.data.rows).tobytes())
            for key, value in sorted(batch.data.tensors().items()):
                if key.startswith("row"):
                    continue
                h.update(key.encode())
                h.update(str(tuple(value.shape)).encode())
                h.update(value.numpy().tobytes())
            out.append((epoch, batch.data.bucket_index, h.hexdigest()[:16]))
    return out


def check_row_batch(batch: Any, row: Path | None, koppen: bool = True) -> None:
    """The batch's row values / validity are the files' at the batch's stored rows."""
    data = batch.data
    tensors = data.tensors()
    b = data.batch_size
    x, valid = tensors[f"row/{ENVCTX}"], tensors[f"row_valid/{ENVCTX}"]
    assert x.dtype == torch.float16 and x.shape == (b, ENVCTX_DIM)
    assert valid.dtype == torch.bool and valid.shape == (b,)
    if row is None:
        assert not x.any() and not valid.any()
    else:
        file = np.load(row / f"{ENVCTX}.npy")
        np.testing.assert_array_equal(x.numpy(), file[data.rows])
        np.testing.assert_array_equal(
            valid.numpy(), np.load(row / "valid.npy")[data.rows]
        )
    if koppen:
        k, kv = tensors[f"row/{KOPPEN}"], tensors[f"row_valid/{KOPPEN}"]
        assert k.dtype == torch.uint8 and k.shape == (b, 1)
        if row is None or not (row / f"{KOPPEN}.npy").exists():
            assert not k.any() and not kv.any()
        else:
            np.testing.assert_array_equal(
                k.numpy(), np.load(row / f"{KOPPEN}.npy")[data.rows]
            )
            # Its own validity file, not valid.npy.
            np.testing.assert_array_equal(
                kv.numpy(), np.load(row / f"{KOPPEN}_valid.npy")[data.rows]
            )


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
def test_row_layer_is_gathered_by_row(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    tmp_path: Path,
    mode: dict[str, Any],
) -> None:
    """Pread / RAM / background / local copy: each row's own vector and validity.

    Every other tensor (and every mock tensor) is the loader's without row layers.
    """
    kw = dict(mode)
    if kw.pop("local_cache", False):
        kw.update(
            local_cache_dir=str(tmp_path / "cache"),
            local_cache_threads=2,
            local_cache_chunk_mib=4096 / 2**20,
        )
    source = row_source(compact_dir, row_dir, **kw)
    loader = build_loader(source)
    try:
        assert loader.row_layers == {
            ENVCTX: ("float16", ENVCTX_DIM),
            KOPPEN: ("uint8", 1),
        }
        assert digests_without_rows(loader) == GOLDEN
        seen = 0
        for epoch in (1, 2):
            loader.reshuffle(epoch)
            loader.batches_processed = 0
            for batch in loader:
                check_row_batch(batch, row_dir)
                seen += batch.data.batch_size
        assert seen > 50
        # Mock batches: the same other values, random row values, every row valid.
        h = hashlib.sha256()
        for i in range(len(loader.buckets)):
            tensors = loader.get_mock_batch(i).data.tensors()
            for key, value in sorted(tensors.items()):
                if not key.startswith("row"):
                    h.update(value.numpy().tobytes())
            assert tensors[f"row_valid/{ENVCTX}"].all()
            assert tensors[f"row/{ENVCTX}"].abs().sum() > 0
        assert h.hexdigest()[:16] == GOLDEN_MOCKS
    finally:
        source.close()


def test_microbatches_slice_the_rows(compact_dir: Path, row_dir: Path) -> None:  # noqa: F811
    """Gradient accumulation: each microbatch holds its rows' values."""
    loader = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=8,
        grad_accum_steps=2,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[LeanBucket(2, 2, 4, 1)],
        num_io_threads=2,
        prefetch_batches=2,
    ).build(row_source(compact_dir, row_dir, num_samples=None))
    loader.reshuffle(1)
    batch = next(iter(loader))
    file = np.load(row_dir / f"{ENVCTX}.npy")
    parts = batch.data.microbatches()
    assert len(parts) == 2
    for i, part in enumerate(parts):
        rows = batch.data.rows[i * 4 : (i + 1) * 4]
        np.testing.assert_array_equal(part[f"row/{ENVCTX}"].numpy(), file[rows])


def test_without_row_layers_nothing_changes(compact_dir: Path) -> None:  # noqa: F811
    """No row layer: no row tensors and the fingerprint from before."""
    plain = row_source(compact_dir, None)
    loader = build_loader(plain)
    assert loader.row_layers == {}
    loader.reshuffle(1)
    batch = next(iter(loader))
    assert batch.data.row == {} and batch.data.row_valid == {}
    assert not any(k.startswith("row") for k in batch.data.tensors())
    assert plain.read_names == MODALITIES
    h = hashlib.sha256()
    h.update(
        f"{str(compact_dir)},{plain.meta.get('build_id')},"
        f"{sorted(MODALITIES)},{NUM_SAMPLES}".encode()
    )
    assert plain.fingerprint == h.hexdigest()


def test_row_layer_meta_is_checked(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    tmp_path: Path,
) -> None:
    """A row layer built for another set (build_id, rows) or not 2-D is refused."""
    with_rows = row_source(compact_dir, row_dir)
    assert with_rows.fingerprint != row_source(compact_dir, None).fingerprint
    other = write_row_layer(compact_dir, tmp_path / "a", parent_build_id="other")
    with pytest.raises(ValueError, match="was built for"):
        row_source(compact_dir, other)
    rows = write_row_layer(compact_dir, tmp_path / "b", num_rows=7)
    with pytest.raises(ValueError, match="was built for"):
        row_source(compact_dir, rows)
    meta = json.loads((compact_dir / "meta.json").read_text())
    flat = write_row_layer(
        compact_dir, tmp_path / "c", shape=(meta["num_rows"],), koppen=False
    )
    with pytest.raises(ValueError, match="row layer shape"):
        row_source(compact_dir, flat, koppen=False)
    with pytest.raises(ValueError, match="modality's name"):
        CompactSourceConfig(
            compact_dir=str(compact_dir),
            training_modalities=MODALITIES,
            row_layers={"worldcover": str(row_dir)},
        ).build()


def wide_loader(
    compact: Path,
    row: Path | None,
    wide: Path,
    wide_row: Path | None,
    buckets: list[LeanBucket],
) -> LeanDataLoader:
    """A loader over the main fixture set and the 16 px set (each with its layers)."""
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
                row_layers=layers_of(wide_row, koppen=False),
            )
        },
    )
    loader = config.build(row_source(compact, row, num_samples=None))
    loader.reshuffle(1)
    return loader


@pytest.mark.parametrize("wide_has_layer", [True, False])
def test_extra_source_row_layer(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    wide_dirs: tuple[Path, Path],
    wide_has_layer: bool,
) -> None:
    """The wide set's own vectors, or zeros and invalid rows; no Koppen there."""
    wide, wide_row = wide_dirs
    buckets = [
        LeanBucket(2, 2, 4, 1),
        LeanBucket(4, 4, 3, 2, batch_fraction=0.5, source=WIDE_SOURCE),
    ]
    loader = wide_loader(
        compact_dir, row_dir, wide, wide_row if wide_has_layer else None, buckets
    )
    seen = set()
    for step_index in range(loader.total_batches):
        batch = loader._make_batch(step_index)
        is_wide = batch.data.bucket.source is not None
        seen.add(is_wide)
        if not is_wide:
            check_row_batch(batch, row_dir)
        else:
            check_row_batch(batch, wide_row if wide_has_layer else None)
    assert seen == {True, False}


# ------------------------------------------------------------------ losses


def test_losses_match_the_reference_and_mask() -> None:
    """Smooth-L1, R^2 and the Koppen CE against direct formulas; masks respected."""
    gen = torch.Generator().manual_seed(0)
    b = 9
    out = torch.randn(b, head_dim(True), generator=gen)
    target = torch.randn(b, ENVCTX_DIM, generator=gen).half()
    valid = torch.tensor([1, 0, 1, 1, 0, 1, 1, 1, 0], dtype=torch.bool)
    cls = torch.tensor(
        [[3], [0], [30], [31], [7], [1], [255], [12], [5]], dtype=torch.uint8
    )
    kvalid = torch.tensor([1, 1, 1, 1, 0, 1, 1, 1, 1], dtype=torch.bool)
    term, kterm, metrics = envctx_losses(out, target, valid, cls, kvalid, beta=0.5)
    t = target.float()
    pred = out[:, :ENVCTX_DIM]
    diff = (pred - t).abs()
    huber = torch.where(diff < 0.5, 0.5 * diff**2 / 0.5, diff - 0.25)
    want = huber[valid].mean()
    torch.testing.assert_close(term, want)
    sse = ((pred - t)[valid] ** 2).sum()
    sst = ((t[valid] - t[valid].mean(0)) ** 2).sum()
    torch.testing.assert_close(metrics["envctx/r2"], 1 - sse / sst)
    # Koppen: rows with a valid class 1..30 only (0, 31, 255 and invalid rows ignored).
    ok = torch.tensor([1, 0, 1, 0, 0, 1, 0, 1, 1], dtype=torch.bool)
    logits = out[:, ENVCTX_DIM:]
    target_k = cls[:, 0].long() - 1
    want_k = F.cross_entropy(logits[ok], target_k[ok])
    torch.testing.assert_close(kterm, want_k)
    acc = (logits[ok].argmax(-1) == target_k[ok]).float().mean()
    torch.testing.assert_close(metrics["envctx/koppen_acc"], acc)
    torch.testing.assert_close(metrics["envctx/koppen_valid_frac"], ok.float().mean())
    torch.testing.assert_close(metrics["envctx/valid_frac"], valid.float().mean())
    assert list(metrics) == ENVCTX_METRICS + KOPPEN_METRICS + ENVCTX_SUMS + KOPPEN_SUMS
    # Values in invalid rows do not matter.
    t2 = target.clone()
    t2[~valid] = 100
    term2, _, metrics2 = envctx_losses(out, t2, valid, cls, kvalid, beta=0.5)
    assert torch.equal(term, term2)
    assert torch.equal(metrics["envctx/r2"], metrics2["envctx/r2"])
    # No valid row: zero terms and zero gradients.
    out.requires_grad_(True)
    none = torch.zeros(b, dtype=torch.bool)
    term0, kterm0, metrics0 = envctx_losses(out, target, none, cls, none)
    assert kterm0 is not None
    assert (
        float(term0) == 0 and float(kterm0) == 0 and float(metrics0["envctx/r2"]) == 0
    )
    (term0 + kterm0).backward()
    assert not out.grad.any()
    # A perfect prediction: R^2 = 1, loss 0; without classes no Koppen term.
    term1, kterm1, metrics1 = envctx_losses(t.clone(), target, valid)
    assert float(term1) == 0 and kterm1 is None
    torch.testing.assert_close(metrics1["envctx/r2"], torch.tensor(1.0))
    assert list(metrics1) == ENVCTX_METRICS + ENVCTX_SUMS


def test_loss_helpers() -> None:
    """masked_smooth_l1 / masked_r2 / koppen_ce / pool_tokens edge cases."""
    x = torch.zeros(3, 4)
    y = torch.ones(3, 4)
    v = torch.tensor([True, False, True])
    assert float(masked_smooth_l1(x, y, v)) == 0.5
    assert float(masked_smooth_l1(x, y, v, beta=0.1)) == pytest.approx(0.95)
    assert float(masked_r2(y, y, v)) == 0.0  # no spread: 0, not NaN
    ce, acc = koppen_ce(torch.zeros(2, NUM_KOPPEN), torch.tensor([1, 0]), v[:2])
    assert float(ce) == pytest.approx(np.log(NUM_KOPPEN)) and float(acc) == 1.0
    tokens = torch.arange(24.0).reshape(2, 3, 4)
    assert torch.equal(pool_tokens(tokens), tokens.mean(1))
    assert head_dim(False) == ENVCTX_DIM == 48 and head_dim(True) == 78


def test_feature_and_class_tables() -> None:
    """The module's tables are the builder's; meta checks refuse others."""
    assert list(FEATURE_NAMES) == builder.FEATURE_NAMES
    assert list(KOPPEN_CLASSES) == list(builder.KOPPEN_CLASSES)
    check_features({"features": [{"name": n} for n in FEATURE_NAMES]})
    with pytest.raises(ValueError, match="differ"):
        check_features({"features": [{"name": n} for n in FEATURE_NAMES[:-1]]})
    check_koppen({"koppen": {"classes": list(KOPPEN_CLASSES)}})
    with pytest.raises(ValueError, match="differ"):
        check_koppen({})


# ------------------------------------------------------------------ the module


def tiny_model(head: bool, koppen: bool = True, hidden: int = 0) -> Any:
    """The tiny v1.3 model of the lean tests (2 encoder blocks), with the head or not."""
    common = lean_bench.common_components("envctx_test")
    config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    if head:
        config.envctx_head_dim = head_dim(koppen)
        config.envctx_head_hidden = hidden
    torch.manual_seed(0)
    model = config.build()
    model.encoder.blocks = model.encoder.blocks[:2]
    return model


def perturbed(model: Any) -> Any:
    """``model`` with its envctx head moved off zero (seeded)."""
    with torch.no_grad():
        gen = torch.Generator().manual_seed(5)
        for p in model.envctx_head.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    return model


def row_loader(
    compact: Path, row: Path | None, bucket: LeanBucket, koppen: bool = True
) -> Any:
    """The pheno tests' loader (batch 24, seed 3) with the row layers or not."""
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
    ).build(row_source(compact, row, num_samples=None, koppen=koppen))
    loader.reshuffle(1)
    return loader


def lean_module(
    compact: Path,
    row: Path | None,
    bucket: LeanBucket,
    model: Any,
    koppen_layer: bool = True,
    **flags: Any,
) -> tuple[Any, Any]:
    """The lean module (eager, fp32, CPU) on ``model``, bucket 0 prepared; a batch."""
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("envctx_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False, compile_model=False, autocast_precision=None
    )
    loader = row_loader(compact, row, bucket, koppen_layer)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False, **flags).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module._state(0)
    return module, next(iter(loader))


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
    side_dir: Path,  # noqa: F811
    key: str,
    highest_precision: None,  # noqa: F811
    digest_threads: None,  # noqa: F811
) -> None:
    """Off: the step (metrics, values, gradients) is bitwise the base commit's."""
    p, g, t, q, kind = key.split(",")
    bucket = LeanBucket(int(p), int(g), int(t), int(q))
    flags = dict(EXACT)
    if kind == "osmlu":
        model = osmlu_tiny_model(True)
        with torch.no_grad():
            gen = torch.Generator().manual_seed(5)
            for param in model.landuse_head.parameters():
                param.add_(0.05 * torch.randn(param.shape, generator=gen))
        module, batch = osmlu_lean_module(
            compact_dir, side_dir, bucket, model, osm_landuse=True, **flags
        )
    else:
        model = pheno_tiny_model(kind == "pheno")
        if kind == "pheno":
            flags["pheno_target"] = True
            with torch.no_grad():
                gen = torch.Generator().manual_seed(5)
                for param in model.pheno_head.parameters():
                    param.add_(0.05 * torch.randn(param.shape, generator=gen))
        module, batch = pheno_lean_module(compact_dir, bucket, model, **flags)
    assert not module.envctx and module.model.envctx_head is None
    assert step_digest(module, batch) == GOLDEN_STEPS[key]


def test_default_off_builds_nothing(compact_dir: Path, row_dir: Path) -> None:  # noqa: F811
    """Off (even with the row layers loaded): no head, metric names as before."""
    module, batch = lean_module(
        compact_dir, row_dir, LeanBucket(2, 3, 5, 1), tiny_model(False)
    )
    assert not module.envctx and not module.aux_terms
    assert not any(n.startswith("envctx") for n in module._states[0].metric_names)
    assert f"row/{ENVCTX}" in batch.data.tensors()


def test_settings_are_checked(compact_dir: Path, row_dir: Path) -> None:  # noqa: F811
    """On: needs the head (of the right width), the row layers and one view."""
    bucket = LeanBucket(2, 3, 5, 1)
    with pytest.raises(ValueError, match="envctx_head_dim"):
        lean_module(compact_dir, row_dir, bucket, tiny_model(False), envctx=True)
    with pytest.raises(ValueError, match="must output 78 values"):
        lean_module(
            compact_dir,
            row_dir,
            bucket,
            tiny_model(True, koppen=False),
            envctx=True,
            envctx_koppen_weight=0.02,
        )
    with pytest.raises(ValueError, match="must output 48 values"):
        lean_module(compact_dir, row_dir, bucket, tiny_model(True), envctx=True)
    with pytest.raises(ValueError, match="row layer"):
        lean_module(
            compact_dir, None, bucket, tiny_model(True, koppen=False), envctx=True
        )
    with pytest.raises(ValueError, match="'koppen' row"):
        lean_module(
            compact_dir,
            row_dir,
            bucket,
            tiny_model(True),
            koppen_layer=False,
            envctx=True,
            envctx_koppen_weight=0.02,
        )
    with pytest.raises(ValueError, match="num_views"):
        lean_module(
            compact_dir,
            row_dir,
            bucket,
            tiny_model(True, koppen=False),
            envctx=True,
            num_views=2,
            view_contrast="none",
        )
    with pytest.raises(ValueError, match="envctx_weight"):
        lean_module(
            compact_dir,
            row_dir,
            bucket,
            tiny_model(True, koppen=False),
            envctx=True,
            envctx_weight=0.0,
        )


def test_head_is_zero_init_and_keeps_the_other_weights() -> None:
    """Zero output at init; a forked RNG: every other weight as without the head."""
    with_head = tiny_model(True)
    without = dict(tiny_model(False).named_parameters())
    named = dict(with_head.named_parameters())
    extra = [n for n in named if n not in without]
    assert extra and all(n.startswith("envctx_head.") for n in extra)
    assert [n for n in named if not n.startswith("envctx_head.")] == list(without)
    for name, p in without.items():
        assert torch.equal(p, named[name]), name
    out = with_head.envctx_head(pool_tokens(torch.randn(3, 5, 192)))
    assert out.shape == (3, head_dim(True)) and not out.any()
    assert len([m for m in with_head.envctx_head]) == 2
    assert len([m for m in tiny_model(True, hidden=16).envctx_head]) == 4


@pytest.mark.parametrize("koppen", [True, False])
@pytest.mark.parametrize(
    "bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 6, 2)]
)
def test_zero_init_head_keeps_the_step_but_the_term(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    bucket: LeanBucket,
    koppen: bool,
    highest_precision: None,  # noqa: F811
) -> None:
    """At init: the v1.3 losses, metrics and every other gradient bitwise unchanged.

    The terms are those of a zero prediction; only the head's Linear gets a gradient,
    and it scales with the weights.
    """
    kw: dict[str, Any] = dict(envctx=True, envctx_koppen_weight=0.02 if koppen else 0.0)
    plain, batch = lean_module(compact_dir, row_dir, bucket, tiny_model(False), **EXACT)
    on, _ = lean_module(
        compact_dir, row_dir, bucket, tiny_model(True, koppen), **kw, **EXACT
    )
    heavy_kw: dict[str, Any] = {
        **kw,
        "envctx_weight": 0.2,
        "envctx_koppen_weight": 0.04 if koppen else 0.0,
    }
    heavy, _ = lean_module(
        compact_dir, row_dir, bucket, tiny_model(True, koppen), **heavy_kw, **EXACT
    )
    out_p, _ = step(plain, batch)
    torch.manual_seed(1234)
    out_o = on.run_lean_step(batch)
    names_p, names_o = plain._states[0].metric_names, on._states[0].metric_names
    env_names = [n for n in names_o if n.startswith("envctx/")]
    assert env_names == ENVCTX_METRICS + (KOPPEN_METRICS if koppen else []) + (
        ENVCTX_SUMS + (KOPPEN_SUMS if koppen else [])
    )
    assert [n for n in names_o if n not in env_names] == names_p
    values = dict(zip(names_o, out_o))
    for i, name in enumerate(names_p):
        assert torch.equal(values[name], out_p[i]), name
    grads_p = {
        n: p.grad for n, p in plain.model.named_parameters() if p.grad is not None
    }
    grads_o = {n: p.grad for n, p in on.model.named_parameters() if p.grad is not None}
    head = {n for n, _ in on.model.named_parameters() if n.startswith("envctx_head.")}
    assert set(grads_o) - set(grads_p) == head
    for name, g in grads_p.items():
        assert torch.equal(g, grads_o[name]), name
    for name in head:
        if name.startswith("envctx_head.1."):
            assert grads_o[name].abs().max() > 0, name
        else:  # the LayerNorm: behind a zero Linear
            assert not grads_o[name].any(), name
    # The terms at init: a zero prediction against the step's targets.
    tensors = batch.data.tensors()
    want, want_k, _ = envctx_losses(
        torch.zeros(batch.data.batch_size, head_dim(koppen)),
        tensors[f"row/{ENVCTX}"],
        tensors[f"row_valid/{ENVCTX}"],
        tensors[f"row/{KOPPEN}"] if koppen else None,
        tensors[f"row_valid/{KOPPEN}"] if koppen else None,
    )
    torch.testing.assert_close(values["envctx/loss"], want)
    assert float(want) > 0
    torch.testing.assert_close(
        values["envctx/valid_frac"], tensors[f"row_valid/{ENVCTX}"].float().mean()
    )
    if koppen:
        torch.testing.assert_close(values["envctx/koppen_loss"], want_k)
        torch.testing.assert_close(
            values["envctx/koppen_loss"], torch.tensor(float(np.log(NUM_KOPPEN)))
        )
    torch.manual_seed(1234)
    heavy.run_lean_step(batch)
    for name, p in heavy.model.named_parameters():
        if name.startswith("envctx_head.1."):
            torch.testing.assert_close(p.grad, 2 * grads_o[name])


def test_invalid_rows_carry_no_loss(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """Rows without ERA5 (valid False): no term, no gradient, whatever their values."""
    bucket = LeanBucket(2, 3, 5, 1)
    model = perturbed(tiny_model(True))
    kw: dict[str, Any] = dict(envctx=True, envctx_koppen_weight=0.02)
    on, batch = lean_module(compact_dir, row_dir, bucket, copy.deepcopy(model), **kw)
    flipped, _ = lean_module(compact_dir, row_dir, bucket, copy.deepcopy(model), **kw)
    data = batch.data
    invalid = ~data.row_valid[ENVCTX]
    kinvalid = ~data.row_valid[KOPPEN]
    assert invalid.any() and (~invalid).any() and kinvalid.any()
    out_a, grads_a = step(on, batch)
    data.row[ENVCTX][invalid] = 4.0
    data.row[KOPPEN][kinvalid] = 7
    out_b, grads_b = step(flipped, batch)
    assert torch.equal(out_a, out_b)
    for a, b in zip(grads_a, grads_b):
        assert torch.equal(a, b)
    # Every row invalid: zero terms and zero head gradients.
    data.row_valid[ENVCTX][:] = False
    data.row_valid[KOPPEN][:] = False
    out_c, grads_c = step(flipped, batch)
    values = dict(zip(flipped._states[0].metric_names, out_c))
    assert float(values["envctx/loss"]) == 0.0
    assert float(values["envctx/koppen_loss"]) == 0.0
    assert float(values["envctx/valid_frac"]) == 0.0
    names = [n for n, p in flipped.model.named_parameters() if p.grad is not None]
    for name, g in zip(names, grads_c):
        if name.startswith("envctx_head."):
            assert not g.any(), name


def test_the_term_trains_the_head_and_reaches_the_encoder(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """Once the head's Linear is nonzero, the term's gradient reaches the encoder only."""
    bucket = LeanBucket(2, 3, 5, 1)
    kw: dict[str, Any] = dict(envctx=True, envctx_koppen_weight=0.02)
    plain, batch = lean_module(compact_dir, row_dir, bucket, tiny_model(True), **kw)
    moved, _ = lean_module(
        compact_dir, row_dir, bucket, perturbed(tiny_model(True)), **kw
    )
    _, grads_a = step(plain, batch)
    out_b, grads_b = step(moved, batch)
    names = [n for n, p in moved.model.named_parameters() if p.grad is not None]
    assert len(names) == len(grads_a) == len(grads_b)
    diff = {n for n, a, b in zip(names, grads_a, grads_b) if not torch.equal(a, b)}
    assert any(n.startswith("encoder.") for n in diff)
    assert not any(n.startswith("decoder.") for n in diff)
    assert torch.isfinite(out_b).all()


def test_a_few_steps_fit_the_targets(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
) -> None:
    """SGD on the head alone: the term falls and the batch R^2 rises."""
    bucket = LeanBucket(2, 3, 5, 1)
    module, batch = lean_module(
        compact_dir,
        row_dir,
        bucket,
        tiny_model(True, koppen=False, hidden=64),
        envctx=True,
        envctx_weight=1.0,
    )
    head = list(module.model.envctx_head.parameters())
    opt = torch.optim.Adam(head, lr=1e-2)
    seen = []
    for _ in range(40):
        out = module.run_lean_step(batch)
        values = dict(zip(module._states[0].metric_names, out))
        seen.append((float(values["envctx/loss"]), float(values["envctx/r2"])))
        opt.step()
    # Random targets from 24 rows' pooled tokens: 0.42 -> 0.26, R^2 -0.06 -> 0.37.
    assert seen[-1][0] < 0.75 * seen[0][0]
    assert seen[-1][1] > seen[0][1] + 0.25


def test_with_the_phenology_target(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """Both on: at init the phenology step's numbers, plus the climate terms (last)."""
    from olmoearth_pretrain.train.lean.phenology import PHENO_DIM
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    bucket = LeanBucket(2, 3, 5, 1)

    def both_model(envctx: bool) -> Any:
        common = lean_bench.common_components("envctx_test")
        config = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
        config.pheno_head_dim = PHENO_DIM
        if envctx:
            config.envctx_head_dim = head_dim(True)
        torch.manual_seed(0)
        model = config.build()
        model.encoder.blocks = model.encoder.blocks[:2]
        return model

    pheno_only, batch = pheno_lean_module(
        compact_dir, bucket, both_model(False), pheno_target=True, **EXACT
    )
    common = lean_bench.common_components("envctx_test")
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
    ).build(row_source(compact_dir, row_dir, num_samples=None))
    loader.reshuffle(1)
    flags: dict[str, Any] = {
        **EXACT,
        "pheno_target": True,
        "envctx": True,
        "envctx_koppen_weight": 0.02,
    }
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
    assert [n for n in names_b if not n.startswith("envctx/")] == names_p
    assert names_b.index("envctx/loss") > max(
        names_b.index(n) for n in names_p if n.startswith("pheno/")
    )
    values = dict(zip(names_b, out_b))
    for i, name in enumerate(names_p):
        assert torch.equal(values[name], out_p[i]), name
    # The climate head's LayerNorm and Linear (weights and biases) come last.
    assert len(grads_b) == len(grads_p) + 4
    for a, b in zip(grads_p, grads_b):
        assert torch.equal(a, b)


def test_with_compile_glue(
    compact_dir: Path,  # noqa: F811
    row_dir: Path,
    highest_precision: None,  # noqa: F811
) -> None:
    """With the exact flags and compile_glue: the eager step's numbers."""
    bucket = LeanBucket(2, 2, 4, 1)
    flags: dict[str, Any] = {
        **EXACT,
        "glue_rewrites": True,
        "envctx": True,
        "envctx_koppen_weight": 0.02,
    }
    model = perturbed(tiny_model(True))
    plain, batch = lean_module(
        compact_dir, row_dir, bucket, copy.deepcopy(model), **flags
    )
    compiled, _ = lean_module(
        compact_dir, row_dir, bucket, copy.deepcopy(model), **flags, compile_glue=True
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
    """FR_ENVCTX*: unset off everywhere; set: head, row layers, module fields."""
    import lean_common as lc

    for name in (
        "FR_ENVCTX",
        "FR_ENVCTX_DIR",
        "FR_ENVCTX_DIR_WIDE",
        "FR_ENVCTX_W",
        "FR_ENVCTX_KOPPEN_W",
        "FR_ENVCTX_BETA",
        "FR_ENVCTX_HIDDEN",
        "FR_LEAN_BUCKETS",
    ):
        monkeypatch.delenv(name, raising=False)
    common = lean_bench.common_components("envctx_test")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.envctx_head_dim is None
    assert lc.build_dataset_config(common).row_layers is None
    config: Any = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert not config.envctx and config.envctx_koppen_weight == 0.0
    # On, with directories that have the Koppen layer: default weights.
    main, wide = tmp_path / "main", tmp_path / "wide"
    for d, koppen in ((main, True), (wide, False)):
        d.mkdir()
        if koppen:
            (d / "koppen.npy").write_bytes(b"")
    monkeypatch.setenv("FR_ENVCTX", "1")
    monkeypatch.setenv("FR_ENVCTX_DIR", str(main))
    monkeypatch.setenv("FR_ENVCTX_DIR_WIDE", str(wide))
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide2")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.envctx_head_dim == head_dim(True) and model.envctx_head_hidden == 0
    assert lc.build_dataset_config(common).row_layers == {
        ENVCTX: str(main),
        KOPPEN: str(main),
    }
    extra = lc.build_dataloader_config(common, 8).extra_sources[WIDE_SOURCE]
    assert extra.row_layers == {ENVCTX: str(wide)}
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.envctx and config.envctx_weight == pytest.approx(0.1)
    assert config.envctx_koppen_weight == pytest.approx(0.02)
    assert config.envctx_beta == 1.0
    # Overrides; the Koppen term off; the wide set without targets.
    monkeypatch.setenv("FR_ENVCTX_KOPPEN_W", "0")
    monkeypatch.setenv("FR_ENVCTX_DIR_WIDE", "none")
    monkeypatch.setenv("FR_ENVCTX_W", "0.3")
    monkeypatch.setenv("FR_ENVCTX_BETA", "0.5")
    monkeypatch.setenv("FR_ENVCTX_HIDDEN", "64")
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192)
    assert model.envctx_head_dim == head_dim(False) and model.envctx_head_hidden == 64
    assert lc.build_dataset_config(common).row_layers == {ENVCTX: str(main)}
    assert (
        lc.build_dataloader_config(common, 8).extra_sources[WIDE_SOURCE].row_layers
        is None
    )
    config = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert config.envctx_weight == 0.3 and config.envctx_koppen_weight == 0.0
    assert config.envctx_beta == 0.5
    # Default Koppen weight without koppen.npy in the main directory: 0.
    monkeypatch.delenv("FR_ENVCTX_KOPPEN_W")
    monkeypatch.setenv("FR_ENVCTX_DIR", str(wide))
    assert rc.envctx_koppen_weight() == 0.0
    monkeypatch.setenv("FR_ENVCTX_KOPPEN_W", "-1")
    with pytest.raises(ValueError, match="FR_ENVCTX_KOPPEN_W"):
        rc.envctx_koppen_weight()


# ------------------------------------------------------------------ the builder


def test_builder_features_on_synthetic_series() -> None:
    """Known series give the documented values; months follow the first day."""
    t = builder.NUM_DAYS
    first = np.array([(np.datetime64("2021-01-01") - builder.EPOCH).astype(np.int64)])
    month = builder.months_of(first)
    assert month.shape == (1, t) and month[0, 0] == 0 and month[0, 31] == 1
    assert month[0, 365] == 0  # 2022-01-01
    x = np.zeros((1, len(builder.ERA5_VARS), t))
    v = builder.V
    # t2m: 10 degC in January..June, 20 degC in July..December; d2m 4 K lower.
    x[0, v["t2m"]] = np.where(month[0] < 6, 283.15, 293.15)
    x[0, v["d2m"]] = x[0, v["t2m"]] - 4
    x[0, v["tp"]] = 0.002  # 2 mm every day
    x[0, v["pev"]] = -0.004  # 4 mm / day potential evaporation
    x[0, v["e"]] = -0.001
    x[0, v["ro"]] = 0.0005
    x[0, v["ssrd"]] = 20e6
    x[0, v["ssr"]] = 16e6
    x[0, v["str"]] = -5e6
    x[0, v["swvl1"]] = 0.3
    x[0, v["swvl2"]] = 0.25
    x[0, v["u10"]] = 3.0
    x[0, v["v10"]] = 4.0
    feats, mon = builder.window_features(x, month)
    f = dict(zip(builder.FEATURE_NAMES, feats[0]))
    assert f["t2m_mean"] == pytest.approx(15.0)
    assert f["t2m_range"] == pytest.approx(10.0)
    assert f["t2m_daily_sd"] == pytest.approx(0.0, abs=1e-9)
    assert f["frost_day_frac"] == 0.0
    share_warm = (month[0] >= 6).mean()
    assert f["gdd5"] == pytest.approx((5 + 10 * share_warm) * 365.25 / 1000)
    assert f["d2m_mean"] == pytest.approx(10 + 10 * share_warm - 4)
    assert f["dewpoint_depression"] == pytest.approx(4.0)
    assert f["tp_annual_log"] == pytest.approx(np.log1p(2 * 365.25))
    assert f["tp_seasonality_cv"] == pytest.approx(0.0, abs=1e-9)
    assert f["wet_day_frac"] == 1.0
    assert f["pev_annual_log"] == pytest.approx(np.log1p(4 * 365.25))
    assert f["e_annual_log"] == pytest.approx(np.log1p(365.25))
    assert f["aridity_log"] == pytest.approx(np.log((730.5 + 10) / (1461 + 10)))
    assert f["ro_annual_log"] == pytest.approx(np.log1p(0.5 * 365.25))
    assert f["ssrd_mean"] == pytest.approx(20.0) and f["ssrd_range"] == pytest.approx(0)
    assert f["str_mean"] == pytest.approx(-5.0)
    assert f["albedo_mean"] == pytest.approx(0.2)
    assert f["albedo_max_month"] == pytest.approx(0.2)
    assert f["swvl1_mean"] == pytest.approx(0.3) and f["swvl2_mean"] == pytest.approx(
        0.25
    )
    assert f["wind_mean"] == pytest.approx(5.0)
    assert f["t2m_Jan"] == pytest.approx(10.0) and f["t2m_Dec"] == pytest.approx(20.0)
    assert f["tp_Jul"] == pytest.approx(np.log1p(2.0))
    assert mon.shape == (1, 14, 12)


def test_builder_gaps_and_reads(tmp_path: Path) -> None:
    """-9999 days are filled from the same month; mostly-missing windows are invalid.

    The first timestamp is read from both metadata formats (list or repr string).
    """
    t = builder.NUM_DAYS
    first = (np.datetime64("2020-03-05") - builder.EPOCH).astype(np.int64)
    days = np.datetime64("2020-03-05") + np.arange(t)
    stamps = [
        [f"{d}T00:00:00Z", f"{d + np.timedelta64(1, 'D')}T00:00:00Z"] for d in days
    ]
    rng = np.random.default_rng(0)
    data = rng.normal(300, 1, size=(14, t, 1, 1)).astype(np.float32)
    data[7, 700:, 0, 0] = builder.FILL_VALUE  # str: a missing block at the end
    root = tmp_path / "windows"
    good = Path(builder.era5_dir(32631, 5, -7, str(root)))
    good.mkdir(parents=True)
    np.save(good / "data.npy", data)
    meta = {"projection": {}, "num_timesteps": t, "timestamps": stamps}
    (good / "metadata.json").write_text(json.dumps(meta, separators=(",", ":")))
    status, x, f = builder.read_window((32631, 5, -7, str(root)))
    assert status == builder.OK and f == first and np.isnan(x[7, 700:]).all()
    filled, count = builder.fill_gaps(x[None], builder.months_of(np.array([f])))
    assert count[0] == 20 and np.isfinite(filled).all()
    month = builder.months_of(np.array([f]))[0]
    m = month[705]
    same = (month == m) & ~np.isnan(x[7])
    assert filled[0, 7, 705] == pytest.approx(x[7][same].mean())
    # Repr-string timestamps (the older format); a water window (all -9999).
    water = Path(builder.era5_dir(32631, 6, -7, str(root)))
    water.mkdir(parents=True)
    np.save(water / "data.npy", np.full_like(data, builder.FILL_VALUE))
    meta["timestamps"] = repr([[a.replace("Z", "Z"), b] for a, b in stamps])
    (water / "metadata.json").write_text(json.dumps(meta))
    status, x, f = builder.read_window((32631, 6, -7, str(root)))
    assert status == builder.NO_DATA and x is None and f == first
    assert builder.read_window((32631, 7, -7, str(root)))[0] == builder.NO_LAYER
    chunk = builder.window_chunk(
        (np.array([[32631, 5, -7], [32631, 6, -7], [32631, 7, -7]]), str(root), 2)
    )
    assert list(chunk["status"]) == [builder.OK, builder.NO_DATA, builder.NO_LAYER]
    assert np.isfinite(chunk["feats"][0]).all() and np.isnan(chunk["feats"][1:]).all()
    assert chunk["filled"][0] == 20
    check = builder.check_timestamps(
        np.array([[32631, 5, -7]]), np.array([first]), str(root)
    )
    assert check["not_daily_from_first"] == []


def test_window_cache_of_a_limited_run_is_never_reused(tmp_path: Path) -> None:
    """A --limit-windows table lives at its own path and only serves the same limit."""
    path = str(tmp_path / "era5_windows.npz")
    assert builder.window_cache_path(path, 0) == path
    limited = builder.window_cache_path(path, 5)
    assert limited == str(tmp_path / "era5_windows.limit5.npz")
    keys = np.array([[32631, 5, -7], [32631, 6, -7]])
    n, d = len(keys), len(builder.FEATURE_NAMES)
    table = dict(
        status=np.array([builder.OK, builder.READ_ERROR], np.int8),
        first=np.zeros(n, np.int64),
        filled=np.zeros(n, np.int32),
        feats=np.zeros((n, d), np.float32),
        monthly=np.zeros((n, len(builder.ERA5_VARS), 12), np.float32),
    )

    def save(where: str, limit: int, names: list[str] = builder.FEATURE_NAMES) -> None:
        np.savez(
            where,
            keys=keys,
            feature_names=np.array(names),
            era5_vars=np.array(builder.ERA5_VARS),
            info=np.array(json.dumps({"limit_windows": limit})),
            **table,
        )

    assert builder.load_window_cache(path, keys, 0) is None
    save(limited, 5)
    got = builder.load_window_cache(limited, keys, 5)
    assert got is not None and got[1]["limit_windows"] == 5
    np.testing.assert_array_equal(got[0]["status"], table["status"])
    # The same table under the full build's path (e.g. an old test run) is refused.
    save(path, 5)
    with pytest.raises(SystemExit, match="limit-windows 5"):
        builder.load_window_cache(path, keys, 0)
    save(path, 0)
    assert builder.load_window_cache(path, keys, 0) is not None
    with pytest.raises(SystemExit, match="other windows"):
        builder.load_window_cache(path, keys[:1], 0)
    save(path, 0, names=[*builder.FEATURE_NAMES[:-1], "other"])
    with pytest.raises(SystemExit, match="other windows or features"):
        builder.load_window_cache(path, keys, 0)


# ------------------------------------------------------------------ the built layers

SETS = ["fr_c32", "fr_c64", "fr_c32x2"]


@pytest.mark.parametrize("name", SETS)
def test_real_row_layers(name: str) -> None:
    """Shapes, dtypes, parent build_id, validity counts and window sharing."""
    out = DATASETS / f"{name}_envctx"
    if not (out / "meta.json").exists():
        pytest.skip(f"{out} not built")
    meta = json.loads((out / "meta.json").read_text())
    parent = json.loads((DATASETS / name / "meta.json").read_text())
    assert meta["parent_build_id"] == parent["build_id"]
    assert meta["num_rows"] == parent["num_rows"]
    check_features(meta)
    check_koppen(meta)
    env = np.load(out / f"{ENVCTX}.npy", mmap_mode="r")
    valid = np.load(out / "valid.npy")
    kop = np.load(out / f"{KOPPEN}.npy", mmap_mode="r")
    kvalid = np.load(out / f"{KOPPEN}_valid.npy")
    n = parent["num_rows"]
    assert env.shape == (n, ENVCTX_DIM) and env.dtype == np.float16
    assert kop.shape == (n, 1) and kop.dtype == np.uint8
    assert valid.shape == kvalid.shape == (n,)
    assert int(valid.sum()) == meta["valid_counts"]["valid"]
    # ~91% of the windows have ERA5-Land data (the rest are over water).
    assert 0.85 < valid.mean() < 0.97
    assert 0.9 < kvalid.mean() <= 1.0
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(n, size=min(n, 20000), replace=False))
    x = np.asarray(env[rows], dtype=np.float32)
    assert np.isfinite(x).all() and np.abs(x).max() <= 5.0
    assert not x[~valid[rows]].any()
    # Valid rows: about zero mean, unit s.d. per feature.
    xv = x[valid[rows]]
    assert np.abs(xv.mean(0)).max() < 0.1
    assert np.abs(xv.std(0) - 1).max() < 0.15
    np.testing.assert_array_equal(np.asarray(kop[rows, 0]) > 0, kvalid[rows])
    # Rows of the same window share the vector.
    stats = np.load(out / "stats.npz")
    win = stats["window"][rows]
    order = np.argsort(win, kind="stable")
    same = win[order][1:] == win[order][:-1]
    if same.any():
        a, b = order[1:][same], order[:-1][same]
        np.testing.assert_array_equal(x[a], x[b])


def test_real_loader_alignment() -> None:
    """Through the lean loader: the batch's rows' vectors track the rows' latitude."""
    main = DATASETS / "fr_c32"
    out = DATASETS / "fr_c32_envctx"
    if not (out / "meta.json").exists():
        pytest.skip(f"{out} not built")
    source = CompactSourceConfig(
        compact_dir=str(main),
        training_modalities=MODALITIES,
        num_samples=20000,
        row_layers={ENVCTX: str(out), KOPPEN: str(out)},
    ).build()
    try:
        loader = LeanDataLoaderConfig(
            work_dir="/tmp/lean_test",
            global_batch_size=256,
            min_patch_size=1,
            max_patch_size=8,
            sampled_hw_p_list=[1],
            seed=3,
            masking_config=masking_config(),
            buckets=[LeanBucket(4, 4, 2, 4)],
            num_io_threads=8,
            prefetch_batches=2,
        ).build(source)
        loader.reshuffle(1)
        env = np.load(out / f"{ENVCTX}.npy", mmap_mode="r")
        latlon = np.load(main / "index" / "latlon.npy", mmap_mode="r")
        t2m = FEATURE_NAMES.index("t2m_mean")
        lat, temp = [], []
        for i, batch in enumerate(loader):
            data = batch.data
            x = data.row[ENVCTX].numpy()
            np.testing.assert_array_equal(x, env[data.rows])
            v = data.row_valid[ENVCTX].numpy()
            lat.append(np.abs(latlon[data.rows, 0])[v])
            temp.append(x[v, t2m].astype(np.float32))
            if i == 7:
                break
        r = np.corrcoef(np.concatenate(lat), np.concatenate(temp))[0, 1]
        assert r < -0.6, r
    finally:
        source.close()


def test_real_koppen_matches_the_climate() -> None:
    """Koppen classes agree with the ERA5 vector (tropical rows warm, polar rows cold)."""
    out = DATASETS / "fr_c32_envctx"
    if not (out / "meta.json").exists():
        pytest.skip(f"{out} not built")
    env = np.load(out / f"{ENVCTX}.npy", mmap_mode="r")[:200000]
    valid = np.load(out / "valid.npy")[:200000]
    kop = np.load(out / f"{KOPPEN}.npy", mmap_mode="r")[:200000, 0]
    meta = json.loads((out / "meta.json").read_text())
    stat = {f["name"]: f for f in meta["features"]}
    t2m = env[:, FEATURE_NAMES.index("t2m_mean")].astype(np.float32)
    t2m_c = t2m * stat["t2m_mean"]["std"] + stat["t2m_mean"]["mean"]
    tropical = valid & (kop >= 1) & (kop <= 3)
    polar = valid & (kop >= 29) & (kop <= 30)
    assert tropical.sum() > 1000 and polar.sum() > 100
    assert np.median(t2m_c[tropical]) > 22
    assert np.median(t2m_c[polar]) < 2
    date = dt.date.fromisoformat(meta["builder"]["date_utc"][:10])
    assert date.year >= 2026
