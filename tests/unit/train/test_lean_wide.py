"""Tests of lean buckets that read a second compact set of larger crops (CPU)."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE
from olmoearth_pretrain.data.lean_loader import (
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.train.lean.buckets import (
    BUCKET_PRESETS,
    WIDE_SOURCE,
    LeanBucket,
    cap_location_queries,
)
from tests.unit.train.test_lean import (  # noqa: F401  (compact_dir is a fixture)
    CROP,
    MODALITIES,
    compact_dir,
    make_assembler,
    masking_config,
    reference_sample,
    write_compact_set,
)

WIDE_CROP = 16
WIDE_ROWS = 40
# Main-set buckets (<= 8 px) and buckets over the main set's crop, from the wide set.
MAIN = LeanBucket(2, 2, 4, 1)
WIDE = LeanBucket(4, 4, 3, 2, batch_fraction=0.5, source=WIDE_SOURCE)
WIDE_PS8 = LeanBucket(8, 2, 5, 8, batch_size=3, source=WIDE_SOURCE)


@pytest.fixture(scope="module")
def wide_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A compact set of 16 px crops (twice the main fixture's), other rows and data."""
    return write_compact_set(
        tmp_path_factory.mktemp("compact_wide"), crop=WIDE_CROP, rows=WIDE_ROWS, seed=5
    )


def make_loader(
    compact_dir: Path,  # noqa: F811
    buckets: list[LeanBucket],
    wide_dir: Path | None = None,
    batch: int = 4,
    seed: int = 3,
    wide_rows: int | None = None,
    wide_in_memory: bool = False,
) -> LeanDataLoader:
    """A lean loader over the main fixture set, optionally with the wide set."""
    source = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    extra = (
        {
            WIDE_SOURCE: CompactSourceConfig(
                compact_dir=str(wide_dir),
                training_modalities=MODALITIES,
                num_samples=wide_rows,
                in_memory=wide_in_memory,
            )
        }
        if wide_dir is not None
        else None
    )
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=seed,
        masking_config=masking_config(),
        buckets=buckets,
        num_io_threads=2,
        prefetch_batches=2,
        extra_sources=extra,
    )
    loader = config.build(source)
    loader.reshuffle(1)
    return loader


def batch_of(loader: LeanDataLoader, index: int, skip: int = 0) -> Any:
    """The ``skip``-th batch (and its step) the loader draws for bucket ``index``."""
    for step in range(loader.total_batches):
        batch = loader._make_batch(step)
        if batch.data.bucket_index == index:
            if skip == 0:
                return step, batch
            skip -= 1
    raise AssertionError(f"bucket {index} never drawn")


# ------------------------------------------------------------------ buckets


def test_batch_fraction_and_names() -> None:
    """batch_fraction resolves against the global batch; names show size and source."""
    assert WIDE.resolved_batch_size(4) == 2
    assert WIDE.resolved_batch_size(256) == 128
    assert LeanBucket(4, 16, 2, 4, batch_fraction=0.375).resolved_batch_size(256) == 96
    assert LeanBucket(4, 16, 2, 4, batch_fraction=0.01).resolved_batch_size(8) == 1
    assert str(WIDE) == "ps4_g4_t3_q2_f0.5@wide"
    assert str(WIDE_PS8) == "ps8_g2_t5_q8_b3@wide"
    assert str(MAIN) == "ps2_g2_t4_q1"
    with pytest.raises(ValueError, match="not both"):
        LeanBucket(4, 4, 3, 2, batch_size=2, batch_fraction=0.5).validate()
    for fraction in (0.0, 1.5):
        with pytest.raises(ValueError, match="batch_fraction"):
            LeanBucket(4, 4, 3, 2, batch_fraction=fraction).validate()


def test_query_cap_keeps_sources_apart() -> None:
    """cap_location_queries merges equal shapes only from the same source."""
    buckets = [
        LeanBucket(4, 4, 12, 1, weight=1.0),
        LeanBucket(4, 4, 12, 4, weight=1.0),
        LeanBucket(4, 4, 12, 1, weight=0.5, source=WIDE_SOURCE),
        LeanBucket(4, 4, 12, 4, weight=0.25, source=WIDE_SOURCE),
    ]
    capped = cap_location_queries(buckets, 16)
    assert [(str(b), b.weight) for b in capped] == [
        ("ps4_g4_t12_q4", 2.0),
        ("ps4_g4_t12_q4@wide", 0.75),
    ]


def test_v13_like_wide_preset() -> None:
    """v13_like plus ~12% of steps at 48-64 px from the wide set, ps4 and ps8."""
    base, wide = BUCKET_PRESETS["v13_like"], BUCKET_PRESETS["v13_like_wide"]
    assert [str(b) for b in wide[: len(base)]] == [str(b) for b in base]
    assert all(b.source is None for b in wide[: len(base)])
    extra = wide[len(base) :]
    assert all(b.source == WIDE_SOURCE for b in extra)
    assert {b.pixels for b in extra} == {48, 64}
    assert {b.patch_size for b in extra} == {4, 8}
    assert {(b.patch_size, b.grid) for b in extra} == {(4, 16), (4, 12), (8, 8)}
    share = sum(b.weight for b in extra) / sum(b.weight for b in wide)
    assert 0.10 <= share <= 0.15
    for bucket in extra:
        bucket.validate(crop_px=64, max_patch_size=8)
        assert bucket.pixels > 32  # needs the wide set
        # Fewer samples per step, at most 512 location queries per sample except q2.
        assert bucket.batch_fraction is not None and bucket.batch_fraction <= 0.5
        assert bucket.num_location_queries <= 1024
        assert bucket.grid**2 * bucket.timesteps <= 576  # ~v1.3's token budget
    assert wide[0] is not base[0]


# ------------------------------------------------------------------ loader


def test_default_loader_has_no_extra_source(compact_dir: Path) -> None:  # noqa: F811
    """Without extra sources: unchanged rows, no extra state, wide buckets refused."""
    loader = make_loader(compact_dir, [MAIN])
    assert loader.extra_sources == {}
    assert "extra_source_fingerprints" not in loader.state_dict()
    assert loader._perm is not None
    stored = loader.dataset.sample_indices
    assert stored is not None
    for step in range(5):
        np.testing.assert_array_equal(
            loader._make_batch(step).data.rows,
            stored[loader._perm[step * 4 : (step + 1) * 4]],
        )
    with pytest.raises(ValueError, match="FR_LEAN_COMPACT_DIR_WIDE"):
        make_loader(compact_dir, [MAIN, WIDE])
    # A bucket over the main set's crop must name a source with larger crops.
    with pytest.raises(ValueError, match=f"the crops are {CROP} px"):
        make_loader(compact_dir, [MAIN, LeanBucket(4, 4, 3, 2)])


def test_unused_extra_source_changes_nothing(
    compact_dir: Path,  # noqa: F811
    wide_dir: Path,
) -> None:
    """A loader with the wide set but only main buckets gives identical batches."""
    buckets = [MAIN, LeanBucket(1, 4, 6, 1, weight=2.0)]
    plain = make_loader(compact_dir, buckets)
    extended = make_loader(compact_dir, buckets, wide_dir)
    for step in range(6):
        x, y = plain._make_batch(step), extended._make_batch(step)
        assert x.data.bucket_index == y.data.bucket_index
        np.testing.assert_array_equal(x.data.rows, y.data.rows)
        for key, value in x.data.tensors().items():
            assert torch.equal(value, y.data.tensors()[key]), key


def test_mixed_sources_rows_shapes_and_windows(
    compact_dir: Path,  # noqa: F811
    wide_dir: Path,
) -> None:
    """Main steps read the main slot; wide steps the wide permutation, at 16 px."""
    loader = make_loader(compact_dir, [MAIN, WIDE, WIDE_PS8], wide_dir)
    wide_src = loader.extra_sources[WIDE_SOURCE]
    assert wide_src.crop_px == WIDE_CROP and len(wide_src) == WIDE_ROWS
    assert loader._perm is not None
    main_stored = loader.dataset.sample_indices
    wide_stored = wide_src.sample_indices
    assert main_stored is not None and wide_stored is not None
    perm = loader._extra_perms[WIDE_SOURCE]
    assert sorted(perm) == list(range(WIDE_ROWS))
    seen = set()
    for step in range(loader.total_batches):
        batch = loader._make_batch(step)
        bucket = loader.buckets[batch.data.bucket_index]
        seen.add(batch.data.bucket_index)
        size = bucket.resolved_batch_size(4)
        assert batch.data.batch_size == size
        if bucket.source is None:
            want = main_stored[loader._perm[step * 4 : step * 4 + size]]
            width = CROP
        else:
            want = wide_stored[perm[(step * 4 + np.arange(size)) % WIDE_ROWS]]
            width = WIDE_CROP
        np.testing.assert_array_equal(batch.data.rows, want)
        assert len(set(batch.data.rows.tolist())) == size
        for name, raw in batch.data.raw.items():
            assert raw.shape[:3] == (size, bucket.pixels, width), name
        assert int(batch.data.col0.max()) <= width - bucket.pixels
    assert seen == {0, 1, 2}
    # Mock batches (graph warm-up templates) have the same shapes.
    for index, bucket in enumerate(loader.buckets):
        mock = loader.get_mock_batch(index).data
        real = batch_of(loader, index)[1].data
        for key, value in real.tensors().items():
            assert mock.tensors()[key].shape == value.shape, (str(bucket), key)
            assert mock.tensors()[key].dtype == value.dtype, (str(bucket), key)


def test_wide_rows_depend_on_seed_epoch_and_step(
    compact_dir: Path,  # noqa: F811
    wide_dir: Path,
) -> None:
    """Wide rows are a per-epoch permutation; the same seed and epoch repeat them."""
    a = make_loader(compact_dir, [MAIN, WIDE], wide_dir)
    b = make_loader(compact_dir, [MAIN, WIDE], wide_dir)
    np.testing.assert_array_equal(a.step_rows(WIDE, 3), b.step_rows(WIDE, 3))
    first = a.step_rows(WIDE, 3).copy()
    a.reshuffle(2)
    assert not np.array_equal(a.step_rows(WIDE, 3), first)
    other = make_loader(compact_dir, [MAIN, WIDE], wide_dir, seed=4)
    assert not np.array_equal(other.step_rows(WIDE, 3), first)
    # Consecutive steps take consecutive, disjoint windows of the permutation.
    rows = np.concatenate(
        [b.step_rows(LeanBucket(4, 4, 3, 2, source="wide"), s) for s in range(10)]
    )
    np.testing.assert_array_equal(
        rows, b._extra_perms[WIDE_SOURCE][np.arange(40) % WIDE_ROWS]
    )


def test_wide_gpu_assembly_matches_dataset(
    compact_dir: Path,  # noqa: F811
    wide_dir: Path,
) -> None:
    """A wide batch assembles to CompactCropDataset's arrays of the wide set's rows."""
    loader = make_loader(compact_dir, [MAIN, WIDE], wide_dir)
    step, batch = batch_of(loader, 1)
    data = batch.data
    wide_src = loader.extra_sources[WIDE_SOURCE]
    assembler = make_assembler(loader.dataset)
    sample = assembler(
        data.raw,
        data.col0,
        data.slots,
        data.valid_mt,
        data.present,
        data.timestamps,
        patch_size=WIDE.patch_size,
        grid=WIDE.grid,
    )
    rng = loader.step_rng(step)
    rng.choice(2, p=loader.bucket_probs)  # the bucket draw
    plan = loader.plan(WIDE, loader.step_rows(WIDE, step), rng)
    for i in range(data.batch_size):
        ref = reference_sample(
            wide_src,
            int(data.rows[i]),
            int(plan["start_h"][i]),
            int(plan["start_w"][i]),
            int(plan["start_t"][i]),
            WIDE.timesteps,
            WIDE.pixels,
        )
        np.testing.assert_array_equal(sample.timestamps[i].numpy(), ref["timestamps"])
        for name in MODALITIES:
            got = getattr(sample, name)[i].numpy()
            assert got.shape[:2] == (WIDE.pixels, WIDE.pixels)
            if ref[name] is None:
                assert (got == MISSING_VALUE).all(), name
            else:
                np.testing.assert_allclose(
                    got, ref[name], rtol=1e-5, atol=1e-5, err_msg=name
                )


def test_wide_rows_in_ram_match_pread(
    compact_dir: Path,  # noqa: F811
    wide_dir: Path,
) -> None:
    """A RAM prefix of the wide set gives the batches pread gives on those rows."""
    pread = make_loader(compact_dir, [MAIN, WIDE], wide_dir, wide_rows=20)
    ram = make_loader(
        compact_dir, [MAIN, WIDE], wide_dir, wide_rows=20, wide_in_memory=True
    )
    assert len(ram.extra_sources[WIDE_SOURCE]) <= 20
    for step in range(8):
        x, y = pread._make_batch(step), ram._make_batch(step)
        np.testing.assert_array_equal(x.data.rows, y.data.rows)
        for key, value in x.data.tensors().items():
            assert torch.equal(value, y.data.tensors()[key]), key


def test_resume_and_state_dict_with_wide_source(
    compact_dir: Path,  # noqa: F811
    wide_dir: Path,
) -> None:
    """state_dict records the wide set; a resumed loader repeats the next batches."""
    buckets = [MAIN, WIDE]
    loader = make_loader(compact_dir, buckets, wide_dir)
    state = loader.state_dict()
    assert set(state["extra_source_fingerprints"]) == {WIDE_SOURCE}
    it = iter(loader)
    for _ in range(3):
        next(it)
    state = loader.state_dict()
    expected = [next(it) for _ in range(4)]
    it.close()
    resumed = make_loader(compact_dir, buckets, wide_dir)
    resumed.load_state_dict(state)
    resumed.reshuffle(state["epoch"])
    it = iter(resumed)
    for want in expected:
        got = next(it)
        assert got.data.bucket_index == want.data.bucket_index
        np.testing.assert_array_equal(got.data.rows, want.data.rows)
    it.close()


def test_incompatible_extra_source_is_refused(
    compact_dir: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    """An extra set must store the main set's modalities in the same dtypes."""
    other = write_compact_set(tmp_path / "other", crop=WIDE_CROP, rows=WIDE_ROWS)
    meta = json.loads((other / "meta.json").read_text())
    for entry in meta["modalities"]:
        if entry["name"] == "sentinel1":
            entry["storage_dtype"] = "float32"
    (other / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="stores sentinel1"):
        make_loader(compact_dir, [MAIN, WIDE], other)
    with pytest.raises(ValueError, match="takes 3 rows"):
        make_loader(
            compact_dir,
            [MAIN, WIDE_PS8],
            write_compact_set(tmp_path / "tiny", crop=WIDE_CROP, rows=8),
            wide_rows=2,
        )


# ------------------------------------------------------------------ module, recipes


@pytest.fixture
def restore_matmul_precision() -> Any:
    """Undo the float32 matmul precision the recipe imports set."""
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


def test_train_module_steps_main_and_wide_buckets(
    compact_dir: Path,  # noqa: F811
    wide_dir: Path,
    restore_matmul_precision: None,
) -> None:
    """Eager CPU steps alternate main and wide buckets on shared gradient buffers."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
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
    loader = make_loader(compact_dir, [MAIN, WIDE, WIDE_PS8], wide_dir)
    module = LeanLatentMIMTrainModuleConfig(
        **fields, cuda_graphs=False, skip_unused_tokens=True, supervision_direct=True
    ).build(model, device=torch.device("cpu"))
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    grads = None
    for index in (0, 1, 2, 0, 1):
        out = module.run_lean_step(batch_of(loader, index)[1])
        assert torch.isfinite(out).all()
        assert module._grad_params is not None
        current = [p.grad for p in module._grad_params]
        if grads is None:
            grads = current
        assert all(a is b for a, b in zip(grads, current))
        module.optim_step()
    assert module._states[1].inputs["raw/sentinel2_l2a"].shape[:3] == (
        2,
        WIDE.pixels,
        WIDE_CROP,
    )
    assert module._states[0].inputs["raw/sentinel2_l2a"].shape[:3] == (4, 4, CROP)
    # Through train_batch, with extra sources each step records its bucket.
    recorded: dict[str, float] = {}

    def record(name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        recorded[name] = float(value)

    module._trainer.record_metric = record  # type: ignore[union-attr]
    module.train_batch(batch_of(loader, 1)[1])
    assert {k: v for k, v in recorded.items() if k.startswith("lean/")} == {
        "lean/patch_size": 4.0,
        "lean/timesteps": 3.0,
        "lean/batch_size": 2.0,
        "lean/pixels": 16.0,
        "lean/query_patch_size": 2.0,
        "lean/extra_source": 1.0,
    }


def test_recipe_attaches_the_wide_set_only_for_wide_presets(
    monkeypatch: pytest.MonkeyPatch, restore_matmul_precision: None
) -> None:
    """lean_common: FR_LEAN_BUCKETS=v13_like_wide adds the wide set; others do not."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    for var in ("FR_LEAN_BUCKETS", "FR_LEAN_WIDE_RAM_ROWS", "FR_LEAN_MAX_QUERIES"):
        monkeypatch.delenv(var, raising=False)
    assert lc.build_dataloader_config(common, 256).extra_sources is None
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_eval")
    assert lc.build_dataloader_config(common, 256).extra_sources is None
    monkeypatch.setenv("FR_LEAN_BUCKETS", "v13_like_wide")
    config = lc.build_dataloader_config(common, 256)
    assert config.extra_sources is not None
    wide = config.extra_sources[WIDE_SOURCE]
    assert wide.compact_dir == lc.COMPACT_DIR_WIDE
    assert wide.training_modalities == common.training_modalities
    assert wide.num_samples is None and not wide.in_memory
    sizes = {
        str(b): b.resolved_batch_size(256)
        for b in config.resolved_buckets()
        if b.source == WIDE_SOURCE
    }
    assert sizes == {
        "ps4_g16_t2_q4_f0.25@wide": 64,
        "ps4_g16_t2_q2_f0.25@wide": 64,
        "ps4_g12_t4_q4_f0.375@wide": 96,
        "ps8_g8_t8_q4_f0.375@wide": 96,
        "ps8_g8_t8_q8_f0.5@wide": 128,
    }
    monkeypatch.setenv("FR_LEAN_WIDE_RAM_ROWS", "5000")
    extra = lc.build_dataloader_config(common, 256).extra_sources
    assert extra is not None
    wide = extra[WIDE_SOURCE]
    assert wide.num_samples == 5000 and wide.in_memory
    # The query cap keeps the wide buckets on the wide set.
    monkeypatch.setenv("FR_LEAN_MAX_QUERIES", "256")
    capped = lc.build_dataloader_config(common, 256).resolved_buckets()
    assert {str(b) for b in capped if b.source == WIDE_SOURCE} == {
        "ps4_g16_t2_q4_f0.25@wide",
        "ps4_g12_t4_q4_f0.375@wide",
        "ps8_g8_t8_q4_f0.375@wide",
        "ps8_g8_t8_q8_f0.5@wide",
    }
    # Config round trip (the trainer saves the experiment config).
    assert config.as_config_dict()["extra_sources"][WIDE_SOURCE]["compact_dir"] == (
        lc.COMPACT_DIR_WIDE
    )
