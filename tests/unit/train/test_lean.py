"""Tests of the lean 1-GPU training path (CPU): loader windows, GPU assembly, masking, bounds."""

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.dataset import get_valid_start_ts
from olmoearth_pretrain.data.lean_loader import (
    CompactSource,
    CompactSourceConfig,
    LeanDataLoader,
    LeanDataLoaderConfig,
)
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import MaskValue, OlmoEarthSample
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.lean.buckets import (
    BUCKET_PRESETS,
    EncodableUnit,
    LeanBucket,
    token_bounds,
)
from olmoearth_pretrain.train.lean.gpu_batch import GpuBatchAssembler, build_layouts
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec
from olmoearth_pretrain.train.masking import MaskingConfig

MT = ["sentinel2_l2a", "sentinel1", "landsat"]
MAPS = [
    "worldcover",
    "srtm",
    "openstreetmap_raster",
    "wri_canopy_height_map",
    "cdl",
    "worldcereal",
]
MODALITIES = MT + MAPS
STORAGE = {
    "sentinel2_l2a": "uint16",
    "sentinel1": "float16",
    "landsat": "uint16",
    "worldcover": "uint8",
    "srtm": "int16",
    "openstreetmap_raster": "uint8",
    "wri_canopy_height_map": "uint8",
    "cdl": "uint8",
    "worldcereal": "int8",
}
CROP = 8
ROWS = 48
ENC, TGT, DEC, MIS = (v.value for v in MaskValue)


def tokenization() -> TokenizationConfig:
    """The v1.2/v1.3 single-band-set S2 and Landsat tokenization."""
    s2 = Modality.SENTINEL2_L2A.band_order
    landsat = Modality.LANDSAT.band_order
    return TokenizationConfig(
        overrides={
            "sentinel2_l2a": ModalityTokenization(band_groups=[list(s2)]),
            "landsat": ModalityTokenization(band_groups=[list(landsat)]),
        }
    )


def masking_config() -> MaskingConfig:
    """v1.3's masking."""
    return MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode",
            "encode_ratio": 0.5,
            "decode_ratio": 0.5,
            "random_ratio": 0.5,
            "only_decode_modalities": MAPS,
        },
        tokenization_config=tokenization(),
    )


@pytest.fixture(scope="module")
def compact_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small compact crop set with varied missing data."""
    root = tmp_path_factory.mktemp("compact")
    rng = np.random.default_rng(0)
    (root / "index").mkdir()
    present = np.ones((ROWS, len(MODALITIES)), dtype=bool)
    present[:, 1:] = rng.random((ROWS, len(MODALITIES) - 1)) > 0.15
    has_mask = rng.random((ROWS, 3)) > 0.1
    masks = rng.random((ROWS, 3, 12)) > 0.3
    masks[3] = False  # a sample whose masked modalities have no data
    masks[4, :, :5] = False  # a short timeline
    masks[4, :, 9:] = False
    has_mask[5] = False  # no masks at all
    filled = np.where(has_mask[..., None], masks, True)
    timestamps = np.zeros((ROWS, 12, 3), dtype=np.int32)
    timestamps[..., 0] = 1
    timestamps[..., 1] = np.arange(12) % 12
    timestamps[..., 2] = 2020 + rng.integers(0, 3, size=(ROWS, 1))
    index = {
        "present": present,
        "timestamps": timestamps,
        "num_timestamps": np.full(ROWS, 12, dtype=np.int8),
        "has_mask": has_mask,
        "masks": masks,
        "filled": filled,
        "latlon": np.zeros((ROWS, 2), dtype=np.float32),
        "source_index": np.arange(ROWS),
        "crop_hw": np.zeros((ROWS, 2), dtype=np.int16),
        "valid": np.ones(ROWS, dtype=bool),
    }
    for name, arr in index.items():
        np.save(root / "index" / f"{name}.npy", arr)
    meta_modalities = []
    for name in MODALITIES:
        t = 12 if name in MT else 1
        c = Modality.get(name).num_bands
        dtype = np.dtype(STORAGE[name])
        arr = np.lib.format.open_memmap(
            root / f"{name}.npy", mode="w+", dtype=dtype, shape=(ROWS, CROP, CROP, t, c)
        )
        if dtype.kind == "f":
            arr[...] = rng.normal(-12, 4, size=arr.shape).astype(dtype)
        elif dtype == np.uint16:
            arr[...] = rng.integers(0, 6000, size=arr.shape)
        elif dtype == np.int16:
            arr[...] = rng.integers(-50, 3000, size=arr.shape)
        else:
            arr[...] = rng.integers(0, 2 if dtype == np.int8 else 120, size=arr.shape)
        arr.flush()
        meta_modalities.append({"name": name, "storage_dtype": dtype.name})
    meta = {
        "format_version": 1,
        "build_id": "test",
        "crop_px": CROP,
        "num_rows": ROWS,
        "modalities": meta_modalities,
        "multitemporal_modalities": MT,
    }
    (root / "meta.json").write_text(json.dumps(meta))
    return root


def make_loader(
    compact_dir: Path, buckets: list[LeanBucket], batch: int = 6
) -> LeanDataLoader:
    """A lean loader over the fixture set."""
    source = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=batch,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=buckets,
        num_io_threads=2,
        prefetch_batches=2,
    )
    loader = config.build(source)
    loader.reshuffle(1)
    return loader


def make_assembler(source: CompactSource) -> GpuBatchAssembler:
    """The assembler for the fixture modalities."""
    layouts = build_layouts(
        source.training_modalities,
        source.multitemporal,
        MAPS,
        tokenization(),
        source.unsigned16,
    )
    return GpuBatchAssembler(layouts, 0.5, 0.5, 0.5)


def reference_timeline(source: CompactSource, row: int) -> dict[str, Any]:
    """CompactCropDataset._timeline, per row (stored row index)."""
    idx = {
        k: np.load(Path(source.compact_dir) / "index" / f"{k}.npy")
        for k in ("has_mask", "masks", "timestamps")
    }
    masks = {
        m: idx["masks"][row, j] for j, m in enumerate(MT) if idx["has_mask"][row, j]
    }
    if not masks:
        first, last = 0, 12
    else:
        first, last = 12, 0
        for mask in masks.values():
            valid = np.flatnonzero(mask)
            if len(valid):
                first = min(first, int(valid[0]))
                last = max(last, int(valid[-1]))
    ts = idx["timestamps"][row, first : last + 1]
    masks = {m: v[first : last + 1] for m, v in masks.items()}
    cl = ts.shape[0]
    if cl < 12:
        ts = np.pad(ts, ((0, 12 - cl), (0, 0)), mode="edge")
    shifts = {m: (first if idx["has_mask"][row, j] else 0) for j, m in enumerate(MT)}
    return {"ts": ts, "masks": masks, "cl": cl, "shifts": shifts}


def reference_sample(
    source: CompactSource,
    row: int,
    start_h: int,
    start_w: int,
    start_t: int,
    t: int,
    px: int,
) -> dict[str, np.ndarray]:
    """CompactCropDataset.__getitem__ for a fixed window: normalized float32 arrays."""
    tl = reference_timeline(source, row)
    present = np.load(Path(source.compact_dir) / "index" / "present.npy")[row]
    filled = np.load(Path(source.compact_dir) / "index" / "filled.npy")[row]
    has_mask = np.load(Path(source.compact_dir) / "index" / "has_mask.npy")[row]
    out: dict[str, Any] = {}
    for i, name in enumerate(MODALITIES):
        arr = np.load(Path(source.compact_dir) / f"{name}.npy", mmap_mode="r")
        if not present[i]:
            out[name] = None
            continue
        crop = np.asarray(arr[row, start_h : start_h + px, start_w : start_w + px])
        if name in MT:
            j = MT.index(name)
            slots = tl["shifts"][name] + start_t + np.arange(t)
            in_range = slots < 12
            slots = np.minimum(slots, 11)
            values = crop[:, :, slots].astype(np.float32)
            if has_mask[j]:
                keep = in_range & filled[j][slots]
                values[:, :, ~keep] = MISSING_VALUE
        else:
            values = crop.astype(np.float32)
        missing = values == MISSING_VALUE
        try:
            norm = Normalizer(Strategy.COMPUTED).normalize(Modality.get(name), values)
        except Exception:
            norm = Normalizer(Strategy.PREDEFINED).normalize(Modality.get(name), values)
        out[name] = np.where(missing, values, norm).astype(np.float32)
    out["timestamps"] = tl["ts"][start_t : start_t + t]
    return out


def test_plan_follows_dataset_window_rules(compact_dir: Path) -> None:
    """Time windows start where get_valid_start_ts allows; timestamps as the dataset."""
    bucket = LeanBucket(patch_size=2, grid=2, timesteps=5)
    loader = make_loader(compact_dir, [bucket], batch=ROWS)
    source = loader.dataset
    rng = np.random.default_rng(1)
    rows = np.arange(len(source))
    for _ in range(5):
        plan = loader.plan(bucket, rows, rng)
        assert source.sample_indices is not None
        for i, r in enumerate(rows):
            stored = int(source.sample_indices[r])
            if source.no_data[r]:
                assert not plan["valid_mt"][i].any()
                continue
            tl = reference_timeline(source, stored)
            starts = get_valid_start_ts(tl["masks"], bucket.timesteps, tl["cl"])
            assert plan["start_t"][i] in starts
            start_t = plan["start_t"][i]
            np.testing.assert_array_equal(
                plan["timestamps"][i], tl["ts"][start_t : start_t + bucket.timesteps]
            )
            assert 0 <= plan["start_h"][i] <= CROP - bucket.pixels


@pytest.mark.parametrize(
    "bucket", [LeanBucket(2, 3, 5, 1), LeanBucket(1, 8, 12, 1), LeanBucket(4, 2, 3, 2)]
)
def test_gpu_assembly_matches_dataset(compact_dir: Path, bucket: LeanBucket) -> None:
    """Cropped, time-gathered, normalized data equal CompactCropDataset's arrays."""
    loader = make_loader(compact_dir, [bucket])
    loader.batches_processed = 0
    batch = next(iter(loader))
    data = batch.data
    source = loader.dataset
    assembler = make_assembler(source)
    sample = assembler(
        data.raw,
        data.col0,
        data.slots,
        data.valid_mt,
        data.present,
        data.timestamps,
        patch_size=bucket.patch_size,
        grid=bucket.grid,
    )
    rng = loader.step_rng(0)
    rng.choice(1, p=[1.0])  # the bucket draw
    assert loader._perm is not None
    plan = loader.plan(bucket, loader._perm[: loader.global_batch_size], rng)
    for i in range(data.batch_size):
        ref = reference_sample(
            source,
            int(data.rows[i]),
            int(plan["start_h"][i]),
            int(plan["start_w"][i]),
            int(plan["start_t"][i]),
            bucket.timesteps,
            bucket.pixels,
        )
        np.testing.assert_array_equal(sample.timestamps[i].numpy(), ref["timestamps"])
        for name in MODALITIES:
            got = getattr(sample, name)[i].numpy()
            if ref[name] is None:
                assert (got == MISSING_VALUE).all(), name
            else:
                np.testing.assert_allclose(
                    got, ref[name], rtol=1e-5, atol=1e-5, err_msg=name
                )


def random_validity(
    batch: int, t: int, rng: np.random.Generator, full: bool = False
) -> dict[str, torch.Tensor]:
    """Per-(sample, modality, timestep) validity with varied missingness."""
    valid = {}
    for name in MT:
        v = rng.random((batch, t)) > (0.0 if full else 0.3)
        absent = rng.random(batch) < (0.0 if full else 0.15)
        v[absent] = False
        valid[name] = torch.from_numpy(v)
    for name in MAPS:
        v = rng.random((batch, 1)) > (0.0 if full else 0.3)
        valid[name] = torch.from_numpy(v)
    return valid


def cpu_strategy_masks(
    valid: dict[str, torch.Tensor], grid: int, t: int, patch_size: int = 1
) -> dict[str, torch.Tensor]:
    """The v1.3 CPU strategy's token masks for samples with this validity."""
    strategy = masking_config().build()
    batch = next(iter(valid.values())).shape[0]
    px = grid * patch_size
    fields: dict[str, Any] = {
        "timestamps": torch.zeros((batch, t, 3), dtype=torch.int32)
    }
    for name in MODALITIES:
        tm = t if name in MT else 1
        c = Modality.get(name).num_bands
        x = torch.ones((batch, px, px, tm, c))
        v = valid[name]
        x[~v[:, None, None, :, None].expand_as(x)] = MISSING_VALUE
        fields[name] = x
    masked = strategy.apply_mask(OlmoEarthSample(**fields), patch_size=patch_size)
    return {
        name: getattr(masked, f"{name}_mask")[:, ::patch_size, ::patch_size]
        for name in MODALITIES
    }


def unit_roles(masks: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """[B] 1 = encode role, 2 = decode role, 0 = no valid token."""
    m = masks[name].flatten(1)
    has_enc = (m == ENC).any(1)
    has_dec = (m == DEC).any(1)
    valid = (m != MIS).sum(1)
    role = torch.zeros(m.shape[0], dtype=torch.long)
    role[has_enc & (valid > 1)] = 1
    role[has_dec] = 2
    return role


@pytest.mark.parametrize("grid,t", [(3, 6), (1, 4), (2, 1)])
def test_token_masks_follow_strategy_rules(grid: int, t: int) -> None:
    """Per-sample counts: roles, int(N/2) random fills, whole timesteps, maps decoded."""
    rng = np.random.default_rng(grid * 10 + t)
    batch = 400
    valid = random_validity(batch, t, rng)
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    masks = GpuBatchAssembler(layouts, 0.5, 0.5, 0.5).token_masks(valid, grid, t)
    cells = grid * grid
    for name in MAPS:
        expected = torch.where(valid[name], DEC, MIS)[:, None, None, :, None]
        assert torch.equal(masks[name], expected.expand_as(masks[name]).to(torch.uint8))
    n_present = sum((valid[n].any(1)).long() for n in MT)
    roles = torch.stack([unit_roles(masks, n) for n in MT], 1)
    single = torch.stack([valid[n].sum(1) * cells == 1 for n in MT], 1)
    encode_units = (
        (roles == 1) | ((roles == 0) & single & (n_present[:, None] > 0))
    ).sum(1)
    expected_enc = torch.tensor([math.ceil(n * 0.5) for n in n_present.tolist()])
    # Single-token units encode their token whatever their role, so a decode-role
    # single unit can look like an encode unit; allow that.
    assert ((encode_units >= expected_enc) & (encode_units <= n_present)).all()
    for name in MT:
        m = masks[name].flatten(1)
        n_valid = valid[name].sum(1) * cells
        assert torch.equal((m == MIS).sum(1), (~valid[name]).sum(1) * cells)
        n_enc = (m == ENC).sum(1)
        n_dec = (m == DEC).sum(1)
        for b in range(batch):
            n = int(n_valid[b])
            if n == 0:
                continue
            if n == 1:
                # Random fill encodes a lone token whatever the role; time masking
                # gives it its role.
                assert n_enc[b] + n_dec[b] == 1
                continue
            per_t = masks[name][b].reshape(cells, t)  # [cells, T]
            whole_timesteps = all(len(set(per_t[:, j].tolist())) == 1 for j in range(t))
            if n_enc[b] > 0:
                assert n_dec[b] == 0
                assert n_enc[b] == n // 2 or (whole_timesteps and n_enc[b] % cells == 0)
            else:
                assert n_dec[b] == n // 2 or (whole_timesteps and n_dec[b] % cells == 0)
    # Static bounds hold.
    bucket = LeanBucket(patch_size=1, grid=grid, timesteps=t)
    bounds = token_bounds(
        bucket,
        [EncodableUnit(n, 0, True) for n in MT],
        {n: (1, 1) for n in MAPS},
        0.5,
        0.5,
        pad_multiple=1,
    )
    enc_total = sum((masks[n] == ENC).flatten(1).sum(1) for n in MODALITIES)
    dec_total = sum((masks[n] == DEC).flatten(1).sum(1) for n in MODALITIES)
    assert int(enc_total.max()) <= bounds.encoder
    assert int(dec_total.max()) <= bounds.decoder
    for name in MODALITIES:
        assert (
            int((masks[name] == DEC).flatten(1).sum(1).max())
            <= bounds.decoded_per_modality[name]
        )


def test_token_mask_statistics_match_cpu_strategy() -> None:
    """Mean encoder/decoder tokens and time-vs-random use match the v1.3 strategy."""
    grid, t, batch = 2, 6, 3000
    rng = np.random.default_rng(5)
    valid = random_validity(batch, t, rng)
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    torch.manual_seed(0)
    gpu = GpuBatchAssembler(layouts, 0.5, 0.5, 0.5).token_masks(valid, grid, t)
    np.random.seed(0)
    torch.manual_seed(0)
    cpu = cpu_strategy_masks(valid, grid, t)

    def stats(masks: dict[str, torch.Tensor]) -> dict[str, float]:
        out = {}
        for n in MODALITIES:
            m = masks[n].flatten(1)
            out[f"{n}/enc"] = float((m == ENC).sum(1).float().mean())
            out[f"{n}/dec"] = float((m == DEC).sum(1).float().mean())
        whole = []
        for n in MT:
            m = masks[n].reshape(batch, grid * grid, t)
            enc_t = (m == ENC).any(1).sum(1)
            enc = (m == ENC).sum((1, 2))
            whole.append(((enc > 0) & (enc == enc_t * grid * grid)).float().mean())
        out["whole_timestep_enc"] = float(torch.stack(whole).mean())
        return out

    g, c = stats(gpu), stats(cpu)
    for key in g:
        assert g[key] == pytest.approx(c[key], rel=0.08, abs=0.15), key


def test_token_bounds_are_tight_on_full_data() -> None:
    """With every token present the encoder bound is reached (even T)."""
    grid, t = 3, 4
    valid = random_validity(64, t, np.random.default_rng(0), full=True)
    layouts = build_layouts(MODALITIES, MT, MAPS, tokenization(), [])
    masks = GpuBatchAssembler(layouts, 0.5, 0.5, 0.5).token_masks(valid, grid, t)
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
    assert (enc == bounds.encoder).all()
    assert (dec == bounds.decoder).all()


def test_presets_validate() -> None:
    """Every preset bucket fits 32 px crops and the model's patch sizes."""
    for buckets in BUCKET_PRESETS.values():
        for bucket in buckets:
            bucket.validate(crop_px=32, max_patch_size=8)


def test_loss_truncation_is_exact() -> None:
    """Scoring only the decode bound gives the same patch discrimination loss."""
    from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks

    torch.manual_seed(0)
    b, h, w, t, d = 4, 3, 3, 4, 16
    loss = ModalityPatchDiscriminationMaskedNegativesVec(
        tau=0.1,
        same_target_threshold=0.999,
        mask_negatives_for_modalities=["worldcover"],
    )
    fields: dict[str, Any] = {}
    targets: dict[str, Any] = {}
    bound = {}
    for name, tm in (("sentinel2_l2a", t), ("sentinel1", t), ("worldcover", 1)):
        mask = torch.full((b, h, w, tm, 1), TGT, dtype=torch.uint8)
        flat = mask.view(b, -1)
        n_dec = h * w * tm // 2
        for i in range(b):
            flat[i, torch.randperm(flat.shape[1])[: n_dec - i]] = DEC
        fields[name] = torch.randn(b, h, w, tm, 1, d)
        fields[f"{name}_mask"] = mask
        targets[name] = torch.randn(b, h, w, tm, 1, d)
        targets[f"{name}_mask"] = mask
        bound[name] = n_dec
    targets["worldcover"][0, 0, 0] = targets["worldcover"][
        0, 0, 1
    ]  # a same-target pair
    pred = TokensAndMasks(**fields)
    tgt = TokensAndMasks(**targets)
    full = loss.compute(pred, tgt)
    truncated = loss.compute(pred, tgt, max_decoded_tokens=bound)
    torch.testing.assert_close(truncated, full, rtol=1e-5, atol=1e-6)


def test_loader_resumes_at_the_same_batch(compact_dir: Path) -> None:
    """state_dict/load_state_dict reproduce the next batch (bucket and rows)."""
    buckets = [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 6, 1, weight=2.0)]
    loader = make_loader(compact_dir, buckets)
    it = iter(loader)
    next(it)
    state = loader.state_dict()
    expected = next(it)
    it.close()
    resumed = make_loader(compact_dir, buckets)
    resumed.load_state_dict(state)
    resumed.reshuffle(state["epoch"])
    got = next(iter(resumed))
    assert got.data.bucket_index == expected.data.bucket_index
    np.testing.assert_array_equal(got.data.rows, expected.data.rows)
    for key, value in expected.data.tensors().items():
        assert torch.equal(got.data.tensors()[key], value), key


@pytest.fixture
def restore_matmul_precision() -> Any:
    """Undo the float32 matmul precision the recipe imports set (it leaks into other tests)."""
    precision = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize("bucket", [LeanBucket(2, 2, 4, 1), LeanBucket(4, 2, 3, 4)])
def test_lean_train_module_steps_on_cpu(
    compact_dir: Path, bucket: LeanBucket, restore_matmul_precision: None
) -> None:
    """Two eager lean steps of a small v1.3 model: finite loss, persistent gradients."""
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
        cast_linear_weights_once=False,
        compile_model=False,
        autocast_precision=None,
    )
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    loader = make_loader(compact_dir, [bucket], batch=3)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    batches = iter(loader)
    grads = None
    for _ in range(2):
        out = module.run_lean_step(next(batches))
        assert torch.isfinite(out).all()
        assert module._grad_params is not None
        if grads is None:
            grads = [p.grad for p in module._grad_params]
        else:
            assert all(
                a is b for a, b in zip(grads, (p.grad for p in module._grad_params))
            )
        module.optim_step()
    names = module._states[0].metric_names
    assert names[0].startswith("train/")
    assert any(n.startswith("supervision/") for n in names)
    assert any(n.startswith("student/") for n in names)
    if bucket.query_patch_size < bucket.patch_size:
        assert "subpatch_offset_loss" in names
    # Checkpoints carry exactly the model's state.
    assert set(module.model.state_dict()) == set(model.state_dict())


def test_static_bounds_and_truncated_loss_match_dynamic_lengths(
    compact_dir: Path, restore_matmul_precision: None
) -> None:
    """Same batch, same seed: the lean forward's loss equals today's dynamic-length loss."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.data.collate import count_seq_lengths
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
    bucket = LeanBucket(2, 3, 5, 1)
    loader = make_loader(compact_dir, [bucket], batch=4)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    data = next(iter(loader)).data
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
    )
    modalities = set(sample.modalities)
    seq = count_seq_lengths(sample, bucket.patch_size, modalities).amax(0).tolist()
    bounds = module.bounds_for(bucket)
    assert seq[0] <= bounds.encoder and seq[1] <= bounds.decoder
    module.model.train()
    torch.manual_seed(1)
    loss_dynamic = module.model_forward(
        sample,
        bucket.patch_size,
        module.token_exit_cfg,
        location_query_patch_size=bucket.query_patch_size,
        max_length_of_unmasked_tokens=seq[0],
        max_length_of_decoded_tokens=seq[1],
    )[0]
    torch.manual_seed(1)
    module._active_bounds = bounds
    loss_static = module.model_forward(
        sample,
        bucket.patch_size,
        module.token_exit_cfg,
        location_query_patch_size=bucket.query_patch_size,
        max_length_of_unmasked_tokens=bounds.encoder,
        max_length_of_decoded_tokens=bounds.decoder,
    )[0]
    module._active_bounds = None
    torch.testing.assert_close(loss_static, loss_dynamic, rtol=1e-4, atol=1e-5)


def test_loader_state_dict_before_reshuffle(compact_dir: Path) -> None:
    """The Trainer checkpoints step 0 before the first reshuffle."""
    source = CompactSourceConfig(
        compact_dir=str(compact_dir), training_modalities=MODALITIES
    ).build()
    config = LeanDataLoaderConfig(
        work_dir="/tmp/lean_test",
        global_batch_size=4,
        min_patch_size=1,
        max_patch_size=8,
        sampled_hw_p_list=[1],
        seed=3,
        masking_config=masking_config(),
        buckets=[LeanBucket(2, 2, 4, 1)],
    )
    loader = config.build(source)
    state = loader.state_dict()
    assert state["epoch"] is None and state["batches_processed"] == 0


def test_lean_train_module_steps_with_muon_and_ema(
    compact_dir: Path, restore_matmul_precision: None
) -> None:
    """Muon + fused AdamW and the weight EMA on the lean step's persistent gradients."""
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe")
    )
    from types import SimpleNamespace

    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.train.muon import MuonAdamW, MuonAdamWConfig
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )
    from olmoearth_pretrain.train.weight_ema import WeightEMACallback

    common = lean_bench.common_components("lean_muon_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(
        cast_linear_weights_once=False,
        compile_model=False,
        autocast_precision=None,
        optim_config=MuonAdamWConfig.from_adamw(fields["optim_config"]),
    )
    assert fields["optim_config"].fused
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    loader = make_loader(compact_dir, [LeanBucket(2, 2, 4, 1)], batch=3)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=False).build(
        model, device=torch.device("cpu")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    optim = module.optimizer
    assert isinstance(optim, MuonAdamW)
    muon_params = optim.param_groups[1]["params"]
    ema = WeightEMACallback(decay=0.5)
    ema.trainer = SimpleNamespace(  # type: ignore[assignment]
        train_module=module,
        global_step=0,
        callbacks={},
        record_metric=lambda *a, **k: None,
    )
    ema.pre_train()
    start = [p.detach().clone() for p in muon_params]
    batches = iter(loader)
    grads = None
    for step in range(1, 4):
        out = module.run_lean_step(next(batches))
        assert torch.isfinite(out).all()
        assert module._grad_params is not None
        if grads is None:
            grads = [p.grad for p in module._grad_params]
        else:
            # The optimizer step never replaces the persistent gradient buffers.
            assert all(
                a is b for a, b in zip(grads, (p.grad for p in module._grad_params))
            )
        module.optim_step()
        ema.trainer.global_step = step  # type: ignore[attr-defined]
        ema.post_train_batch()
    trained = [p for p in muon_params if p.grad is not None]
    assert trained and all("momentum_buffer" in optim.state[p] for p in trained)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert any(not torch.equal(p, s) for p, s in zip(muon_params, start))
    assert ema.num_updates == 3
    ema.post_train()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, ema.ema[name])
