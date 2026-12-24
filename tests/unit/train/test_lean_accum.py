"""Gradient accumulation on the lean path (CPU, eager): ``grad_accum_steps`` / FR_LEAN_ACCUM."""

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmoearth_pretrain.data.lean_loader import (
    CompactSourceConfig,
    LeanBatch,
    LeanDataLoader,
    LeanDataLoaderConfig,
    LeanRawBatch,
)
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import (  # noqa: F401  (fixtures)
    MODALITIES,
    compact_dir,
    make_assembler,
    masking_config,
    restore_matmul_precision,
    write_compact_set,
)

FAST_RECIPE = Path(__file__).resolve().parents[3] / "scripts" / "fast_recipe"
WORLDCOVER_CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]


def accum_loader(
    root: Path, buckets: list[LeanBucket], batch: int, accum: int
) -> LeanDataLoader:
    """A lean loader over a fixture set: ``batch`` samples per step in ``accum`` parts."""
    source = CompactSourceConfig(
        compact_dir=str(root), training_modalities=MODALITIES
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
        grad_accum_steps=accum,
    )
    loader = config.build(source)
    loader.reshuffle(1)
    return loader


@pytest.fixture(scope="module")
def full_compact_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fixture set with every modality and timestep present, valid WorldCover codes."""
    root = write_compact_set(tmp_path_factory.mktemp("compact_full"))
    index = root / "index"
    for name, value in (("present", True), ("has_mask", False), ("filled", True)):
        arr = np.load(index / f"{name}.npy")
        np.save(index / f"{name}.npy", np.full_like(arr, value))
    worldcover = np.load(root / "worldcover.npy", mmap_mode="r+")
    rng = np.random.default_rng(1)
    worldcover[...] = rng.choice(WORLDCOVER_CODES, size=worldcover.shape)
    worldcover.flush()
    return root


class RecordingTrainer:
    """lean_bench.StubTrainer that keeps the last value of every recorded metric."""

    def __init__(self, data_loader: Any) -> None:
        """Wrap a data loader."""
        sys.path.insert(0, str(FAST_RECIPE))
        import lean_bench

        self._stub = lean_bench.StubTrainer(data_loader)
        self.metrics: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        """The stub's attribute."""
        return getattr(self._stub, name)

    def record_metric(self, name: str, value: Any, *args: Any, **kwargs: Any) -> None:
        """Keep the value."""
        self.metrics[name] = value


def tiny_module(
    loader: LeanDataLoader,
    microbatch: int,
    max_grad_norm: float = 1e-3,
    per_sample_objective: bool = False,
    muon: bool = True,
    device: torch.device | None = None,
) -> Any:
    """A small v1.3 model (fp32, eager, CPU) on the lean module with clipping.

    ``device``: CPU (default; eager), or a GPU (CUDA graphs). ``muon``: Muon for the
    blocks' matrices (else AdamW everywhere). ``max_grad_norm``
    is small so that clipping is active. ``per_sample_objective``:
    turn the v1.3 terms that pool statistics over the batch, or draw random numbers per
    batch, into per-sample terms (see :func:`make_per_sample`).
    """
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.train.muon import MuonAdamW, MuonAdamWConfig
    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )

    common = lean_bench.common_components("lean_accum_test")
    fields = lean_bench.train_module_fields(common, batch_size=microbatch)
    fields.update(
        cast_linear_weights_once=False,
        compile_model=False,
        autocast_precision=None,
        max_grad_norm=max_grad_norm,
    )
    if muon:
        fields["optim_config"] = MuonAdamWConfig.from_adamw(fields["optim_config"])
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    if per_sample_objective:
        make_per_sample(model)
    device = device or torch.device("cpu")
    model = model.to(device)  # as lean_bench: the module does not move every buffer
    module = LeanLatentMIMTrainModuleConfig(
        **fields,
        cuda_graphs=True,  # only on a GPU
        skip_unused_tokens=True,
        supervision_direct=True,
    ).build(model, device=device)
    assert isinstance(module.optimizer, MuonAdamW) == muon
    module._trainer = RecordingTrainer(loader)
    module.attach_lean_loader(loader)
    # The recipe imports set "medium" (bf16 CPU matmuls on some CPUs, 2^-8 rounding);
    # restore_matmul_precision resets it after the test.
    torch.set_float32_matmul_precision("highest")
    return module


def make_per_sample(model: torch.nn.Module) -> None:
    """Make the tiny v1.3 objective a mean of per-sample terms, without random draws.

    Off: drop path and band dropout (random draws per batch row). The student's Gram
    distillation compares every location token of the batch with every other: here it
    is taken per sample. The binary supervision heads' ``pos_weight`` is a batch
    statistic: off.
    """
    from olmoearth_pretrain.nn.attention import DropPath

    for m in model.modules():
        if isinstance(m, DropPath):
            m.drop_prob = 0.0
        if hasattr(m, "band_dropout_rate"):
            m.band_dropout_rate = 0.0
    for cfg in model.supervision_head.modality_configs.values():
        cfg.pos_weight = False
    head = model.location_token_distillation_head
    forward = head.forward

    def per_sample(teacher: torch.Tensor, student: torch.Tensor) -> Any:
        outs = [
            forward(teacher[i : i + 1], student[i : i + 1]) for i in range(len(teacher))
        ]
        total = torch.stack([o[0] for o in outs]).mean()
        return total, {
            k: torch.stack([o[1][k] for o in outs]).mean() for k in outs[0][1]
        }

    head.forward = per_sample


def rows(sample: MaskedOlmoEarthSample, start: int, stop: int) -> MaskedOlmoEarthSample:
    """Rows ``[start, stop)`` of a masked batch (copies)."""
    return MaskedOlmoEarthSample(
        **{
            f: None if v is None else v[start:stop].clone()
            for f, v in sample._asdict().items()
        }
    )


class FixedMasks:
    """An assembler that returns one fixed masked batch for (row blocks of) its inputs.

    The lean assembler draws its masks per call, so a batch assembled in two halves is
    masked differently than in one piece; this returns the reference rows instead.
    Other inputs (the warm-up's mock batches) go to the real assembler.
    """

    def __init__(
        self, real: Any, inputs: dict[str, torch.Tensor], masked: MaskedOlmoEarthSample
    ) -> None:
        """Serve ``masked`` (assembled from ``inputs``) for any row block of ``inputs``."""
        self.real, self.inputs, self.masked = real, inputs, masked
        self.served = 0

    def __call__(
        self,
        raw: dict[str, torch.Tensor],
        col0: torch.Tensor,
        slots: torch.Tensor,
        valid_mt: torch.Tensor,
        present: torch.Tensor,
        timestamps: torch.Tensor,
        **kwargs: Any,
    ) -> MaskedOlmoEarthSample:
        """The reference rows for a block of the reference inputs, else assemble."""
        got = {
            "col0": col0,
            "slots": slots,
            "valid_mt": valid_mt,
            "present": present,
            "timestamps": timestamps,
            **{f"raw/{k}": v for k, v in raw.items()},
        }
        n = len(col0)
        for start in range(0, len(self.inputs["col0"]) - n + 1, n):
            block = slice(start, start + n)
            if all(torch.equal(self.inputs[k][block], v) for k, v in got.items()):
                self.served += 1
                return rows(self.masked, start, start + n)
        return self.real(raw, col0, slots, valid_mt, present, timestamps, **kwargs)


def single_microbatches(data: LeanRawBatch) -> list[LeanBatch]:
    """Each microbatch of a step's batch as a batch of its own."""
    out = []
    for tensors in data.microbatches():
        part = dataclasses.replace(
            data,
            raw={k[4:]: v for k, v in tensors.items() if k.startswith("raw/")},
            col0=tensors["col0"],
            slots=tensors["slots"],
            valid_mt=tensors["valid_mt"],
            present=tensors["present"],
            timestamps=tensors["timestamps"],
            num_microbatches=1,
        )
        out.append(
            LeanBatch(data.bucket.patch_size, part, data.bucket.query_patch_size)
        )
    return out


def grads_of(module: Any) -> list[torch.Tensor]:
    """Copies of the persistent gradient buffers."""
    return [p.grad.clone() for p in module._grad_params]


def assert_all_close(
    a: list[torch.Tensor],
    b: list[torch.Tensor],
    rtol: float = 1e-5,
    scale: float = 1e-5,
) -> None:
    """Every pair equal to float32 rounding.

    ``atol`` is ``scale`` x the tensor's max, but at least ``scale`` x 1e-4 of the
    largest value of all (a gradient that cancels to almost zero keeps the rounding of
    its much larger terms).
    """
    assert len(a) == len(b)
    largest = max(float(y.abs().max()) for y in b)
    for x, y in zip(a, b):
        atol = scale * max(float(y.abs().max()), 1e-4 * largest)
        torch.testing.assert_close(x, y, rtol=rtol, atol=atol)


def relative_difference(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    """``|a - b| / |b|`` over all the tensors together (L2)."""
    diff = torch.stack([(x - y).double().norm() for x, y in zip(a, b)]).norm()
    return float(diff / torch.stack([y.double().norm() for y in b]).norm())


# ------------------------------------------------------------------ loader


def test_loader_accum_batches_hold_one_batch_in_microbatches(
    compact_dir: Path,  # noqa: F811
) -> None:
    """Microbatches per step: the rows and windows of one batch of k x B, split."""
    buckets = [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 6, 1, weight=2.0)]
    one = iter(accum_loader(compact_dir, buckets, 8, 1))
    accum_loader_ = accum_loader(compact_dir, buckets, 8, 2)
    two = iter(accum_loader_)
    assert accum_loader_.microbatch_size == 4
    for _ in range(4):
        a, b = next(one).data, next(two).data
        assert (a.num_microbatches, b.num_microbatches) == (1, 2)
        assert a.bucket_index == b.bucket_index and b.batch_size == 8
        np.testing.assert_array_equal(a.rows, b.rows)
        whole = a.tensors()
        parts = b.microbatches()
        assert len(parts) == 2
        for key, tensor in whole.items():
            assert torch.equal(b.tensors()[key], tensor), key
            assert torch.equal(torch.cat([p[key] for p in parts]), tensor), key
            assert all(len(p[key]) == 4 for p in parts)
    # The warm-up / capture template is one microbatch.
    assert accum_loader_.get_mock_batch(0).data.batch_size == 4


def test_loader_accum_bucket_batch_sizes_apply_per_microbatch(
    compact_dir: Path,  # noqa: F811
) -> None:
    """A bucket's own batch size is its microbatch; the step takes k of them."""
    bucket = LeanBucket(2, 2, 4, 1, batch_size=2)
    loader = accum_loader(compact_dir, [bucket], 8, 2)
    data = next(iter(loader)).data
    assert data.batch_size == 4 and data.num_microbatches == 2
    assert [len(p["col0"]) for p in data.microbatches()] == [2, 2]
    assert loader.get_mock_batch(0).data.batch_size == 2
    assert loader.step_batch_size(bucket) == 4
    with pytest.raises(ValueError):
        accum_loader(compact_dir, [LeanBucket(2, 2, 4, 1, batch_size=6)], 8, 2)
    with pytest.raises(ValueError):
        accum_loader(compact_dir, [LeanBucket(2, 2, 4, 1)], 6, 4)


# ------------------------------------------------------------------ train module


@pytest.mark.usefixtures("restore_matmul_precision")
def test_accum_step_is_the_mean_of_its_microbatch_steps(
    compact_dir: Path,  # noqa: F811
) -> None:
    """The full v1.3 objective: k=2 accumulates the mean of the two microbatch steps.

    Same masks and random stream as two separate one-microbatch steps; the optimizer
    step (Muon + AdamW, gradient clipping active) runs on the accumulated gradient.
    """
    bucket = LeanBucket(2, 2, 4, 1)  # sub-patch queries: random pixel offsets too
    accum_loader_ = accum_loader(compact_dir, [bucket], 8, 2)
    accum = tiny_module(accum_loader_, 4)
    single = tiny_module(accum_loader(compact_dir, [bucket], 4, 1), 4)
    assert (accum.grad_accum_steps, single.grad_accum_steps) == (2, 1)
    batch = next(iter(accum_loader_))
    data = batch.data
    for module in (accum, single):
        module._state(0)  # warm up (it draws random numbers) before the seeds below
        assert module._assembler is not None
        torch.manual_seed(11)
        masked = module._assembler(
            data.raw,
            data.col0,
            data.slots,
            data.valid_mt,
            data.present,
            data.timestamps,
            patch_size=bucket.patch_size,
            grid=bucket.grid,
        )
        module._assembler = FixedMasks(module._assembler, data.tensors(), masked)

    torch.manual_seed(5)
    out = accum.run_lean_step(batch)
    accumulated = grads_of(accum)
    torch.manual_seed(5)
    outs, parts = [], []
    for part in single_microbatches(data):
        outs.append(single.run_lean_step(part))
        parts.append(grads_of(single))
    assert accum._assembler.served == 2 and single._assembler.served == 2
    torch.testing.assert_close(out, (outs[0] + outs[1]) / 2, rtol=1e-6, atol=1e-7)
    assert_all_close(accumulated, [(a + b) / 2 for a, b in zip(*parts)])
    assert all(a is p.grad for a, p in zip(accum._grads, accum._grad_params))

    # Again with the same seed: the step zeroed the buffers first (no carry-over).
    torch.manual_seed(5)
    accum.run_lean_step(batch)
    assert all(torch.equal(a, b) for a, b in zip(grads_of(accum), accumulated))

    # The optimizer step (norm, clipping, Muon/AdamW) sees the accumulated gradient.
    for p, g in zip(single._grad_params, accumulated):
        p.grad.copy_(g)
    accum.optim_step()
    single.optim_step()
    norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in accumulated]))
    for module in (accum, single):
        recorded = module.trainer.metrics["total grad norm"]
        torch.testing.assert_close(recorded, norm, rtol=1e-5, atol=0)
    assert float(norm) > 10 * accum.max_grad_norm  # clipping was active
    assert_all_close(
        [p.detach() for p in accum.model.parameters()],
        [p.detach() for p in single.model.parameters()],
    )


def balanced_masks(
    assembler: Any, data: LeanRawBatch, bucket: LeanBucket
) -> MaskedOlmoEarthSample:
    """v1.3 masks of a batch under which each half has the same decoding samples.

    The patch-discrimination loss of a modality is a mean over the samples that decode
    it (v1.3 masking decodes one multitemporal modality per sample): for a split into
    two halves to give the whole batch's loss, each modality must be decoded by as many
    samples in each half. Searches the masking seeds for such a draw.
    """
    half = data.batch_size // 2
    for seed in range(1000):
        torch.manual_seed(seed)
        masked = assembler(
            data.raw,
            data.col0,
            data.slots,
            data.valid_mt,
            data.present,
            data.timestamps,
            patch_size=bucket.patch_size,
            grid=bucket.grid,
        )
        decoding = [
            (getattr(masked, f"{m}_mask") == MaskValue.DECODER.value).flatten(1).any(1)
            for m in MODALITIES
        ]
        if all(int(d[:half].sum()) == int(d[half:].sum()) for d in decoding):
            return masked
    raise AssertionError("no balanced masks found")


@pytest.mark.usefixtures("restore_matmul_precision")
def test_accum_matches_one_batch_of_all_the_samples(full_compact_dir: Path) -> None:
    """k=2 x B=4 = one batch of B=8 (same samples and masks) to float rounding.

    For an objective that is a mean of per-sample terms: no missing data, each modality
    decoded by as many samples in each microbatch (:func:`balanced_masks`), and the v1.3
    terms that pool statistics over the batch made per-sample (:func:`make_per_sample`).
    Two optimizer steps (AdamW, clipping active). Not Muon here: its bf16 Newton-Schulz
    iteration turns float32 rounding differences of a (rank-deficient, at 8 samples)
    gradient into percent-level update differences; the Muon step on the accumulated
    gradient is checked exactly in the test above.
    """
    bucket = LeanBucket(1, 4, 4, 1)  # patch size 1: no random pixel offsets
    loaders = {k: accum_loader(full_compact_dir, [bucket], 8, k) for k in (1, 2)}
    modules = {
        k: tiny_module(loaders[k], 8 // k, per_sample_objective=True, muon=False)
        for k in (1, 2)
    }
    assembler = make_assembler(loaders[1].dataset)
    iters = {k: iter(loaders[k]) for k in (1, 2)}
    for _ in range(2):
        batches = {k: next(iters[k]) for k in (1, 2)}
        data = batches[2].data
        assert torch.equal(batches[1].data.col0, data.col0)
        masked = balanced_masks(assembler, data, bucket)
        for name in MODALITIES:
            assert not (
                getattr(masked, f"{name}_mask") == MaskValue.MISSING.value
            ).any()
        outs, grads = {}, {}
        for k, module in modules.items():
            module._state(0)
            real = module._assembler
            real = real.real if isinstance(real, FixedMasks) else real
            module._assembler = FixedMasks(real, data.tensors(), masked)
            outs[k] = module.run_lean_step(batches[k])
            grads[k] = grads_of(module)
            module.optim_step()
        torch.testing.assert_close(outs[2], outs[1], rtol=1e-5, atol=1e-6)
        # Sums over all tokens (e.g. embedding gradients) cancel a lot: per tensor 1e-3
        # of its max; all together 1e-6.
        assert_all_close(grads[2], grads[1], scale=1e-3)
        assert relative_difference(grads[2], grads[1]) < 1e-6
        # A few float32 ulps, and 1e-3 of an LR-1e-4 step (AdamW divides by |g|, so
        # near-zero gradient entries keep their relative rounding).
        assert modules[1].optimizer.param_groups[0]["lr"] <= 1e-4
        for p2, p1 in zip(modules[2].model.parameters(), modules[1].model.parameters()):
            torch.testing.assert_close(p2.detach(), p1.detach(), rtol=2e-6, atol=1e-7)


def constant_rand(*size: Any, **kwargs: Any) -> torch.Tensor:
    """``torch.rand`` that returns 0.37 everywhere (the same draws in every mode)."""
    if len(size) == 1 and isinstance(size[0], tuple | list | torch.Size):
        size = tuple(size[0])
    kwargs = {k: v for k, v in kwargs.items() if k in ("device", "dtype")}
    return torch.full(size, 0.37, **kwargs)


@pytest.mark.usefixtures("restore_matmul_precision")
def test_accum_replays_on_the_device(
    compact_dir: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a GPU, CUDA graphs (on CPU, eager): k=2 = the mean of its microbatch steps.

    The job of the accumulation run checks the captured path with this test: the
    captured step without the zeroing and with ``loss / k``, the eager zeroing between
    steps. Constant ``torch.rand`` (masks, drop path): graph replays draw other random
    numbers than eager steps. Patch size 1: no random pixel offsets.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    monkeypatch.setattr(torch, "rand", constant_rand)
    bucket = LeanBucket(1, 4, 4, 1)
    accum_loader_ = accum_loader(compact_dir, [bucket], 8, 2)
    accum = tiny_module(accum_loader_, 4, device=device)
    single = tiny_module(accum_loader(compact_dir, [bucket], 4, 1), 4, device=device)
    for module in (accum, single):
        module._state(0)
        assert (module._states[0].graph is not None) == (device.type == "cuda")
    batch = next(iter(accum_loader_))
    out = accum.run_lean_step(batch)
    accumulated = grads_of(accum)
    outs, parts = [], []
    for part in single_microbatches(batch.data):
        outs.append(single.run_lean_step(part))
        parts.append(grads_of(single))
    torch.testing.assert_close(out, (outs[0] + outs[1]) / 2, rtol=1e-5, atol=1e-6)
    assert_all_close(accumulated, [(a + b) / 2 for a, b in zip(*parts)], scale=1e-4)
    accum.run_lean_step(batch)  # the buffers are zeroed between steps
    assert_all_close(grads_of(accum), accumulated, scale=1e-4)
    # The optimizer step (Muon, clipping) reads the accumulated buffers.
    for p, q in zip(single._grad_params, accum._grad_params):
        p.grad.copy_(q.grad)
    for module in (accum, single):
        module.optim_step()
    assert_all_close(
        [p.detach() for p in accum.model.parameters()],
        [p.detach() for p in single.model.parameters()],
    )


@pytest.mark.usefixtures("restore_matmul_precision")
def test_accum_settings_are_checked(compact_dir: Path) -> None:  # noqa: F811
    """rank_microbatch_size must be the microbatch; batches must hold k microbatches."""
    bucket = LeanBucket(2, 2, 4, 1)
    loader = accum_loader(compact_dir, [bucket], 8, 2)
    with pytest.raises(ValueError, match="rank_microbatch_size"):
        tiny_module(loader, 8)
    module = tiny_module(loader, 4)
    one_part = single_microbatches(next(iter(loader)).data)[0]
    with pytest.raises(ValueError, match="microbatches"):
        module.run_lean_step(one_part)
    # The Trainer's dry run (a one-microbatch mock batch) is fine.
    module.train_batch(loader.get_mock_batch(0), dry_run=True)


@pytest.mark.usefixtures("restore_matmul_precision")
def test_recipe_accum_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR_LEAN_ACCUM=k: k x the recipe batch per step, the recipe batch per microbatch."""
    sys.path.insert(0, str(FAST_RECIPE))
    import lean_bench
    import lean_common as lc

    common = lean_bench.common_components("lean_test")
    monkeypatch.delenv("FR_LEAN_ACCUM", raising=False)
    loader = lc.build_dataloader_config(common, 128)
    assert loader.global_batch_size == 128 and loader.grad_accum_steps == 1
    monkeypatch.setenv("FR_LEAN_ACCUM", "2")
    loader = lc.build_dataloader_config(common, 128)
    assert loader.global_batch_size == 256 and loader.grad_accum_steps == 2
    module = lc.build_train_module_config(common, 128, 2e-4, 100)
    assert module.rank_microbatch_size == 128
    monkeypatch.setenv("FR_LEAN_ACCUM", "0")
    with pytest.raises(ValueError):
        lc.build_dataloader_config(common, 128)
