"""Tests of the fr-speed exact speed-ups of the lean path (CPU, plus GPU when present)."""

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.nn.attention import (
    full_segments,
    padded_segments,
    padded_varlen_attention,
)
from olmoearth_pretrain.train.lean.buckets import LeanBucket
from tests.unit.train.test_lean import compact_dir  # noqa: F401  (fixture)
from tests.unit.train.test_lean_speedups import (
    highest_precision,  # noqa: F401  (fixture)
    lean_pair,
    step,
)


def _prefix_mask(lengths: list[int], n: int) -> torch.Tensor:
    return torch.arange(n)[None, :] < torch.tensor(lengths)[:, None]


def test_padded_segments_layout() -> None:
    """2B segments: each row's valid prefix, then its padding."""
    mask = _prefix_mask([3, 5, 0], 5)
    assert padded_segments(mask).tolist() == [0, 3, 5, 10, 10, 10, 15]
    assert full_segments(3, 4, torch.device("cpu")).tolist() == [0, 4, 4, 8, 8, 12, 12]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cross", [False, True])
def test_padded_varlen_attention_matches_masked_sdpa(
    device: str,
    cross: bool,
    highest_precision: None,  # noqa: F811
) -> None:
    """Valid rows: the key-padding-masked SDPA result and gradients; padded rows: none."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    torch.manual_seed(0)
    b, h, d, nk = 3, 2, 16, 7
    nq = 5 if cross else nk
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    lengths = [7, 4, 1]
    mask = _prefix_mask(lengths, nk).to(device)
    q = torch.randn(b, h, nq, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(b, h, nk, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(b, h, nk, d, device=device, dtype=dtype, requires_grad=True)
    # Loss weights: zero on padded query rows (they never reach a loss).
    q_valid = torch.ones(b, nq, dtype=torch.bool, device=device) if cross else mask
    w = torch.randn(b, h, nq, d, device=device, dtype=dtype) * q_valid[:, None, :, None]

    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None])
    (ref * w).sum().backward()
    ref_grads = [t.grad.clone() for t in (q, k, v)]
    for t in (q, k, v):
        t.grad = None
    cu_k = padded_segments(mask)
    cu_q = full_segments(b, nq, q.device) if cross else cu_k
    out = padded_varlen_attention(q, k, v, cu_q, cu_k, nq, nk, softmax_scale=d**-0.5)
    (out * w).sum().backward()
    tol = (
        {"rtol": 1e-5, "atol": 1e-5}
        if device == "cpu"
        else {"rtol": 2e-2, "atol": 2e-2}
    )
    valid = q_valid[:, None, :, None].expand_as(out)
    torch.testing.assert_close(out[valid], ref[valid], **tol)
    for got, want in zip((q.grad, k.grad, v.grad), ref_grads):
        torch.testing.assert_close(got, want, **tol)


@pytest.mark.parametrize(
    "bucket",
    [LeanBucket(2, 2, 4, 1), LeanBucket(1, 4, 3, 1), LeanBucket(4, 2, 3, 4)],
)
@pytest.mark.parametrize(
    "fast",
    [
        {"flash_varlen_attention": True},
        {
            "skip_unused_tokens": True,
            "supervision_direct": True,
            "flash_varlen_attention": True,
        },
        {
            "skip_unused_tokens": True,
            "supervision_direct": True,
            "glue_rewrites": True,
        },
    ],
)
def test_exact_flags_keep_losses_and_gradients(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    fast: dict[str, Any],
    highest_precision: None,  # noqa: F811
) -> None:
    """Same batch and seed, flag off vs on: every metric and gradient equal (rounding).

    On the CPU the varlen segments run as the masked reference, so this checks the
    segment layout and that padded rows never reach a loss or a valid gradient. The
    glue rewrites (shared resize with band dropout after it, padded decoder outputs)
    are compared against the same exact flags without them.
    """
    base = {
        k: v
        for k, v in fast.items()
        if k not in ("flash_varlen_attention", "glue_rewrites")
    }
    plain, faster, batch = lean_pair(compact_dir, bucket, "v13", **fast)
    if base:
        # Compare against the same exact flags without the varlen attention.
        _, plain, _ = lean_pair(compact_dir, bucket, "v13", **base)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(faster, batch)
    names = plain._states[0].metric_names
    assert names == faster._states[0].metric_names
    for name, a, b in zip(names, out_a, out_b):
        torch.testing.assert_close(b, a, rtol=2e-5, atol=2e-6, msg=name)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("bucket", [LeanBucket(2, 2, 4, 1), LeanBucket(4, 2, 3, 4)])
def test_graph_owned_grads_are_bitwise_equal(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    highest_precision: None,  # noqa: F811
) -> None:
    """Fresh gradients each step instead of zero + accumulate: the same bits."""
    plain, faster, batch = lean_pair(compact_dir, bucket, "v13", graph_owned_grads=True)
    for _ in range(2):
        out_a, grads_a = step(plain, batch)
        out_b, grads_b = step(faster, batch)
        torch.testing.assert_close(out_b, out_a, rtol=0, atol=0)
        for a, b in zip(grads_a, grads_b):
            torch.testing.assert_close(b, a, rtol=0, atol=0)


def _gpu_module(
    compact_dir: Path,  # noqa: F811
    buckets: list[LeanBucket],
    **flags: Any,
) -> Any:
    """The tiny v1.3 model on the lean module, CUDA graphs, bf16 autocast."""
    import copy

    import lean_bench
    import recipe_common as rc

    from olmoearth_pretrain.train.train_module.lean_latent_mim import (
        LeanLatentMIMTrainModuleConfig,
    )
    from tests.unit.train.test_lean import make_loader

    common = lean_bench.common_components("fr_speed_gpu_test")
    fields = lean_bench.train_module_fields(common)
    fields.update(cast_linear_weights_once=False, compile_model=False)
    torch.manual_seed(0)
    model = rc.build_v13_sized_model_config(common, "tiny_shallow_decoder", 192).build()
    model.encoder.blocks = model.encoder.blocks[:2]
    loader = make_loader(compact_dir, buckets, batch=8)
    module = LeanLatentMIMTrainModuleConfig(**fields, cuda_graphs=True, **flags).build(
        copy.deepcopy(model).cuda(), device=torch.device("cuda")
    )
    module._trainer = lean_bench.StubTrainer(loader)
    module.attach_lean_loader(loader)
    module.prepare_all_buckets()
    return module, loader


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("compile_glue", [False, True])
def test_gpu_flags_match_default_with_graphs(
    compact_dir: Path,  # noqa: F811
    compile_glue: bool,
) -> None:
    """CUDA graphs, two buckets in turn: the default's losses and gradients.

    bf16 tolerance (flash vs memory-efficient attention, compiled vs eager glue); the
    random draws are the same.
    """
    buckets = [LeanBucket(2, 2, 4, 1), LeanBucket(4, 2, 3, 4)]
    flags = {
        "skip_unused_tokens": True,
        "supervision_direct": True,
    }
    fast = {
        "flash_varlen_attention": True,
        "graph_owned_grads": True,
        "async_input_copy": True,
        "glue_rewrites": True,
        "compile_glue": compile_glue,
    }
    # tests/conftest.py turns deterministic algorithms on; cuBLAS (and flash-attn's
    # backward) are not, and training does not ask for them.
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        _compare_gpu_flags(compact_dir, buckets, flags, fast)
    finally:
        torch.use_deterministic_algorithms(deterministic)


def _compare_gpu_flags(
    compact_dir: Path,  # noqa: F811
    buckets: list[LeanBucket],
    flags: dict[str, Any],
    fast: dict[str, Any],
) -> None:
    plain, loader = _gpu_module(compact_dir, buckets, **flags)
    faster, _ = _gpu_module(compact_dir, buckets, **flags, **fast)
    it = iter(loader)
    for _ in range(4):
        batch = next(it)
        torch.manual_seed(7)
        out_a = plain.run_lean_step(batch)
        grads_a = [p.grad.float().clone() for p in plain._grad_params]
        torch.manual_seed(7)
        out_b = faster.run_lean_step(batch)
        grads_b = [p.grad.float().clone() for p in faster._grad_params]
        torch.cuda.synchronize()
        torch.testing.assert_close(out_b, out_a, rtol=3e-2, atol=3e-2)
        num = sum(((a - b) ** 2).sum() for a, b in zip(grads_a, grads_b))
        den = sum((a**2).sum() for a in grads_a)
        assert float(num / den) ** 0.5 < 3e-2, float(num / den) ** 0.5


def test_compile_glue_keeps_random_draws_and_math(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """compile_glue (Inductor on the CPU) vs eager: same draws, same math (rounding).

    Band dropout, drop path, the masking and the pixel targets' pixels are all drawn
    (with their default rates), so this fails if the compiled glue draws any of them.
    """
    bucket = LeanBucket(2, 2, 4, 1)
    flags = {"skip_unused_tokens": True, "supervision_direct": True}
    plain, compiled, batch = lean_pair(
        compact_dir, bucket, "v13", **flags, compile_glue=True
    )
    _, plain, _ = lean_pair(compact_dir, bucket, "v13", **flags)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(compiled, batch)
    torch.testing.assert_close(out_b, out_a, rtol=1e-5, atol=1e-5)
    assert len(grads_a) == len(grads_b)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=2e-3, atol=2e-5)


def test_fast_mock_batches_train_nothing(
    compact_dir: Path,  # noqa: F811
    highest_precision: None,  # noqa: F811
) -> None:
    """Tiled warm-up batches: same shapes, and the first real step is bitwise the same."""
    bucket = LeanBucket(2, 2, 4, 1)
    plain, fast, batch = lean_pair(compact_dir, bucket, "v13")
    # lean_pair warmed both up with the default mock batch; warm `fast` up again with
    # a tiled one (fresh states), then compare a real step.
    loader = fast._loader
    loader.fast_mock_batches = True
    loader._mock_cache.clear()
    tiled = loader.get_mock_batch(0).data.tensors()
    default = plain._loader.get_mock_batch(0).data.tensors()
    for key in default:
        assert tiled[key].shape == default[key].shape, key
        assert tiled[key].dtype == default[key].dtype, key
    fast._states.clear()
    fast._state(0)
    out_a, grads_a = step(plain, batch)
    out_b, grads_b = step(fast, batch)
    torch.testing.assert_close(out_b, out_a, rtol=0, atol=0)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(b, a, rtol=0, atol=0)
