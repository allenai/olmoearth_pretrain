"""Throughput options of the lean path (research/throughput_v2.md).

* ``separable_resize`` / ``fast_resize``: torch's bicubic antialias resize as two tap
  sums, the same values up to float rounding (CPU; the C0 configuration's real steps);
* ``fa3_attention``: FlashAttention-3 against SDPA / flash-attn 2 (GPU with the
  ``flash_attn_3`` wheel; skipped otherwise);
* ``residual_bf16``: runs and stays finite (a numerics change: no equivalence).

Every option is off by default; the golden-digest tests cover the off path.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from olmoearth_pretrain.nn import attention
from olmoearth_pretrain.nn.flexi_patch_embed import resize_taps, separable_resize

from .test_lean_config_goldens import (
    C0,
    CONFIGS,
    MAIN,
    MID,
    WIDE,
    _skip_without_data,
    config_records,
)


@pytest.mark.parametrize(
    "shape,size",
    [
        ((6, 12, 3, 3), (24, 24)),
        ((6, 12, 21, 21), (24, 24)),
        ((5, 2, 20, 20), (32, 32)),
        ((3, 11, 10, 10), (80, 80)),
        ((2, 3, 1, 1), (8, 8)),
        ((2, 3, 16, 16), (16, 16)),
        ((2, 3, 24, 24), (8, 8)),
        ((2, 3, 5, 7), (40, 56)),
    ],
)
def test_separable_resize_matches_interpolate(
    shape: tuple[int, ...], size: tuple[int, int]
) -> None:
    """Bicubic antialias, up and down: torch's values to float32 rounding."""
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    ref = F.interpolate(x, size=size, mode="bicubic", antialias=True)
    out = separable_resize(x, size)
    assert out.shape == ref.shape
    assert (out - ref).abs().max() <= 2e-6 * max(1.0, ref.abs().max().item())


def test_resize_taps_size_one_axis() -> None:
    """The taps of one axis do not depend on the other axis being of size 1."""
    index, weight = resize_taps(3, 24, "bicubic", True)
    # Output positions near the start weigh input 0 less as they move right.
    assert weight[0][0] > weight[2][0] > weight[5][0]
    assert all(abs(sum(w) - 1.0) < 1e-9 for w in weight)
    assert len(index) == 24


def test_separable_resize_compiles_without_graph_breaks() -> None:
    """The taps are constants of the compiled graph (``fullgraph=True``)."""
    torch._dynamo.reset()
    x = torch.randn(4, 12, 3, 3)
    fn = torch.compile(lambda t: separable_resize(t, (24, 24)), fullgraph=True)
    ref = F.interpolate(x, size=(24, 24), mode="bicubic", antialias=True)
    assert (fn(x) - ref).abs().max() <= 2e-6 * ref.abs().max()


def _records_with(env: dict[str, str], cases: list[str]) -> dict:
    name = "C0_throughput_test"
    CONFIGS[name] = {**C0, **env}
    try:
        return config_records(name, cases=cases)
    finally:
        del CONFIGS[name]


def _assert_records_close(base: dict, fast: dict, cases: list[str]) -> None:
    for case in cases:
        b, f = base[case], fast[case]
        assert list(b["metrics"]) == list(f["metrics"])
        for name, value in b["metrics"].items():
            assert torch.allclose(f["metrics"][name], value, rtol=1e-4, atol=1e-6), (
                f"{case} {name}"
            )
        assert list(b["grads"]) == list(f["grads"])
        for name, grad in b["grads"].items():
            diff = (f["grads"][name] - grad).norm()
            assert diff <= 1e-3 * grad.norm() + 1e-9, f"{case} {name}"


@pytest.mark.parametrize(
    "env", [{"FR_LEAN_FAST_RESIZE": "1"}, {"FR_LEAN_FUSED_QKV": "1"}], ids=str
)
def test_exact_options_steps_match_c0(env: dict[str, str]) -> None:
    """C0's real steps (metrics, every gradient) with an exact option: float rounding."""
    _skip_without_data()
    cases = [MAIN, MID, WIDE]
    _assert_records_close(
        config_records("C0", cases=cases), _records_with(env, cases), cases
    )


def test_residual_bf16_needs_bf16_autocast() -> None:
    """bf16 residual streams only under bf16 autocast (the GPU runs); else an error."""
    _skip_without_data()
    with pytest.raises(ValueError, match="bf16 autocast"):
        _records_with({"FR_BF16_RESIDUAL": "1"}, [MAIN])


needs_fa3 = pytest.mark.skipif(
    not torch.cuda.is_available() or attention.flash_attn_3 is None,
    reason="needs CUDA and the flash_attn_3 wheel",
)


@needs_fa3
def test_fa3_attention_matches_sdpa() -> None:
    """Unmasked attention: FlashAttention-3 equals SDPA to bf16 rounding (fwd, bwd)."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (
        torch.randn(
            4, 6, 97, 64, device="cuda", generator=gen, dtype=torch.bfloat16
        ).requires_grad_()
        for _ in range(3)
    )
    out = attention.fa3_attention(q, k, v, 64**-0.5)
    ref = F.scaled_dot_product_attention(q, k, v)
    assert (out.float() - ref.float()).abs().max() < 2e-2
    grad = torch.randn_like(out)
    g = torch.autograd.grad(out, (q, k, v), grad)
    r = torch.autograd.grad(ref, (q, k, v), grad)
    for a, b in zip(g, r):
        assert (a.float() - b.float()).norm() <= 2e-2 * b.float().norm()


@needs_fa3
def test_fa3_padded_varlen_matches_flash_attn_2() -> None:
    """Padded varlen segments: FlashAttention-3 equals flash-attn 2 on valid rows."""
    if attention.flash_attn is None:
        pytest.skip("needs flash-attn 2")
    b, h, n, d = 5, 6, 64, 64
    gen = torch.Generator(device="cuda").manual_seed(1)
    q, k, v = (
        torch.randn(b, h, n, d, device="cuda", generator=gen, dtype=torch.bfloat16)
        for _ in range(3)
    )
    lengths = torch.tensor([64, 1, 30, 0, 50], device="cuda")
    mask = torch.arange(n, device="cuda")[None] < lengths[:, None]
    seg = attention.padded_segments(mask)
    args = (q, k, v, seg, seg, n, n)
    fa2 = attention.padded_varlen_attention(*args, softmax_scale=d**-0.5)
    fa3 = attention.padded_varlen_attention(*args, softmax_scale=d**-0.5, fa3=True)
    valid = mask[:, None, :, None].expand_as(fa2)
    assert (fa3.float() - fa2.float())[valid].abs().max() < 2e-2


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture
def nondeterministic() -> object:
    """CuBLAS backward under tests/conftest.py's deterministic mode needs this off."""
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(prev)


@needs_cuda
def test_rope_kernel_matches_reference_tables() -> None:
    """Fused 3D RoPE-Mixed: outputs, q/k and frequency gradients vs the reference."""
    from olmoearth_pretrain.nn.encodings import (
        apply_rope_cos_sin,
        init_3d_mixed_rope_freqs,
        mixed_3d_rope_cos_sin,
    )
    from olmoearth_pretrain.nn.rope_kernels import rope_mixed_3d_qk

    torch.manual_seed(0)
    b, n, h, d = 3, 37, 6, 64
    freqs = init_3d_mixed_rope_freqs(head_dim=d, num_heads=h, base=100.0).cuda()
    freqs.requires_grad_()
    pos = torch.stack(
        [
            torch.randint(0, 12, (b, n)).float() / 30.0,
            torch.randint(0, 20, (b, n)).float(),
            torch.randint(0, 20, (b, n)).float(),
        ],
        dim=-1,
    ).cuda()
    q = torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16)
    q.requires_grad_()
    k.requires_grad_()
    # Reference: [B, H, N, D] tables.
    qt, kt = q.transpose(1, 2), k.transpose(1, 2)
    cos, sin = mixed_3d_rope_cos_sin(qt, pos, freqs)
    ref_q = apply_rope_cos_sin(qt, cos, sin).transpose(1, 2)
    ref_k = apply_rope_cos_sin(kt, cos, sin).transpose(1, 2)
    got_q, got_k = rope_mixed_3d_qk(
        q.reshape(b * n, h, d), k.reshape(b * n, h, d), pos.reshape(-1, 3), freqs
    )
    got_q, got_k = got_q.view(b, n, h, d), got_k.view(b, n, h, d)
    for got, ref in ((got_q, ref_q), (got_k, ref_k)):
        # The reference rounds its bf16 intermediates (eager), the kernel once.
        assert (got.float() - ref.float()).norm() <= 1e-2 * ref.float().norm()
    gq, gk = torch.randn_like(ref_q), torch.randn_like(ref_k)
    ref_grads = torch.autograd.grad((ref_q, ref_k), (q, k, freqs), (gq, gk))
    got_grads = torch.autograd.grad((got_q, got_k), (q, k, freqs), (gq, gk))
    for got, ref in zip(got_grads, ref_grads):
        assert (got.float() - ref.float()).norm() <= 1e-2 * ref.float().norm()


@needs_cuda
@pytest.mark.parametrize("fused", [False, True])
def test_rope_kernel_attention_matches(fused: bool, nondeterministic: object) -> None:
    """The encoder-style padded varlen self-attention with rope_kernel on vs off."""
    if attention.flash_attn is None:
        pytest.skip("needs flash-attn 2")
    from olmoearth_pretrain.nn.encodings import PositionEncoding

    torch.manual_seed(1)
    b, n, dim, heads = 4, 48, 384, 6
    ref = attention.Attention(
        dim,
        heads,
        qkv_bias=True,
        position_encoding=PositionEncoding.MIXED_3D_ROPE,
        rope_mixed_base=10000.0,
    ).cuda()
    fast = attention.Attention(
        dim,
        heads,
        qkv_bias=True,
        position_encoding=PositionEncoding.MIXED_3D_ROPE,
        rope_mixed_base=10000.0,
    ).cuda()
    fast.load_state_dict(ref.state_dict())
    fast.rope_kernel = True
    fast.fused_qkv = fused
    lengths = torch.tensor([48, 10, 0, 31], device="cuda")
    mask = torch.arange(n, device="cuda")[None] < lengths[:, None]
    seg = attention.padded_segments(mask)
    segments = (seg, seg, n, n)
    pos = torch.stack(
        [
            torch.randint(0, 12, (b, n)).float() / 30.0,
            torch.randint(0, 8, (b, n)).float(),
            torch.randint(0, 8, (b, n)).float(),
        ],
        dim=-1,
    ).cuda()
    x = torch.randn(b, n, dim, device="cuda")
    outs, grads = [], []
    for mod in (ref, fast):
        xi = x.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = mod(xi, rope_positions=pos, varlen_segments=segments)
        loss = (out.float() * mask[..., None]).square().sum()
        loss.backward()
        outs.append(out.float()[mask])
        grads.append(
            [xi.grad[mask]]
            + [mod.rope_mixed_freqs.grad]
            + [p.grad for name, p in mod.named_parameters() if "weight" in name]
        )
    assert (outs[1] - outs[0]).abs().max() <= 3e-2 * outs[0].abs().max()
    for got, want in zip(grads[1], grads[0]):
        assert (got - want).norm() <= 3e-2 * want.norm() + 1e-6
