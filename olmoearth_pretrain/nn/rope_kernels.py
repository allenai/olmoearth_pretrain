"""Fused Triton kernels for 3D RoPE-Mixed on flattened ``[M, H, D]`` queries and keys.

:func:`rope_mixed_3d_qk` rotates ``q`` and ``k`` (which share positions, as in
self-attention) by the angles ``t * f_t + row * f_row + col * f_col`` of
:func:`~olmoearth_pretrain.nn.encodings.mixed_3d_rope_cos_sin`, in one forward kernel
that computes the angles on the fly and writes both outputs in the flattened layout
flash attention reads (no ``[B, H, N, D]`` tables, permutes or copies), and one backward
kernel that writes ``dq``, ``dk`` and per-block partial sums of the frequencies' gradient
(summed in a second, deterministic pass).

Numerics follow the reference: angles in fp32, ``cos``/``sin`` rounded to the input
dtype before the rotation (the reference casts its tables to ``x.dtype``), the rotation
in fp32 rounded to the input dtype; the frequencies' gradient through the unrounded
fp32 ``cos``/``sin``, as autograd takes it through the reference's casts. Results agree
with the reference to float rounding. CUDA only (``torch.library`` custom ops, opaque
to Inductor, safe in CUDA graphs).
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None

BLOCK_M = 64

if triton is not None:

    @triton.jit
    def _rotate(
        src, dst, off, o_off, cos, sin, mask2, BLOCK: tl.constexpr, HALF: tl.constexpr
    ):
        """Rotate one head's ``[BLOCK, 2 * HALF]`` rows (pairs interleaved)."""
        x = tl.load(src + off, mask=mask2, other=0.0).to(tl.float32)
        x_even, x_odd = tl.split(tl.reshape(x, (BLOCK, HALF, 2)))
        out_even = x_even * cos - x_odd * sin
        out_odd = x_odd * cos + x_even * sin
        out = tl.reshape(tl.join(out_even, out_odd), (BLOCK, 2 * HALF))
        tl.store(dst + o_off, out.to(dst.dtype.element_ty), mask=mask2)

    @triton.jit
    def _unrotate(
        g_ptrs,
        x_ptrs,
        d_ptrs,
        cos,
        sin,
        cos32,
        sin32,
        mask2,
        BLOCK: tl.constexpr,
        HALF: tl.constexpr,
    ):
        """Store one head's input gradient; return its angle gradient ``[BLOCK, HALF]``."""
        g = tl.load(g_ptrs, mask=mask2, other=0.0).to(tl.float32)
        x = tl.load(x_ptrs, mask=mask2, other=0.0).to(tl.float32)
        g_even, g_odd = tl.split(tl.reshape(g, (BLOCK, HALF, 2)))
        x_even, x_odd = tl.split(tl.reshape(x, (BLOCK, HALF, 2)))
        dx_even = g_even * cos + g_odd * sin
        dx_odd = g_odd * cos - g_even * sin
        dx = tl.reshape(tl.join(dx_even, dx_odd), (BLOCK, 2 * HALF))
        tl.store(d_ptrs, dx.to(d_ptrs.dtype.element_ty), mask=mask2)
        grad_cos = g_even * x_even + g_odd * x_odd
        grad_sin = g_odd * x_even - g_even * x_odd
        return grad_sin * cos32 - grad_cos * sin32

    @triton.jit
    def _rope3d_fwd_kernel(
        q_ptr,
        k_ptr,
        qo_ptr,
        ko_ptr,
        pos_ptr,
        freq_ptr,
        m_size,
        stride_q,
        stride_k,
        NUM_HEADS: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        row_mask = rows < m_size
        t = tl.load(pos_ptr + rows * 3 + 0, mask=row_mask, other=0.0)
        r = tl.load(pos_ptr + rows * 3 + 1, mask=row_mask, other=0.0)
        c = tl.load(pos_ptr + rows * 3 + 2, mask=row_mask, other=0.0)
        pairs = tl.arange(0, HALF)
        cols = tl.arange(0, 2 * HALF)
        mask2 = row_mask[:, None]
        for h in tl.static_range(NUM_HEADS):
            f_t = tl.load(freq_ptr + (0 * NUM_HEADS + h) * HALF + pairs)
            f_r = tl.load(freq_ptr + (1 * NUM_HEADS + h) * HALF + pairs)
            f_c = tl.load(freq_ptr + (2 * NUM_HEADS + h) * HALF + pairs)
            angle = (
                t[:, None] * f_t[None, :]
                + r[:, None] * f_r[None, :]
                + c[:, None] * f_c[None, :]
            )
            cos = tl.cos(angle).to(qo_ptr.dtype.element_ty).to(tl.float32)
            sin = tl.sin(angle).to(qo_ptr.dtype.element_ty).to(tl.float32)
            head = h * 2 * HALF
            q_off = rows[:, None] * stride_q + head + cols[None, :]
            k_off = rows[:, None] * stride_k + head + cols[None, :]
            o_off = rows[:, None] * (NUM_HEADS * 2 * HALF) + head + cols[None, :]
            _rotate(q_ptr, qo_ptr, q_off, o_off, cos, sin, mask2, BLOCK, HALF)
            _rotate(k_ptr, ko_ptr, k_off, o_off, cos, sin, mask2, BLOCK, HALF)

    @triton.jit
    def _rope3d_bwd_kernel(
        gq_ptr,
        gk_ptr,
        q_ptr,
        k_ptr,
        dq_ptr,
        dk_ptr,
        pos_ptr,
        freq_ptr,
        partial_ptr,
        m_size,
        stride_gq,
        stride_gk,
        stride_q,
        stride_k,
        NUM_HEADS: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        row_mask = rows < m_size
        t = tl.load(pos_ptr + rows * 3 + 0, mask=row_mask, other=0.0)
        r = tl.load(pos_ptr + rows * 3 + 1, mask=row_mask, other=0.0)
        c = tl.load(pos_ptr + rows * 3 + 2, mask=row_mask, other=0.0)
        pairs = tl.arange(0, HALF)
        cols = tl.arange(0, 2 * HALF)
        mask2 = row_mask[:, None]
        for h in tl.static_range(NUM_HEADS):
            f_t = tl.load(freq_ptr + (0 * NUM_HEADS + h) * HALF + pairs)
            f_r = tl.load(freq_ptr + (1 * NUM_HEADS + h) * HALF + pairs)
            f_c = tl.load(freq_ptr + (2 * NUM_HEADS + h) * HALF + pairs)
            angle = (
                t[:, None] * f_t[None, :]
                + r[:, None] * f_r[None, :]
                + c[:, None] * f_c[None, :]
            )
            cos32 = tl.cos(angle)
            sin32 = tl.sin(angle)
            cos = cos32.to(dq_ptr.dtype.element_ty).to(tl.float32)
            sin = sin32.to(dq_ptr.dtype.element_ty).to(tl.float32)
            head = h * 2 * HALF
            o_off = rows[:, None] * (NUM_HEADS * 2 * HALF) + head + cols[None, :]
            d_angle = _unrotate(
                gq_ptr + rows[:, None] * stride_gq + head + cols[None, :],
                q_ptr + rows[:, None] * stride_q + head + cols[None, :],
                dq_ptr + o_off,
                cos,
                sin,
                cos32,
                sin32,
                mask2,
                BLOCK,
                HALF,
            )
            d_angle += _unrotate(
                gk_ptr + rows[:, None] * stride_gk + head + cols[None, :],
                k_ptr + rows[:, None] * stride_k + head + cols[None, :],
                dk_ptr + o_off,
                cos,
                sin,
                cos32,
                sin32,
                mask2,
                BLOCK,
                HALF,
            )
            d_angle = tl.where(mask2, d_angle, 0.0)
            base = pid * 3 * NUM_HEADS * HALF
            tl.store(
                partial_ptr + base + (0 * NUM_HEADS + h) * HALF + pairs,
                tl.sum(t[:, None] * d_angle, axis=0),
            )
            tl.store(
                partial_ptr + base + (1 * NUM_HEADS + h) * HALF + pairs,
                tl.sum(r[:, None] * d_angle, axis=0),
            )
            tl.store(
                partial_ptr + base + (2 * NUM_HEADS + h) * HALF + pairs,
                tl.sum(c[:, None] * d_angle, axis=0),
            )


def _check(q: Tensor, k: Tensor, positions: Tensor, freqs: Tensor) -> None:
    if q.ndim != 3 or k.shape != q.shape:
        raise ValueError(f"q, k must be [M, H, D] alike, got {q.shape}, {k.shape}")
    if q.stride(-1) != 1 or q.stride(-2) != q.shape[-1]:
        raise ValueError("q's heads must be contiguous rows of D values")
    if k.stride(-1) != 1 or k.stride(-2) != k.shape[-1]:
        raise ValueError("k's heads must be contiguous rows of D values")
    if positions.shape != (q.shape[0], 3):
        raise ValueError(f"positions must be [M, 3], got {positions.shape}")
    if freqs.shape != (3, q.shape[1], q.shape[2] // 2):
        raise ValueError(f"freqs must be [3, H, D/2], got {freqs.shape}")


@torch.library.custom_op("olmoearth::rope_mixed_3d_fwd", mutates_args=())
def _rope_fwd(
    q: Tensor, k: Tensor, positions: Tensor, freqs: Tensor
) -> tuple[Tensor, Tensor]:
    _check(q, k, positions, freqs)
    m, heads, dim = q.shape
    q_out = torch.empty((m, heads, dim), dtype=q.dtype, device=q.device)
    k_out = torch.empty((m, heads, dim), dtype=k.dtype, device=k.device)
    if m:
        grid = (triton.cdiv(m, BLOCK_M),)
        _rope3d_fwd_kernel[grid](
            q,
            k,
            q_out,
            k_out,
            positions,
            freqs,
            m,
            q.stride(0),
            k.stride(0),
            NUM_HEADS=heads,
            HALF=dim // 2,
            BLOCK=BLOCK_M,
        )
    return q_out, k_out


@_rope_fwd.register_fake
def _(q: Tensor, k: Tensor, positions: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
    m, heads, dim = q.shape
    return (
        q.new_empty((m, heads, dim)),
        k.new_empty((m, heads, dim)),
    )


@torch.library.custom_op("olmoearth::rope_mixed_3d_bwd", mutates_args=())
def _rope_bwd(
    grad_q: Tensor,
    grad_k: Tensor,
    q: Tensor,
    k: Tensor,
    positions: Tensor,
    freqs: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    m, heads, dim = q.shape
    grad_q = grad_q if grad_q.stride(-1) == 1 else grad_q.contiguous()
    grad_k = grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()
    if grad_q.stride(-2) != dim:
        grad_q = grad_q.contiguous()
    if grad_k.stride(-2) != dim:
        grad_k = grad_k.contiguous()
    dq = torch.empty((m, heads, dim), dtype=q.dtype, device=q.device)
    dk = torch.empty((m, heads, dim), dtype=k.dtype, device=k.device)
    blocks = triton.cdiv(m, BLOCK_M) if m else 0
    partial = torch.zeros(
        (max(blocks, 1), 3, heads, dim // 2), dtype=torch.float32, device=q.device
    )
    if m:
        _rope3d_bwd_kernel[(blocks,)](
            grad_q,
            grad_k,
            q,
            k,
            dq,
            dk,
            positions,
            freqs,
            partial,
            m,
            grad_q.stride(0),
            grad_k.stride(0),
            q.stride(0),
            k.stride(0),
            NUM_HEADS=heads,
            HALF=dim // 2,
            BLOCK=BLOCK_M,
        )
    return dq, dk, partial.sum(0)


@_rope_bwd.register_fake
def _(
    grad_q: Tensor,
    grad_k: Tensor,
    q: Tensor,
    k: Tensor,
    positions: Tensor,
    freqs: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    m, heads, dim = q.shape
    return (
        q.new_empty((m, heads, dim)),
        k.new_empty((m, heads, dim)),
        freqs.new_empty((3, heads, dim // 2), dtype=torch.float32),
    )


def _setup_context(ctx, inputs, output) -> None:  # type: ignore[no-untyped-def]
    q, k, positions, freqs = inputs
    ctx.save_for_backward(q, k, positions, freqs)
    ctx.freqs_dtype = freqs.dtype


def _backward(ctx, grad_q_out, grad_k_out):  # type: ignore[no-untyped-def]
    q, k, positions, freqs = ctx.saved_tensors
    dq, dk, dfreqs = _rope_bwd(grad_q_out, grad_k_out, q, k, positions, freqs)
    return dq, dk, None, dfreqs.to(ctx.freqs_dtype)


_rope_fwd.register_autograd(_backward, setup_context=_setup_context)


def rope_mixed_3d_qk(
    q: Tensor, k: Tensor, positions: Tensor, freqs: Tensor
) -> tuple[Tensor, Tensor]:
    """``q`` and ``k`` rotated by 3D RoPE-Mixed, as contiguous ``[M, H, D]``.

    Args:
        q: ``[M, H, D]`` (heads contiguous; rows may be strided, e.g. a slice of a
            fused q/k/v projection), bf16 or fp16.
        k: Like ``q``.
        positions: ``[M, 3]`` ``(t, row, col)`` per row (cast to contiguous fp32).
        freqs: ``[3, H, D/2]`` learned frequencies (fp32; the gradient flows to them).

    The values of ``apply_rope_cos_sin(x, *mixed_3d_rope_cos_sin(x, positions,
    freqs))`` for ``x = q`` and ``x = k`` in ``[B, H, N, D]`` layout, up to float
    rounding.
    """
    positions = positions.to(torch.float32).contiguous()
    return _rope_fwd(q, k, positions, freqs.to(torch.float32))
