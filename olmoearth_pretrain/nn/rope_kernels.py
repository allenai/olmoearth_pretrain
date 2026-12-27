"""Fused Triton kernels for 3D RoPE-Mixed on flattened ``[M, H, D]`` queries and keys.

:func:`rope_mixed_3d_qk` rotates ``q`` and ``k`` (which share positions, as in
self-attention) by the angles ``t * f_t + row * f_row + col * f_col`` of
:func:`~olmoearth_pretrain.nn.encodings.mixed_3d_rope_cos_sin`, in one forward kernel
that computes the angles on the fly and writes both outputs in the flattened layout
flash attention reads (no ``[B, H, N, D]`` tables, permutes or copies), and one backward
kernel that writes ``dq``, ``dk`` and per-block partial sums of the frequencies' gradient
(summed in a second, deterministic pass).

Each bf16 (even, odd) pair is read and written as one packed int32, so every access is
coalesced and no register shuffles are needed (bf16 only). Numerics follow the reference: angles in fp32, ``cos``/``sin`` rounded to the input
dtype before the rotation (the reference casts its tables to ``x.dtype``), the rotation
in fp32 rounded to the input dtype; the frequencies' gradient through the unrounded
fp32 ``cos``/``sin``, as autograd takes it through the reference's casts. Results agree
with the reference to float rounding. CUDA only (``torch.library`` custom ops, opaque
to Inductor, safe in CUDA graphs).
"""

from __future__ import annotations

import os

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None

# Rows per program and warps (FR_ROPE_BLOCK / FR_ROPE_WARPS override them, for tuning).
BLOCK_M = int(os.environ.get("FR_ROPE_BLOCK", 64))
NUM_WARPS = int(os.environ.get("FR_ROPE_WARPS", 4))

if triton is not None:

    @triton.jit
    def _angles(
        pos_ptr,
        freq_ptr,
        rows,
        row_mask,
        h,
        NUM_HEADS: tl.constexpr,
        HALF: tl.constexpr,
    ):
        """``[BLOCK, HALF]`` fp32 angles of head ``h`` for ``rows``; and (t, r, c)."""
        pairs = tl.arange(0, HALF)
        t = tl.load(pos_ptr + rows * 3 + 0, mask=row_mask, other=0.0)
        r = tl.load(pos_ptr + rows * 3 + 1, mask=row_mask, other=0.0)
        c = tl.load(pos_ptr + rows * 3 + 2, mask=row_mask, other=0.0)
        f_t = tl.load(freq_ptr + (0 * NUM_HEADS + h) * HALF + pairs)
        f_r = tl.load(freq_ptr + (1 * NUM_HEADS + h) * HALF + pairs)
        f_c = tl.load(freq_ptr + (2 * NUM_HEADS + h) * HALF + pairs)
        angle = (
            t[:, None] * f_t[None, :]
            + r[:, None] * f_r[None, :]
            + c[:, None] * f_c[None, :]
        )
        return angle, t, r, c

    @triton.jit
    def _unpack(word):
        """A bf16 pair packed in an int32 (little endian) -> (even, odd) fp32."""
        even = (word << 16).to(tl.float32, bitcast=True)
        odd = (word & -65536).to(tl.float32, bitcast=True)
        return even, odd

    @triton.jit
    def _pack(even, odd):
        """(even, odd) fp32 -> a bf16 pair (round to nearest even) packed in an int32."""
        lo = even.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 65535
        hi = odd.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16
        return hi | lo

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
        # q, k, qo, ko: int32 views (one bf16 pair per element), row strides in pairs.
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        row_mask = rows < m_size
        mask2 = row_mask[:, None]
        pairs = tl.arange(0, HALF)[None, :]
        for h in tl.static_range(NUM_HEADS):
            angle, t, r, c = _angles(
                pos_ptr, freq_ptr, rows, row_mask, h, NUM_HEADS, HALF
            )
            cos = tl.cos(angle).to(tl.bfloat16).to(tl.float32)
            sin = tl.sin(angle).to(tl.bfloat16).to(tl.float32)
            o_off = rows[:, None] * (NUM_HEADS * HALF) + h * HALF + pairs
            w = tl.load(q_ptr + rows[:, None] * stride_q + h * HALF + pairs, mask=mask2)
            x_e, x_o = _unpack(w)
            out = _pack(x_e * cos - x_o * sin, x_o * cos + x_e * sin)
            tl.store(qo_ptr + o_off, out, mask=mask2)
            w = tl.load(k_ptr + rows[:, None] * stride_k + h * HALF + pairs, mask=mask2)
            x_e, x_o = _unpack(w)
            out = _pack(x_e * cos - x_o * sin, x_o * cos + x_e * sin)
            tl.store(ko_ptr + o_off, out, mask=mask2)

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
        # Every tensor but pos/freq/partial: int32 views of bf16 pairs.
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        row_mask = rows < m_size
        mask2 = row_mask[:, None]
        pairs = tl.arange(0, HALF)
        base = pid * 3 * NUM_HEADS * HALF
        for h in tl.static_range(NUM_HEADS):
            angle, t, r, c = _angles(
                pos_ptr, freq_ptr, rows, row_mask, h, NUM_HEADS, HALF
            )
            cos32 = tl.cos(angle)
            sin32 = tl.sin(angle)
            cos = cos32.to(tl.bfloat16).to(tl.float32)
            sin = sin32.to(tl.bfloat16).to(tl.float32)
            col = h * HALF + pairs[None, :]
            o_off = rows[:, None] * (NUM_HEADS * HALF) + col
            g_e, g_o = _unpack(
                tl.load(gq_ptr + rows[:, None] * stride_gq + col, mask=mask2)
            )
            x_e, x_o = _unpack(
                tl.load(q_ptr + rows[:, None] * stride_q + col, mask=mask2)
            )
            tl.store(
                dq_ptr + o_off,
                _pack(g_e * cos + g_o * sin, g_o * cos - g_e * sin),
                mask=mask2,
            )
            grad_cos = g_e * x_e + g_o * x_o
            grad_sin = g_o * x_e - g_e * x_o
            g_e, g_o = _unpack(
                tl.load(gk_ptr + rows[:, None] * stride_gk + col, mask=mask2)
            )
            x_e, x_o = _unpack(
                tl.load(k_ptr + rows[:, None] * stride_k + col, mask=mask2)
            )
            tl.store(
                dk_ptr + o_off,
                _pack(g_e * cos + g_o * sin, g_o * cos - g_e * sin),
                mask=mask2,
            )
            grad_cos += g_e * x_e + g_o * x_o
            grad_sin += g_o * x_e - g_e * x_o
            d_angle = tl.where(mask2, grad_sin * cos32 - grad_cos * sin32, 0.0)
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


def _pairs(x: Tensor) -> Tensor:
    """A bf16 ``[M, H, D]`` tensor (heads contiguous) as int32 ``[M, H * D / 2]`` pairs."""
    m, heads, dim = x.shape
    return x.view(torch.int32).as_strided((m, heads * dim // 2), (x.stride(0) // 2, 1))


def _check(q: Tensor, k: Tensor, positions: Tensor, freqs: Tensor) -> None:
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise ValueError(f"the RoPE kernel takes bf16 q, k, got {q.dtype}, {k.dtype}")
    if q.stride(0) % 2 or k.stride(0) % 2:
        raise ValueError("q's and k's row strides must be even (bf16 pairs)")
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
        q32, k32 = _pairs(q), _pairs(k)
        _rope3d_fwd_kernel[grid](
            q32,
            k32,
            _pairs(q_out),
            _pairs(k_out),
            positions,
            freqs,
            m,
            q32.stride(0),
            k32.stride(0),
            NUM_HEADS=heads,
            HALF=dim // 2,
            BLOCK=BLOCK_M,
            num_warps=NUM_WARPS,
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
    grad_q, grad_k = grad_q.to(q.dtype), grad_k.to(k.dtype)
    grad_q = grad_q if grad_q.stride(-1) == 1 else grad_q.contiguous()
    grad_k = grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()
    if grad_q.stride(-2) != dim:
        grad_q = grad_q.contiguous()
    if grad_k.stride(-2) != dim:
        grad_k = grad_k.contiguous()
    dq = torch.empty((m, heads, dim), dtype=q.dtype, device=q.device)
    dk = torch.empty((m, heads, dim), dtype=k.dtype, device=k.device)
    blocks = triton.cdiv(m, BLOCK_M) if m else 0
    # Every (block, head) program writes its slice: empty unless there are none.
    partial = (torch.empty if blocks else torch.zeros)(
        (max(blocks, 1), 3, heads, dim // 2), dtype=torch.float32, device=q.device
    )
    if m:
        g_q, g_k, q32, k32 = _pairs(grad_q), _pairs(grad_k), _pairs(q), _pairs(k)
        _rope3d_bwd_kernel[(blocks,)](
            g_q,
            g_k,
            q32,
            k32,
            _pairs(dq),
            _pairs(dk),
            positions,
            freqs,
            partial,
            m,
            g_q.stride(0),
            g_k.stride(0),
            q32.stride(0),
            k32.stride(0),
            NUM_HEADS=heads,
            HALF=dim // 2,
            BLOCK=BLOCK_M,
            num_warps=NUM_WARPS,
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
