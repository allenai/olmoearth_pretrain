"""GPU micro-benchmark: fused 3D RoPE-Mixed kernel vs the compiled reference (fwd + bwd).

The reference is what the encoder's attention runs: q, k from ``[B, N, H*D]`` rearranged
to ``[B, H, N, D]``, rotated with ``mixed_3d_rope_cos_sin`` tables, then laid out as
``[B*N, H, D]`` for flash attention, compiled with ``torch.compile(dynamic=True)`` like
the blocks. Prints ms per fwd+bwd for the reference and each kernel config.

    python scripts/fast_recipe/rope_bench.py [--b 256 --n 192]
"""

import argparse
import time

import torch
from einops import rearrange

from olmoearth_pretrain.nn import rope_kernels
from olmoearth_pretrain.nn.encodings import (
    apply_rope_cos_sin,
    init_3d_mixed_rope_freqs,
    mixed_3d_rope_cos_sin,
)


def reference(q, k, pos, freqs, h):  # type: ignore[no-untyped-def]
    """The encoder attention's RoPE path, to the flash layout."""
    b, n, _ = q.shape
    qh = rearrange(q, "b n (h d) -> b h n d", h=h)
    kh = rearrange(k, "b n (h d) -> b h n d", h=h)
    cos, sin = mixed_3d_rope_cos_sin(qh, pos, freqs)
    qr = apply_rope_cos_sin(qh, cos, sin)
    kr = apply_rope_cos_sin(kh, cos, sin)
    d = qh.shape[-1]
    return (
        qr.transpose(1, 2).reshape(b * n, h, d),
        kr.transpose(1, 2).reshape(b * n, h, d),
    )


def fused(q, k, pos, freqs, h):  # type: ignore[no-untyped-def]
    """The rope_kernel path."""
    b, n, width = q.shape
    d = width // h
    return rope_kernels.rope_mixed_3d_qk(
        q.reshape(b * n, h, d), k.reshape(b * n, h, d), pos.reshape(-1, 3), freqs
    )


def timed(fn, q, k, pos, freqs, h, steps=50):  # type: ignore[no-untyped-def]
    """Ms per fwd + bwd."""
    for _ in range(5):
        a, b = fn(q, k, pos, freqs, h)
        torch.autograd.backward((a, b), (torch.ones_like(a), torch.ones_like(b)))
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        a, b = fn(q, k, pos, freqs, h)
        torch.autograd.backward((a, b), (torch.ones_like(a), torch.ones_like(b)))
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / steps * 1e3


def main() -> None:
    """Run the benchmark."""
    p = argparse.ArgumentParser()
    p.add_argument("--b", type=int, default=256)
    p.add_argument("--n", type=int, default=192)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--dim", type=int, default=64)
    args = p.parse_args()
    torch.manual_seed(0)
    b, n, h, d = args.b, args.n, args.heads, args.dim
    freqs = init_3d_mixed_rope_freqs(head_dim=d, num_heads=h, base=10000.0)
    freqs = freqs.cuda().requires_grad_()
    pos = torch.stack(
        [
            torch.randint(0, 12, (b, n)).float() / 30.0,
            torch.randint(0, 32, (b, n)).float(),
            torch.randint(0, 32, (b, n)).float(),
        ],
        dim=-1,
    ).cuda()
    q = torch.randn(b, n, h * d, device="cuda", dtype=torch.bfloat16).requires_grad_()
    k = torch.randn(b, n, h * d, device="cuda", dtype=torch.bfloat16).requires_grad_()
    ref = torch.compile(reference, dynamic=True)
    print(f"M={b * n} H={h} D={d}")
    print(f"reference (compiled): {timed(ref, q, k, pos, freqs, h):.3f} ms fwd+bwd")
    for block in (32, 64, 128, 256):
        for warps in (2, 4, 8):
            rope_kernels.BLOCK_M = block
            rope_kernels.NUM_WARPS = warps
            try:
                ms = timed(fused, q, k, pos, freqs, h)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"block {block} warps {warps}: {exc!r}"[:200])
                continue
            print(f"fused block {block} warps {warps}: {ms:.3f} ms fwd+bwd")


if __name__ == "__main__":
    main()
