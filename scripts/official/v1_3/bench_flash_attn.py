"""Is flash-attn usable in the training image, and what would packed attention save?

Checks that ``flash_attn`` imports with its CUDA kernels (the ``flash-attn`` extra is
installed with ``FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE``, so it depends on a prebuilt
wheel matching the image's torch), checks ``flash_attn_varlen_func`` against SDPA on
the same tokens, then times forward+backward of one attention call at the encoder's
shapes (768 dim, 12 heads) for several padding fractions:

* ``sdpa_masked``: what the recipe runs today, a padded ``[B, H, N, D]`` batch with a
  ``(B, 1, 1, N)`` key mask (the fused mem-efficient kernel).
* ``flash_varlen``: only the real tokens, packed, with ``cu_seqlens``.

Attention only: the MLP and projections would also skip padded tokens on the packed
path, which this does not time.

    python scripts/official/v1_3/bench_flash_attn.py
"""

import time

import torch
import torch.nn.functional as F


def timed(fn, iters: int = 30) -> float:
    """Median seconds per call of fn (after warmup)."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    out.sort()
    return out[len(out) // 2]


def main() -> None:
    """Run the import check, the correctness check and the timings."""
    print(
        "torch",
        torch.__version__,
        "cuda",
        torch.version.cuda,
        torch.cuda.get_device_name(),
    )
    try:
        import flash_attn
        from flash_attn import flash_attn_varlen_func
    except Exception as e:  # noqa: BLE001
        print("FLASH_IMPORT_FAILED", type(e).__name__, e)
        return
    print("flash_attn", flash_attn.__version__, "imported")

    dev, dt = "cuda", torch.bfloat16
    h, d = 12, 64
    torch.manual_seed(0)

    # Correctness: two sequences of different length, flash varlen vs SDPA per sequence.
    lens = [37, 113]
    q = torch.randn(sum(lens), h, d, device=dev, dtype=dt)
    k, v = torch.randn_like(q), torch.randn_like(q)
    cu = torch.tensor([0, lens[0], sum(lens)], device=dev, dtype=torch.int32)
    out = flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens))
    ref = torch.cat(
        [
            F.scaled_dot_product_attention(
                q[a:b].transpose(0, 1)[None],
                k[a:b].transpose(0, 1)[None],
                v[a:b].transpose(0, 1)[None],
            )[0].transpose(0, 1)
            for a, b in ((0, lens[0]), (lens[0], sum(lens)))
        ]
    )
    print("FLASH_VS_SDPA_MAX_ABS_DIFF", (out.float() - ref.float()).abs().max().item())

    # Timing at encoder-like shapes: B samples padded to N tokens, a fraction real.
    for b, n in ((64, 512), (64, 1024), (64, 2048), (32, 3072)):
        for real_frac in (1.0, 0.75, 0.5, 0.3):
            lens_t = torch.full((b,), int(n * real_frac), device=dev)
            # vary lengths a little around the mean, as masking does
            lens_t = (
                (lens_t * (0.85 + 0.3 * torch.rand(b, device=dev))).clamp(1, n).int()
            )
            mask = torch.arange(n, device=dev)[None] < lens_t[:, None]
            qp = torch.randn(b, h, n, d, device=dev, dtype=dt, requires_grad=True)
            kp = torch.randn(b, h, n, d, device=dev, dtype=dt, requires_grad=True)
            vp = torch.randn(b, h, n, d, device=dev, dtype=dt, requires_grad=True)
            am = mask[:, None, None]

            def sdpa() -> None:
                o = F.scaled_dot_product_attention(qp, kp, vp, attn_mask=am)
                o.sum().backward()

            total = int(lens_t.sum())
            qv = torch.randn(total, h, d, device=dev, dtype=dt, requires_grad=True)
            kv = torch.randn(total, h, d, device=dev, dtype=dt, requires_grad=True)
            vv = torch.randn(total, h, d, device=dev, dtype=dt, requires_grad=True)
            cu_t = torch.zeros(b + 1, device=dev, dtype=torch.int32)
            cu_t[1:] = torch.cumsum(lens_t, 0)
            mx = int(lens_t.max())

            def flash() -> None:
                o = flash_attn_varlen_func(qv, kv, vv, cu_t, cu_t, mx, mx)
                o.sum().backward()

            ts, tf = timed(sdpa), timed(flash)
            print(
                f"BENCH B={b} N={n} real={real_frac:.2f} "
                f"sdpa_masked={ts * 1e3:.2f}ms flash_varlen={tf * 1e3:.2f}ms ratio={tf / ts:.2f}"
            )


if __name__ == "__main__":
    main()
