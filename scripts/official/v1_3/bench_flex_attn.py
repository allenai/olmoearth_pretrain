"""Can FlexAttention (or SDPA's cuDNN backend) replace our masked SDPA call?

Every attention mask in the model is a key-padding mask ``(B, N_k)`` broadcast as
``(B, 1, 1, N_k)``; with one, SDPA falls back to its memory-efficient kernel. This
times forward+backward of one attention call at the encoder's shapes (768 dim, 12
heads, bf16) with ~7% padding (measured on the RC recipe), for:

* ``sdpa_masked``: today's call.
* ``sdpa_nomask``: the same tensors with no mask (SDPA's flash kernel), the ceiling.
* ``cudnn_masked``: SDPA forced to the cuDNN backend with the same mask, if supported.
* ``flex``: ``flex_attention`` (compiled) with a BlockMask built from the padding mask.

It also checks each against today's output on the real (non-padded) query rows, times
building the BlockMask (once per forward, shared by every block), and measures the
compile cost when the sequence length changes every step, as ours does
(``dynamic=False`` vs ``dynamic=True``).

    python scripts/official/v1_3/bench_flex_attn.py
"""

import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

DEV, DT, H, D = "cuda", torch.bfloat16, 12, 64


def timed(fn, iters: int = 30) -> float:
    """Median seconds per call of fn, after warmup."""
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


def padding_mask(b: int, n: int, pad_frac: float) -> torch.Tensor:
    """(B, N) bool, True = real token; per-sample lengths around (1 - pad_frac) * N."""
    lens = (n * (1 - pad_frac) * (0.9 + 0.2 * torch.rand(b, device=DEV))).round()
    lens = lens.clamp(1, n).long()
    lens[0] = n  # padded length = longest sample
    return torch.arange(n, device=DEV)[None] < lens[:, None]


def block_mask_for(valid: torch.Tensor, n_q: int):  # noqa: ANN201
    """BlockMask that hides padded keys (queries all attend)."""

    def mask_mod(b, h, q_idx, kv_idx):  # noqa: ANN001, ANN202
        return valid[b, kv_idx]

    return create_block_mask(
        mask_mod, B=valid.shape[0], H=None, Q_LEN=n_q, KV_LEN=valid.shape[1], device=DEV
    )


def main() -> None:
    """Run correctness checks, kernel timings and the dynamic-shape compile test."""
    print("torch", torch.__version__, torch.cuda.get_device_name())
    torch.manual_seed(0)
    flex_static = torch.compile(flex_attention, dynamic=False)

    shapes = [  # (B, N_q, N_k): encoder self-attention, then a decoder-like cross-attention
        (64, 300, 300),
        (64, 512, 512),
        (64, 676, 676),
        (64, 1024, 300),
    ]
    for b, nq, nk in shapes:
        valid = padding_mask(b, nk, 0.07)
        am = valid[:, None, None]
        q = torch.randn(b, H, nq, D, device=DEV, dtype=DT, requires_grad=True)
        k = torch.randn(b, H, nk, D, device=DEV, dtype=DT, requires_grad=True)
        v = torch.randn(b, H, nk, D, device=DEV, dtype=DT, requires_grad=True)
        g = torch.randn(b, H, nq, D, device=DEV, dtype=DT)

        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        tb = timed(lambda: block_mask_for(valid, nq), iters=10)
        bm = block_mask_for(valid, nq)
        out_flex = flex_static(q, k, v, block_mask=bm)
        err_flex = (out_flex.float() - ref.float()).abs().max().item()

        res = {}
        res["sdpa_masked"] = timed(
            lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=am).backward(g)
        )
        res["sdpa_nomask"] = timed(
            lambda: F.scaled_dot_product_attention(q, k, v).backward(g)
        )
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                out_c = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
                err_c = (out_c.float() - ref.float()).abs().max().item()

                def cudnn() -> None:
                    F.scaled_dot_product_attention(q, k, v, attn_mask=am).backward(g)

                res["cudnn_masked"] = timed(cudnn)
        except Exception as e:  # noqa: BLE001
            err_c = None
            print(f"  cudnn_masked unavailable: {type(e).__name__}: {str(e)[:160]}")
        res["flex"] = timed(lambda: flex_static(q, k, v, block_mask=bm).backward(g))

        base = res["sdpa_masked"]
        cells = " ".join(
            f"{name}={t * 1e3:.2f}ms({t / base:.2f}x)" for name, t in res.items()
        )
        print(f"BENCH B={b} Nq={nq} Nk={nk} pad=0.07 {cells}")
        print(
            f"  CHECK max_abs_diff vs sdpa_masked: flex={err_flex:.2e} cudnn={err_c}"
            f" | block_mask build {tb * 1e3:.2f}ms"
        )

    # Sequence length changes every step in training: compile cost per new length.
    for dyn in (False, True):
        torch._dynamo.reset()
        fx = torch.compile(flex_attention, dynamic=dyn)
        firsts, steady = [], []
        for n in list(range(200, 680, 16))[:30]:
            valid = padding_mask(64, n, 0.07)
            bm = block_mask_for(valid, n)
            q = torch.randn(64, H, n, D, device=DEV, dtype=DT, requires_grad=True)
            k, v = (
                torch.randn_like(q, requires_grad=True),
                torch.randn_like(q, requires_grad=True),
            )
            torch.cuda.synchronize()
            t = time.perf_counter()
            fx(q, k, v, block_mask=bm).sum().backward()
            torch.cuda.synchronize()
            firsts.append(time.perf_counter() - t)
            steady.append(
                timed(lambda: fx(q, k, v, block_mask=bm).sum().backward(), iters=5)
            )
        print(
            f"DYNAMIC={dyn}: first call per new length median {sorted(firsts)[15] * 1e3:.0f}ms "
            f"max {max(firsts) * 1e3:.0f}ms; steady median {sorted(steady)[15] * 1e3:.2f}ms "
            f"over 30 lengths"
        )


if __name__ == "__main__":
    main()
