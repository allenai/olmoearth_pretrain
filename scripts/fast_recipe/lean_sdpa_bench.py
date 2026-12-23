"""Time SDPA backends on the lean step's attention shapes (fwd+bwd, bf16).

Key-padding masks (``[B, 1, 1, N]`` bool) as the encoder passes them; flash only runs
without a mask, so it is timed unmasked as the lower bound. Prints one JSON line per
case.
"""

import json
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

CASES = [
    # (batch, heads, q_len, kv_len, head_dim)
    (64, 12, 192, 192, 64),
    (64, 12, 400, 400, 64),
    (128, 6, 192, 192, 64),
    (64, 12, 3072, 3072, 64),
    (64, 12, 192, 16, 64),
    (64, 12, 16, 672, 64),
]
BACKENDS = {
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "flash": SDPBackend.FLASH_ATTENTION,
    "math": SDPBackend.MATH,
}


def run(b: int, h: int, nq: int, nk: int, d: int, backend: str, masked: bool) -> float:
    """Mean ms of forward+backward."""
    q = torch.randn(
        b, h, nq, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    k = torch.randn(
        b, h, nk, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    v = torch.randn(
        b, h, nk, d, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    mask = None
    if masked:
        keep = torch.rand(b, nk, device="cuda") > 0.05
        keep[:, 0] = True
        mask = keep[:, None, None]
    with sdpa_kernel([BACKENDS[backend]]):
        for _ in range(3):
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask).sum().backward()
        torch.cuda.synchronize()
        start = time.perf_counter()
        n = 20
        for _ in range(n):
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask).sum().backward()
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / n * 1e3


def main() -> None:
    """Run every case on every backend."""
    for case in CASES:
        for backend in BACKENDS:
            for masked in (True, False):
                if backend == "math" and case[2] * case[3] > 400 * 400:
                    continue
                try:
                    ms = run(*case, backend=backend, masked=masked)
                    err = None
                except Exception as exc:  # noqa: BLE001 - report unsupported backends
                    ms, err = None, f"{type(exc).__name__}: {str(exc)[:160]}"
                print(
                    json.dumps(
                        {
                            "case": case,
                            "backend": backend,
                            "masked": masked,
                            "ms": ms,
                            "error": err,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
