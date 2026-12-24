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
    ],
)
def test_flash_varlen_keeps_losses_and_gradients(
    compact_dir: Path,  # noqa: F811
    bucket: LeanBucket,
    fast: dict[str, Any],
    highest_precision: None,  # noqa: F811
) -> None:
    """Same batch and seed, flag off vs on: every metric and gradient equal (rounding).

    On the CPU the varlen segments run as the masked reference, so this checks the
    segment layout and that padded rows never reach a loss or a valid gradient.
    """
    base = {k: v for k, v in fast.items() if k != "flash_varlen_attention"}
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
