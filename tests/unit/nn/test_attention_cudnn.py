"""Attention.prefer_cudnn_attention: same results as the default SDPA dispatch."""

import pytest
import torch

from olmoearth_pretrain.nn.attention import Attention


def _padded_batch(
    b: int, n: int, dim: int, device: str, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens and a (B, N) key mask with a few padded tokens per sample."""
    torch.manual_seed(0)
    x = torch.randn(b, n, dim, device=device, dtype=dtype)
    lengths = torch.tensor([n, n - 3, n - 7, n - 1][:b], device=device)
    mask = torch.arange(n, device=device)[None] < lengths[:, None]
    return x, mask


def _run(attn: Attention, x: torch.Tensor, mask: torch.Tensor, prefer: bool):  # noqa: ANN202
    attn.prefer_cudnn_attention = prefer
    attn.zero_grad()
    x = x.detach().clone().requires_grad_(True)
    out = attn(x, attn_mask=mask)
    out.float().square().sum().backward()
    grads = {n: p.grad.detach().clone() for n, p in attn.named_parameters()}
    return out.detach(), x.grad.detach(), grads


def test_prefer_cudnn_attention_defaults_off() -> None:
    """The preference is opt-in."""
    assert Attention(dim=64, num_heads=4).prefer_cudnn_attention is False


def test_prefer_cudnn_attention_cpu_falls_back_exactly() -> None:
    """On CPU cuDNN is unavailable, so the flag must change nothing."""
    attn = Attention(dim=64, num_heads=4)
    x, mask = _padded_batch(4, 16, 64, "cpu", torch.float32)
    out_a, gx_a, g_a = _run(attn, x, mask, prefer=False)
    out_b, gx_b, g_b = _run(attn, x, mask, prefer=True)
    assert torch.equal(out_a, out_b)
    assert torch.equal(gx_a, gx_b)
    for name in g_a:
        assert torch.equal(g_a[name], g_b[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_prefer_cudnn_attention_gpu_matches_default() -> None:
    """With cuDNN available, outputs and gradients match within bf16 rounding."""
    attn = Attention(dim=768, num_heads=12).cuda().to(torch.bfloat16)
    x, mask = _padded_batch(4, 64, 768, "cuda", torch.bfloat16)
    out_a, gx_a, g_a = _run(attn, x, mask, prefer=False)
    out_b, gx_b, g_b = _run(attn, x, mask, prefer=True)
    # Padded query rows are not used downstream; compare real tokens only.
    real = mask[:, :, None]
    torch.testing.assert_close(
        out_b.float() * real, out_a.float() * real, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        gx_b.float() * real, gx_a.float() * real, atol=5e-2, rtol=5e-2
    )
    for name in g_a:
        rel = (g_b[name].float() - g_a[name].float()).norm() / g_a[name].float().norm()
        assert rel < 0.05, (name, rel.item())
