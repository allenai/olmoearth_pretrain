"""Tests for the sub-patch offset loss."""

import torch
from einops import rearrange, reduce

from olmoearth_pretrain.train.subpatch_offset_loss import subpatch_offset_loss


def test_subpatch_offset_loss_sees_a_column_offset_only() -> None:
    """Random tokens score near 0; an odd-column offset scores high."""
    torch.manual_seed(0)
    z = torch.randn(8, 16, 16, 32)
    assert subpatch_offset_loss(z.flatten(1, 2), (8, 8), 2).item() < 0.01
    z[:, :, 1::2] += 1.0
    assert subpatch_offset_loss(z.flatten(1, 2), (8, 8), 2).item() > 0.1


def test_subpatch_offset_loss_gradient_shrinks_the_offset() -> None:
    """Descending the loss reduces the offset."""
    torch.manual_seed(0)
    offset = torch.ones(32, requires_grad=True)
    z = torch.randn(4, 8, 8, 32)
    odd = (torch.arange(8) % 2).float()[None, None, :, None]
    subpatch_offset_loss((z + odd * offset).flatten(1, 2), (4, 4), 2).backward()
    assert offset.grad is not None and (offset.grad > 0).all()


def test_subpatch_offset_loss_matches_its_einops_form() -> None:
    """Same value as written with einops.reduce (which the compiled graph avoids)."""
    torch.manual_seed(0)
    tokens = torch.randn(4, 8 * 8, 16)
    z = rearrange(tokens, "b (h i w j) d -> b h i w j d", h=4, i=2, w=4, j=2)
    overall_mean = reduce(z, "b h i w j d -> d", "mean")
    offset_means = reduce(z, "b h i w j d -> i j d", "mean")
    between = reduce((offset_means - overall_mean) ** 2, "i j d -> i j", "sum").mean()
    total = reduce((z - overall_mean) ** 2, "b h i w j d -> b h i w j", "sum").mean()
    torch.testing.assert_close(
        subpatch_offset_loss(tokens, (4, 4), 2), between / total, rtol=0, atol=1e-6
    )
