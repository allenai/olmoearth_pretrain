"""Unit tests for :class:`MeanPooler` (FT-efficient arms MP8 / MP6)."""

import pytest
import torch

from olmoearth_pretrain.nn.flexi_vit import AttentionPoolerConfig, MeanPooler
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHeadConfig,
)


def _hand_mean(
    tokens: torch.Tensor, cell: torch.Tensor, visible: torch.Tensor, num_cells: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b, _, d = tokens.shape
    means = torch.zeros(b, num_cells, d)
    valid = torch.zeros(b, num_cells, dtype=torch.bool)
    for i in range(b):
        for c in range(num_cells):
            sel = visible[i] & (cell[i] == c)
            if sel.any():
                means[i, c] = tokens[i, sel].mean(0)
                valid[i, c] = True
    return means, valid


def test_masked_cell_mean_matches_hand_computation() -> None:
    """Means over visible tokens of each cell; -1 (non-spatial) tokens never count."""
    g = torch.Generator().manual_seed(0)
    b, n, d, cells = 3, 40, 5, 6
    tokens = torch.randn(b, n, d, generator=g)
    cell = torch.randint(-1, cells, (b, n), generator=g)
    visible = torch.rand(b, n, generator=g) < 0.5
    visible[1] = False  # a sample with no visible token at all
    tokens[~visible] = float("nan")  # hidden garbage must not leak in
    means, valid = MeanPooler.masked_cell_mean(tokens, cell, visible, cells)
    want_means, want_valid = _hand_mean(tokens, cell, visible, cells)
    assert torch.equal(valid, want_valid)
    assert not valid[1].any()
    assert torch.isfinite(means).all()
    torch.testing.assert_close(means, want_means)


def test_forward_shapes_norm_and_student() -> None:
    """Grid tokens = LayerNorm(mean); student = detached Linear on them; lqps = ps only."""
    pooler = AttentionPoolerConfig(
        pooler_dim=8, mean_pool=True, student_dims=[4, 2], student_output_norm=True
    ).build(
        encoder_embedding_size=8,
        encoder_num_heads=2,
        mlp_ratio=1.0,
        position_encoding="rope",
        rope_base=100.0,
        qk_norm=False,
    )
    assert isinstance(pooler, MeanPooler)
    assert [n for n, _ in pooler.named_parameters()] == [
        "norm.weight",
        "norm.bias",
        "student.0.weight",
        "student.0.bias",
        "student.1.weight",
        "student.1.bias",
    ]
    g = torch.Generator().manual_seed(1)
    tokens = torch.randn(2, 12, 8, generator=g, requires_grad=True)
    cell = torch.arange(12).remainder(6).expand(2, -1)
    visible = torch.ones(2, 12, dtype=torch.bool)
    visible[0, :6] = False
    loc, pos, student, valid = pooler(tokens, cell, visible, (2, 3), 4, 1.0)
    assert loc.shape == (2, 2, 3, 8) and pos.shape == (2, 6, 2)
    assert student is not None and student.shape == (2, 2, 3, 4)
    assert valid.all()
    want = pooler.norm(torch.stack([tokens[0, 6:], tokens[1].view(2, 6, 8).mean(0)]))
    torch.testing.assert_close(loc, want.view(2, 2, 3, 8))
    student.sum().backward()
    assert tokens.grad is None  # the student input is detached
    with pytest.raises(ValueError, match="location_query_patch_size"):
        pooler(tokens, cell, visible, (2, 3), 4, 1.0, location_query_patch_size=1)
    with pytest.raises(ValueError, match="pooler_dim"):
        MeanPooler(encoder_embedding_size=8, pooler_dim=16)


def test_distillation_skips_invalid_cells_and_handles_none_valid() -> None:
    """Invalid cells do not change the loss; zero valid cells give a finite zero loss."""
    head = LocationTokenDistillationHeadConfig(
        back_projection_hidden=4, gram_max_tokens=10_000
    ).build(pooler_dim=8, student_dims=[4, 2])
    g = torch.Generator().manual_seed(2)
    teacher = torch.randn(2, 6, 8, generator=g)
    student = torch.randn(2, 6, 4, generator=g, requires_grad=True)
    valid = torch.rand(2, 6, generator=g) < 0.6
    valid[0, 0] = True
    loss, metrics = head(teacher, student, valid=valid)
    noisy_teacher = teacher + 100.0 * (~valid)[..., None]
    noisy_student = (student + 100.0 * (~valid)[..., None]).detach()
    loss2, _ = head(noisy_teacher, noisy_student, valid=valid)
    torch.testing.assert_close(loss, loss2)
    # equals the loss over the valid tokens alone
    loss3, _ = head(teacher[valid][None], student[valid][None].detach())
    torch.testing.assert_close(loss, loss3)

    none_valid = torch.zeros_like(valid)
    zero, zmetrics = head(teacher, student, valid=none_valid)
    assert zero.item() == 0.0 and torch.isfinite(zero)
    assert zmetrics.keys() == metrics.keys()
    zero.backward()
    assert student.grad is not None and torch.all(student.grad == 0)
    assert all(p.grad is not None for p in head.parameters())
