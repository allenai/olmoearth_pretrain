"""Multi-task intermediate FT helpers and the round-4 FT schedule options (2026-12-21)."""

import torch
from torch import nn

from olmoearth_pretrain.evals.finetune.multitask import (
    multitask_param_groups,
    task_order,
)


def test_task_order_is_balanced() -> None:
    """Every task gets the same number of steps (up to one cycle's remainder)."""
    order = task_order(8, 803, seed=1)
    assert len(order) == 803
    counts = [order.count(t) for t in range(8)]
    assert max(counts) - min(counts) <= 1
    # each full cycle visits every task once
    for i in range(0, 800, 8):
        assert sorted(order[i : i + 8]) == list(range(8))
    assert order != task_order(8, 803, seed=2)


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embeddings = nn.Linear(2, 2)
        self.blocks = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])
        self.norm = nn.LayerNorm(2)


class _FT(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self._head = nn.Linear(2, 5)


def test_multitask_param_groups_cover_every_param_once() -> None:
    """Shared backbone params get LLRD LRs once; every head trains at the full LR."""
    backbone = _Backbone()
    fts = [_FT(backbone) for _ in range(3)]
    groups = multitask_param_groups(fts, lr=1.0, llrd_decay=0.5)  # type: ignore[arg-type]
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    expected = {id(p) for ft in fts for p in ft.parameters()}
    assert set(ids) == expected
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert lr_of[id(backbone.patch_embeddings.weight)] == 0.5**3
    assert lr_of[id(backbone.blocks[2].weight)] == 0.5
    assert lr_of[id(backbone.norm.weight)] == 1.0
    for ft in fts:
        assert lr_of[id(ft._head.weight)] == 1.0
    opt = torch.optim.AdamW(groups)
    assert len(opt.param_groups) == len(groups)
