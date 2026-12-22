"""Round-4 FTD fine-tuning knobs (evals/finetune/r4d_features.py)."""

import torch
import torch.nn as nn

from olmoearth_pretrain.evals.finetune.r4d_features import (
    L2SP,
    random_transpose,
    restore_drop_path,
    set_linear_drop_path,
    split_head_groups,
)
from olmoearth_pretrain.evals.finetune.train import llrd_param_groups, random_flip
from olmoearth_pretrain.nn.attention import DropPath
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample


def _sample(b: int = 64, h: int = 6) -> tuple[MaskedOlmoEarthSample, torch.Tensor]:
    x = torch.arange(b * h * h * 2 * 3, dtype=torch.float32).view(b, h, h, 2, 3)
    mask = torch.zeros(b, h, h, 2, 1)
    ts = torch.zeros(b, 2, 3, dtype=torch.long)
    masked = MaskedOlmoEarthSample.from_dict(
        {"sentinel2_l2a": x, "sentinel2_l2a_mask": mask, "timestamps": ts}
    )
    label = x[..., 0, 0].clone()  # dense label = the imagery's first channel
    return masked, label


def test_transpose_moves_label_with_image_and_keeps_center() -> None:
    """Label follows the image; the center pixel stays put."""
    torch.manual_seed(0)
    masked, label = _sample()
    out, lab = random_transpose(masked, label)
    x = out.sentinel2_l2a
    assert torch.equal(lab, x[..., 0, 0])
    assert not torch.equal(x, masked.sentinel2_l2a)
    c = x.shape[1] // 2
    assert torch.equal(x[:, c, c], masked.sentinel2_l2a[:, c, c])
    assert torch.equal(out.timestamps, masked.timestamps)


def test_flips_plus_transpose_reach_all_eight_symmetries() -> None:
    """Flips + transpose produce exactly the 8 symmetries of the square."""
    torch.manual_seed(0)
    h = 4
    img = torch.arange(h * h, dtype=torch.float32).view(h, h)
    b = 512
    x = img.expand(b, h, h).reshape(b, h, h, 1, 1).clone()
    masked = MaskedOlmoEarthSample.from_dict(
        {"sentinel2_l2a": x, "timestamps": torch.zeros(b, 1, 3, dtype=torch.long)}
    )
    label = x[..., 0, 0].clone()
    m, lab = random_flip(masked, label)
    m, lab = random_transpose(m, lab)
    seen = {tuple(v.flatten().tolist()) for v in m.sentinel2_l2a[..., 0, 0]}
    d4 = set()
    for k in range(4):
        r = torch.rot90(img, k)
        d4.add(tuple(r.flatten().tolist()))
        d4.add(tuple(r.flip(0).flatten().tolist()))
    assert seen == d4
    assert torch.equal(lab, m.sentinel2_l2a[..., 0, 0])


def test_non_square_batch_unchanged() -> None:
    """A non-square batch is returned unchanged."""
    x = torch.zeros(2, 4, 6, 1, 1)
    masked = MaskedOlmoEarthSample.from_dict(
        {"sentinel2_l2a": x, "timestamps": torch.zeros(2, 1, 3, dtype=torch.long)}
    )
    out, _ = random_transpose(masked, torch.zeros(2))
    assert out.sentinel2_l2a.shape == x.shape


class _Blk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.drop_path = DropPath(0.1)


class _Enc(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Blk() for _ in range(4)])
        self.patch_embeddings = nn.Linear(3, 3)


class _FT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Enc()
        self._head = nn.Linear(3, 2)


def test_linear_drop_path_and_restore() -> None:
    """Linear drop-path rates per block, and the old modules come back."""
    enc = _Enc()
    old = set_linear_drop_path(enc, 0.2)
    assert isinstance(enc.blocks[0].drop_path, nn.Identity)
    rates = [b.drop_path.drop_prob for b in enc.blocks[1:]]
    assert [round(r, 6) for r in rates] == [round(0.2 * i / 3, 6) for i in (1, 2, 3)]
    restore_drop_path(enc, old)
    assert all(b.drop_path.drop_prob == 0.1 for b in enc.blocks)


def test_split_head_groups() -> None:
    """Head gets its own LR group; backbone LLRD LRs unchanged; decay override."""
    ft = _FT()
    groups = llrd_param_groups(ft, 1e-4, 0.65)
    out = split_head_groups(groups, ft, 10.0, 0.0)
    head = out[-1]
    assert {id(p) for p in head["params"]} == {id(p) for p in ft._head.parameters()}
    assert abs(head["lr"] - 1e-3) < 1e-12
    assert "weight_decay" not in head
    assert all(g["weight_decay"] == 0.0 for g in out[:-1])
    n_all = sum(len(g["params"]) for g in out)
    assert n_all == len(list(ft.parameters()))
    # LLRD LRs of the backbone groups are unchanged
    before = {id(p): g["lr"] for g in groups for p in g["params"]}
    for g in out[:-1]:
        for p in g["params"]:
            assert before[id(p)] == g["lr"]
    keep = split_head_groups(groups, ft, 10.0, None)
    assert all("weight_decay" not in g for g in keep)


def test_l2sp_grad_matches_autograd_penalty() -> None:
    """L2-SP gradient equals autograd of alpha/2 ||w - w0||^2 on the backbone."""
    torch.manual_seed(0)
    ft = _FT()
    l2sp = L2SP(ft, 0.1)
    with torch.no_grad():
        for p in ft.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    params = [p for n, p in ft.named_parameters() if not n.startswith("_head.")]
    pen = 0.05 * sum(((p - r) ** 2).sum() for p, r in zip(params, l2sp.ref))
    g_ref = torch.autograd.grad(pen, params)
    for p in ft.parameters():
        p.grad = torch.zeros_like(p)
    l2sp.add_grad(log=True)
    for p, g in zip(params, g_ref):
        assert torch.allclose(p.grad, g, atol=1e-7)
    assert all(torch.count_nonzero(p.grad) == 0 for p in ft._head.parameters())
