"""FT recipe flags (2026-12-09): linear drop path, cosine schedule, center-mode conv head."""

import math

import pytest
import torch
import torch.nn as nn

from olmoearth_pretrain.evals.datasets.configs import TaskType
from olmoearth_pretrain.evals.finetune.conv_skip_head import CENTER_CROP, ConvSkipHead
from olmoearth_pretrain.evals.finetune.train import (
    cosine_with_warmup,
    set_linear_drop_path,
)
from olmoearth_pretrain.nn.attention import DropPath


class _Blk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.drop_path = DropPath(0.1)


class _Backbone(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Blk() for _ in range(n)])


def test_set_linear_drop_path_rates() -> None:
    """Block i of 12 gets 0.1 * i / 11; block 0 has no drop path."""
    bb = _Backbone(12)
    set_linear_drop_path(bb, 0.1)
    assert isinstance(bb.blocks[0].drop_path, nn.Identity)
    rates = [b.drop_path.drop_prob for b in bb.blocks[1:]]
    assert rates == pytest.approx([0.1 * i / 11 for i in range(1, 12)])
    assert rates[-1] == pytest.approx(0.1)


def test_cosine_with_warmup() -> None:
    """Linear warmup to 1, cosine to 0, and per-group base LRs kept under LambdaLR."""
    fn = cosine_with_warmup(total_steps=100, warmup_steps=5)
    assert fn(0) == pytest.approx(0.2)
    assert fn(4) == pytest.approx(1.0)
    assert fn(5) == pytest.approx(1.0)
    assert fn(5 + 95 // 2) == pytest.approx(0.5 * (1 + math.cos(math.pi * 47 / 95)))
    assert fn(100) == pytest.approx(0.0, abs=1e-9)
    assert fn(150) == pytest.approx(0.0, abs=1e-9)
    # LambdaLR scales every LLRD group's own base LR by the same multiplier.
    p1, p2 = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW(
        [{"params": [p1], "lr": 1e-4}, {"params": [p2], "lr": 1e-5}]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, fn)
    for _ in range(5):
        opt.step()
        sched.step()
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([1e-4, 1e-5])


class _Stem(nn.Module):
    """Fixed per-pixel features (B, C_s, H, W) for the head tests."""

    def __init__(self, feats: torch.Tensor) -> None:
        super().__init__()
        self.feats = feats

    def forward(self, batch: object) -> torch.Tensor:
        return self.feats


def test_conv_head_center_mode_matches_dense_center() -> None:
    """Center mode equals the dense head on the 5x5 crop around the center pixel.

    The center token is broadcast over the crop and the logits are read at its center
    (GroupNorm statistics are over the crop, so it is not the dense head on the full map).
    """
    torch.manual_seed(0)
    b, d, c_s, h, w, n_cls = 2, 16, 8, 12, 10, 3
    head = ConvSkipHead(in_dim=d, num_classes=n_cls, token_dim=8, fuse_dim=16).eval()
    feats = torch.randn(b, c_s, h, w)
    stem = _Stem(feats)
    tok = torch.randn(b, d)
    out = head(tok, batch=None, stem=stem)  # type: ignore[arg-type]
    assert out.shape == (b, n_cls)
    r = CENTER_CROP // 2
    crop = feats[:, :, h // 2 - r : h // 2 + r + 1, w // 2 - r : w // 2 + r + 1]
    grid = tok[:, None, None, :].expand(b, CENTER_CROP, CENTER_CROP, d)
    dense = head(grid, batch=None, stem=_Stem(crop))  # type: ignore[arg-type]
    assert dense.shape == (b, n_cls, CENTER_CROP, CENTER_CROP)
    torch.testing.assert_close(out, dense[:, :, r, r])
    assert CENTER_CROP == 5


def test_conv_head_center_mode_at_border_pads() -> None:
    """Tiny inputs (smaller than the crop) still work: the crop is zero-padded."""
    head = ConvSkipHead(in_dim=4, num_classes=2, token_dim=4, fuse_dim=8).eval()
    out = head(torch.randn(3, 4), batch=None, stem=_Stem(torch.randn(3, 8, 1, 1)))  # type: ignore[arg-type]
    assert out.shape == (3, 2)


def test_backbone_with_head_allows_center_convskip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Convskip is accepted for center-token classification and emits (B, C) logits."""
    from olmoearth_pretrain.evals.finetune import model as ft_model
    from olmoearth_pretrain.evals.finetune.model import BackboneWithHead

    monkeypatch.setattr(ft_model, "get_eval_wrapper", lambda *a, **k: None)

    class _Enc(nn.Module):
        def forward(self, *a: object, **k: object) -> None:
            raise AssertionError("not called")

    with pytest.raises(ValueError):
        BackboneWithHead(
            _Enc(),
            task_type=TaskType.CLASSIFICATION,
            patch_size=8,
            pooling_type="mean",
            num_classes=3,
            head_type="convskip",
        )
    ft = BackboneWithHead(
        _Enc(),
        task_type=TaskType.CLASSIFICATION,
        patch_size=8,
        pooling_type="mean",
        num_classes=3,
        head_type="convskip",
        use_center_token=True,
    )
    assert not ft.pixel_space_output


def test_summary_stem_ignores_missing_timesteps() -> None:
    """SummaryConvStem: (B, out_dim, H, W); values at missing timesteps do not matter."""
    from olmoearth_pretrain.datatypes import MaskValue
    from olmoearth_pretrain.evals.finetune.conv_skip_head import SummaryConvStem
    from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample

    torch.manual_seed(0)
    b, h, w, t, c = 2, 6, 6, 4, 3
    x = torch.randn(b, h, w, t, c)
    mask = torch.full((b, h, w, t, 1), MaskValue.ONLINE_ENCODER.value)
    mask[:, :, :, -1] = MaskValue.MISSING.value
    ts = torch.zeros(b, t, 3, dtype=torch.long)
    stem = SummaryConvStem(out_dim=16, hidden=8).eval()
    s1 = MaskedOlmoEarthSample(timestamps=ts, sentinel2_l2a=x, sentinel2_l2a_mask=mask)
    out1 = stem(s1)
    assert out1.shape == (b, 16, h, w)
    x2 = x.clone()
    x2[:, :, :, -1] = 100.0
    s2 = MaskedOlmoEarthSample(timestamps=ts, sentinel2_l2a=x2, sentinel2_l2a_mask=mask)
    torch.testing.assert_close(stem(s2), out1)
