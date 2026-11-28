"""Tests for olmoearth_pretrain.nn.strata_losses."""

import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.strata_aux import EmaInvariancePredictor
from olmoearth_pretrain.nn.strata_losses import (
    ResidRecConfig,
    ResidRecHead,
    draw_time_blocks,
    mix_batch,
    mixup_targets,
    register_match_loss,
    resid_rec_loss,
    time_block_view,
)
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.masking import RandomTimeWithDecodeMaskingStrategy


def _sample(b: int = 2, hw: int = 4, t: int = 6) -> MaskedOlmoEarthSample:
    s2 = torch.rand(b, hw, hw, t, 12)
    mask = torch.full((b, hw, hw, t, 1), MaskValue.ONLINE_ENCODER.value)
    mask[:, :, :, -1] = MaskValue.MISSING.value
    s2[:, :, :, -1] = MISSING_VALUE
    wc = torch.rand(b, hw, hw, 1, 1)
    wc_mask = torch.full((b, hw, hw, 1, 1), MaskValue.DECODER.value)
    ts = torch.zeros(b, t, 3, dtype=torch.long)
    return MaskedOlmoEarthSample(
        timestamps=ts,
        sentinel2_l2a=s2,
        sentinel2_l2a_mask=mask,
        worldcover=wc,
        worldcover_mask=wc_mask,
    )


def test_ccos_penalises_a_position_independent_grid() -> None:
    torch.manual_seed(0)
    predictor = EmaInvariancePredictor(8, 16)
    target = torch.randn(2, 32, 8)
    collapsed = torch.randn(2, 1, 8).expand(2, 32, 8)
    loss, _ = register_match_loss(predictor, collapsed, target, None, "ccos", 32, 0.1)
    assert abs(loss.item() - 1.0) < 1e-3
    loss_cos, _ = register_match_loss(predictor, target, target, None, "cos", 32, 0.1)
    assert torch.isfinite(loss_cos)


def test_register_match_respects_valid() -> None:
    predictor = EmaInvariancePredictor(8, 16)
    student = torch.randn(1, 10, 8)
    valid = torch.zeros(1, 10, dtype=torch.bool)
    valid[0, :3] = True
    _, metrics = register_match_loss(predictor, student, student, valid, "ccos", 8, 0.1)
    assert metrics["cells_per_sample"].item() == 3


def test_time_blocks_are_contiguous_present_spans() -> None:
    present = torch.tensor([[True] * 6, [True, False, True, True, False, True]])
    for _ in range(20):
        hide = draw_time_blocks(present, 1, 4)
        for b in range(2):
            steps = torch.nonzero(present[b]).flatten().tolist()
            hidden = [i for i, s in enumerate(steps) if hide[b, s]]
            assert 1 <= len(hidden) <= min(4, len(steps) - 1)
            assert hidden == list(range(hidden[0], hidden[0] + len(hidden)))
            assert not (hide[b] & ~present[b]).any()


def test_time_block_view_masks() -> None:
    batch = _sample()
    view, hide = time_block_view(batch, {"worldcover"}, 1, 2)
    mask = view.sentinel2_l2a_mask
    assert (mask[:, :, :, -1] == MaskValue.MISSING.value).all()
    for b in range(2):
        for t in range(5):
            expected = (
                MaskValue.TARGET_ENCODER_ONLY.value
                if hide[b, t]
                else MaskValue.ONLINE_ENCODER.value
            )
            assert (mask[b, :, :, t] == expected).all()
    assert torch.equal(view.worldcover_mask, batch.worldcover_mask)


def test_mix_batch_and_targets() -> None:
    torch.manual_seed(0)
    batch = _sample(hw=8)
    mixed, share, has_vis, shift = mix_batch(batch, 2, (4, 4), {"worldcover"})
    assert shift == (2, 2)
    assert share.shape == (2, 4, 4) and has_vis.all()
    assert ((share >= 0) & (share <= 1)).all()
    # Every mixed pixel comes from the pixel itself or its partner 4 px away.
    x, rolled = batch.sentinel2_l2a, torch.roll(batch.sentinel2_l2a, (4, 4), (1, 2))
    same = (mixed.sentinel2_l2a == x) | (mixed.sentinel2_l2a == rolled)
    assert same.all()
    regs = torch.randn(2, 8, 8, 5)
    targets, share_r = mixup_targets(regs, share, shift, patch_size=2, latent_stride=1)
    assert targets.shape == regs.shape and share_r.shape == (2, 8, 8)
    full = torch.ones_like(share)
    same_t, _ = mixup_targets(regs, full, shift, 2, 1)
    assert torch.allclose(
        same_t, torch.nn.functional.normalize(regs, dim=-1), atol=1e-5
    )


def test_resid_rec_loss_targets_temporal_residual() -> None:
    batch = _sample(hw=4, t=6)
    d = 8
    tokens = torch.randn(2, 4, 4, 6, 1, d)
    dmask = torch.full((2, 4, 4, 6, 1), MaskValue.DECODER.value)
    decoded = TokensAndMasks(sentinel2_l2a=tokens, sentinel2_l2a_mask=dmask)
    head = ResidRecHead(d, {"sentinel2_l2a__0": 12})
    for p in head.parameters():
        torch.nn.init.zeros_(p)
    config = ResidRecConfig(modalities=("sentinel2_l2a",), target_scale=1.0)
    tokenization = TokenizationConfig(
        overrides={
            "sentinel2_l2a": ModalityTokenization(
                band_groups=[list(Modality.SENTINEL2_L2A.band_order)]
            )
        }
    )
    loss, metrics = resid_rec_loss(head, config, decoded, batch, None, 1, tokenization)
    x = batch.sentinel2_l2a[:, :, :, :5]
    expected = (x - x.mean(3, keepdim=True)).abs().mean()
    assert torch.allclose(loss, expected, atol=1e-5)
    assert metrics["resid_rec/sentinel2_l2a_0_tokens"].item() == 2 * 16 * 5


def test_time_block_masking_option() -> None:
    strategy = RandomTimeWithDecodeMaskingStrategy(time_block=[1, 3])
    for _ in range(20):
        enc, dec = strategy._split_timestamps(torch.tensor([0, 1, 3, 4, 8, 9]))
        assert 1 <= len(dec) <= 3 and len(enc) + len(dec) == 6
        steps = [0, 1, 3, 4, 8, 9]
        pos = [steps.index(t) for t in dec.tolist()]
        assert pos == list(range(pos[0], pos[0] + len(pos)))
