"""Pixel reconstruction: target gathering and the masked L1 loss."""

import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.pixel_reconstruction_head import (
    PixelReconstructionHead,
    PixelReconstructionHeadConfig,
    cell_pixels,
)
from olmoearth_pretrain.nn.pixel_targets import (
    gather_pixels,
    gather_token_pixel_targets,
    sample_pixel_offsets,
)

S2 = Modality.SENTINEL2_L2A.name
HR = Modality.HIGHRES.name
NAIP_10 = Modality.NAIP_10.name
SRTM = Modality.SRTM.name
assert Modality.HIGHRES.token_pixels is not None
TP: int = Modality.HIGHRES.token_pixels
B, T, D = 2, 3, 8
DEC, ENC, MISSING = (
    MaskValue.DECODER.value,
    MaskValue.ONLINE_ENCODER.value,
    MaskValue.MISSING.value,
)


def _all_tokens(h_p: int, w_p: int, t: int = T) -> torch.Tensor:
    return torch.cartesian_prod(
        torch.arange(B), torch.arange(h_p), torch.arange(w_p), torch.arange(t)
    )


@pytest.mark.parametrize("patch_size", [1, 2, 4, 5])
def test_ordinary_modality_target_is_the_drawn_pixel(patch_size: int) -> None:
    """[N, C, 1, 1] = the pixel gather_pixels keeps, for every (b, i, j, t)."""
    h_p = 3
    size = h_p * patch_size
    c = Modality.SENTINEL2_L2A.num_bands
    field = torch.randn(B, size, size, T, c)
    offsets = sample_pixel_offsets(B, (h_p, h_p), patch_size, torch.device("cpu"))
    index = _all_tokens(h_p, h_p)
    got = gather_token_pixel_targets(field, S2, index, offsets, patch_size, 1)
    assert got.shape == (index.shape[0], c, 1, 1)
    sample = MaskedOlmoEarthSample(
        sentinel2_l2a=field,
        sentinel2_l2a_mask=torch.zeros(B, size, size, T, 1),
        timestamps=torch.zeros(B, T, 3, dtype=torch.long),
    )
    want = gather_pixels(sample, offsets, patch_size).sentinel2_l2a
    assert want is not None
    b, i, j, t = index.unbind(1)
    assert torch.equal(got[:, :, 0, 0], want[b, i, j, t])
    if patch_size == 1:
        none = gather_token_pixel_targets(field, S2, index, None, patch_size, 1)
        assert torch.equal(none, got)


def test_finer_grid_modality_target_is_the_block() -> None:
    """naip_10 (4 pixels per 10 m): the 4 x 4 block under the drawn pixel."""
    factor = Modality.NAIP_10.image_tile_size_factor
    assert cell_pixels(NAIP_10, 16) == factor
    patch_size, h_p = 2, 2
    c = Modality.NAIP_10.num_bands
    size = h_p * patch_size * factor
    field = torch.randn(B, size, size, 1, c)
    offsets = sample_pixel_offsets(B, (h_p, h_p), patch_size, torch.device("cpu"))
    index = _all_tokens(h_p, h_p, 1)
    got = gather_token_pixel_targets(field, NAIP_10, index, offsets, patch_size, factor)
    assert got.shape == (index.shape[0], c, factor, factor)
    for n, (b, i, j, t) in enumerate(index.tolist()):
        r = (i * patch_size + int(offsets[b, i, j, 0])) * factor
        col = (j * patch_size + int(offsets[b, i, j, 1])) * factor
        want = field[b, r : r + factor, col : col + factor, t].permute(2, 0, 1)
        assert torch.equal(got[n], want)


@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 8])
def test_highres_target_is_the_drawn_cells_block(patch_size: int) -> None:
    """TP/2 x TP/2 samples across the drawn pixel's sub-square of the token."""
    h_p, k = 2, TP // 2
    assert cell_pixels(HR, k) == k
    field = torch.randn(B, h_p * TP, h_p * TP, T, 3)
    field[1, :TP, :TP, 0, 1] = MISSING_VALUE  # one band of one token
    field[1, 5, TP + 3, 2, 2] = MISSING_VALUE  # one pixel of another
    offsets = sample_pixel_offsets(B, (h_p, h_p), patch_size, torch.device("cpu"))
    index = _all_tokens(h_p, h_p)
    got = gather_token_pixel_targets(
        field, HR, index, None if patch_size == 1 else offsets, patch_size, k
    )
    assert got.shape == (index.shape[0], 3, k, k)
    for n, (b, i, j, t) in enumerate(index.tolist()):
        token = field[b, i * TP : (i + 1) * TP, j * TP : (j + 1) * TP, t]  # [TP,TP,C]
        token = token.permute(2, 0, 1)
        r, c = (0, 0) if patch_size == 1 else offsets[b, i, j].tolist()
        missing = (token == MISSING_VALUE).any(dim=(1, 2))
        assert (got[n][missing] == MISSING_VALUE).all()
        assert not (got[n][~missing] == MISSING_VALUE).any()
        if patch_size == 2:
            # Native: the stored k x k pixels of the drawn quadrant.
            want = token[:, r * k : (r + 1) * k, c * k : (c + 1) * k]
        elif patch_size == 1:
            want = torch.nn.functional.avg_pool2d(token[None], 2)[0]
        else:
            continue
        assert torch.allclose(got[n][~missing], want[~missing], atol=1e-5)
    if patch_size > 2:
        # A linear ramp is reproduced by bilinear sampling away from the token border.
        ramp = torch.arange(TP, dtype=torch.float32).view(1, 1, TP, 1, 1)
        field = ramp.expand(B, h_p, TP, h_p * TP, T * 3).reshape(
            B, h_p * TP, h_p * TP, T, 3
        )
        got = gather_token_pixel_targets(field, HR, index, offsets, patch_size, k)
        steps = (torch.arange(k) + 0.5) / k
        for n, (b, i, j, _t) in enumerate(index.tolist()):
            r = int(offsets[b, i, j, 0])
            want = ((r + steps) / patch_size * TP - 0.5).clamp(0, TP - 1)
            assert torch.allclose(got[n, 0, :, 0], want, atol=1e-4)


def _decoded(h_p: int, masks: dict[str, torch.Tensor]) -> TokensAndMasks:
    fields = {}
    for name, mask in masks.items():
        fields[name] = torch.randn(*mask.shape, D)
        fields[f"{name}_mask"] = mask
    return TokensAndMasks(**fields)


def test_loss_scores_only_decoder_tokens_and_valid_values() -> None:
    """Hand-computed L1: DECODER tokens only, missing values and bands dropped."""
    torch.manual_seed(0)
    patch_size, h_p, k = 2, 2, TP // 2
    head = PixelReconstructionHeadConfig(
        modalities=[S2, HR], weight=0.5, block_pixels=k
    ).build(embedding_dim=D, tokenization_config=None)
    assert head.weight == 0.5
    bandsets = Modality.SENTINEL2_L2A.bandsets_as_indices()
    assert set(head.heads) == {f"{S2}__{s}" for s in range(len(bandsets))} | {
        f"{HR}__0"
    }
    assert head.heads[f"{HR}__0"].out_features == 3 * k * k
    assert head.heads[f"{S2}__0"].out_features == len(bandsets[0])

    size = h_p * patch_size
    s2 = torch.randn(B, size, size, T, Modality.SENTINEL2_L2A.num_bands)
    hr = torch.randn(B, h_p * TP, h_p * TP, T, 3)
    s2_mask = torch.full((B, h_p, h_p, T, len(bandsets)), ENC)
    hr_mask = torch.full((B, h_p, h_p, T, 1), MISSING)
    s2_mask[0, 0, 1, 2, 0] = DEC
    s2_mask[1, 1, 0, 0, 1] = DEC
    hr_mask[0, 1, 1, 1, 0] = DEC
    hr_mask[1, 0, 0, 1, 0] = DEC  # all values missing: not scored
    hr[1, :TP, :TP, 1] = MISSING_VALUE
    hr[0, TP:, TP:, 1, 2] = MISSING_VALUE  # one band missing: two bands scored
    offsets = sample_pixel_offsets(B, (h_p, h_p), patch_size, torch.device("cpu"))
    # One S2 band of the second scored pixel is nodata.
    r1 = 1 * patch_size + int(offsets[1, 1, 0, 0])
    c1 = 0 * patch_size + int(offsets[1, 1, 0, 1])
    s2[1, r1, c1, 0, bandsets[1][0]] = MISSING_VALUE
    decoded = _decoded(h_p, {S2: s2_mask, HR: hr_mask})
    sample = MaskedOlmoEarthSample(
        sentinel2_l2a=s2,
        sentinel2_l2a_mask=torch.zeros(B, size, size, T, len(bandsets)),
        highres=hr,
        highres_mask=torch.zeros(B, h_p * TP, h_p * TP, T, 1),
        timestamps=torch.zeros(B, T, 3, dtype=torch.long),
    )
    loss, per_modality = head(decoded, sample, offsets, patch_size)

    assert decoded.sentinel2_l2a is not None and decoded.highres is not None
    r0 = 0 * patch_size + int(offsets[0, 0, 1, 0])
    c0 = 1 * patch_size + int(offsets[0, 0, 1, 1])
    pred0 = head.heads[f"{S2}__0"](decoded.sentinel2_l2a[0, 0, 1, 2, 0])
    want0 = (pred0 - s2[0, r0, c0, 2, bandsets[0]]).abs().mean()
    pred1 = head.heads[f"{S2}__1"](decoded.sentinel2_l2a[1, 1, 0, 0, 1])
    want1 = (pred1 - s2[1, r1, c1, 0, bandsets[1]]).abs()[1:].mean()
    r, c = offsets[0, 1, 1].tolist()
    block = hr[0, TP:, TP:, 1].permute(2, 0, 1)[
        :2, r * k : (r + 1) * k, c * k : (c + 1) * k
    ]
    pred_hr = head.heads[f"{HR}__0"](decoded.highres[0, 1, 1, 1, 0]).reshape(3, k, k)
    want_hr = (pred_hr[:2] - block).abs().mean()
    assert torch.allclose(per_modality[S2], (want0 + want1) / 2, atol=1e-5)
    assert torch.allclose(per_modality[HR], want_hr, atol=1e-5)
    assert torch.allclose(loss, (want0 + want1 + want_hr) / 3, atol=1e-5)

    loss.backward()
    weight_grad = head.heads[f"{HR}__0"].weight.grad
    assert weight_grad is not None
    # The missing band's outputs get no gradient.
    assert (weight_grad.reshape(3, k * k, D)[2] == 0).all()
    assert (weight_grad.reshape(3, k * k, D)[:2] != 0).any()


def test_loss_without_scored_tokens_is_zero_with_grad() -> None:
    """No DECODER token / modality absent: a zero that still backpropagates."""
    head = PixelReconstructionHead([S2, HR], embedding_dim=D)
    bandsets = Modality.SENTINEL2_L2A.bandsets_as_indices()
    decoded = _decoded(2, {S2: torch.full((B, 2, 2, T, len(bandsets)), ENC)})
    sample = MaskedOlmoEarthSample(
        sentinel2_l2a=torch.randn(B, 4, 4, T, Modality.SENTINEL2_L2A.num_bands),
        sentinel2_l2a_mask=torch.zeros(B, 4, 4, T, len(bandsets)),
        timestamps=torch.zeros(B, T, 3, dtype=torch.long),
    )
    loss, per_modality = head(decoded, sample, None, 1)
    assert loss == 0 and HR not in per_modality
    loss.backward()


def test_config_rejects_non_spatial_and_empty() -> None:
    """Only spatial modalities; at least one."""
    with pytest.raises(ValueError):
        PixelReconstructionHeadConfig(modalities=[])
    with pytest.raises(ValueError):
        PixelReconstructionHeadConfig(modalities=[Modality.LATLON.name])
