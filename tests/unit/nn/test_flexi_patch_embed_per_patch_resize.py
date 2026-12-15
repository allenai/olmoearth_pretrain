"""FlexiPatchEmbed ``per_patch_resize``: no pixel outside a patch reaches its embedding.

Below the base patch size the default embed resizes the whole image before patchifying,
so the interpolation kernel reads across patch borders and masked neighbours' pixels
leak into visible tokens. These tests pin the opt-in per-patch resize, and that the
default (what the released weights were trained with) is unchanged.
"""

from collections.abc import Iterator

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchEmbed
from olmoearth_pretrain.nn.flexi_vit import Encoder, EncoderConfig

S2 = Modality.SENTINEL2_L2A.name
LATLON = Modality.LATLON.name
ONLINE = MaskValue.ONLINE_ENCODER.value
DECODER = MaskValue.DECODER.value


@pytest.fixture(autouse=True)
def _fp32_matmul_highest() -> Iterator[None]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _embed(
    hidden: list[int] | None = None,
    linear: bool = True,
    per_patch_resize: bool = True,
) -> FlexiPatchEmbed:
    torch.manual_seed(0)
    return FlexiPatchEmbed(
        modality_spec=Modality.SENTINEL2_L2A,
        base_patch_size_at_16=8,
        in_chans=4,
        embedding_size=16,
        use_linear_patch_embed=linear,
        patch_embed_hidden_sizes=hidden if linear else None,
        per_patch_resize=per_patch_resize,
    )


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("hidden,linear", [(None, True), ([8], True), (None, False)])
def test_perturbing_one_patch_changes_only_that_token(
    ps: int, hidden: list[int] | None, linear: bool
) -> None:
    """+100 on one patch of one timestep changes that token's embedding and no other."""
    embed = _embed(hidden, linear)
    torch.manual_seed(1)
    x = torch.randn(2, 4 * ps, 4 * ps, 3, 4)  # [b, h, w, t, c], 4x4 tokens
    y = x.clone()
    i, j, t = 1, 2, 1
    y[0, i * ps : (i + 1) * ps, j * ps : (j + 1) * ps, t] += 100.0
    a = embed(x, patch_size=ps)
    b = embed(y, patch_size=ps)
    assert a.shape == (2, 4, 4, 3, 16)
    changed = (a != b).any(-1)
    want = torch.zeros_like(changed)
    want[0, i, j, t] = True
    assert torch.equal(changed, want)


def test_native_patch_size_is_unchanged() -> None:
    """At the base patch size there is no resize: plain patchify + projection."""
    embed = _embed([8])
    torch.manual_seed(2)
    x = torch.randn(2, 16, 16, 2, 4)
    out = embed(x, patch_size=8)
    torch.testing.assert_close(out, embed(x))
    xp = rearrange(x, "b h w t c -> (b t) c h w")
    ref = embed._project_linear(xp, 2, 2, 2, True, 2)
    assert torch.equal(out, embed.norm(ref))


def test_per_patch_resize_matches_resizing_each_patch() -> None:
    """The batched per-patch resize equals interpolating every patch separately."""
    embed = _embed()
    torch.manual_seed(3)
    x = torch.randn(3, 4, 8, 12)  # [n, c, H, W], ps 4 -> 2x3 patches
    got = embed._resize_per_patch(x, (4, 4))
    assert got.shape == (3, 4, 16, 24)
    for i in range(2):
        for j in range(3):
            patch = x[:, :, i * 4 : (i + 1) * 4, j * 4 : (j + 1) * 4]
            want = F.interpolate(patch, size=(8, 8), mode="bicubic", antialias=True)
            torch.testing.assert_close(
                got[:, :, i * 8 : (i + 1) * 8, j * 8 : (j + 1) * 8], want
            )


def test_default_is_the_whole_image_resize() -> None:
    """Without the flag the embed resizes the whole image, so neighbours do change."""
    assert (
        FlexiPatchEmbed(
            modality_spec=Modality.SENTINEL2_L2A,
            base_patch_size_at_16=8,
            in_chans=4,
            embedding_size=16,
        ).per_patch_resize
        is False
    )
    embed = _embed(per_patch_resize=False)
    torch.manual_seed(4)
    x = torch.randn(1, 16, 16, 1, 4)
    xp = rearrange(x, "b h w t c -> (b t) c h w")
    resized = F.interpolate(xp, size=(32, 32), mode="bicubic", antialias=True)
    want = embed(rearrange(resized, "b c h w -> b h w 1 c"), patch_size=8)
    torch.testing.assert_close(embed(x, patch_size=4), want)
    y = x.clone()
    y[0, 4:8, 8:12] += 100.0
    changed = (embed(x, patch_size=4) != embed(y, patch_size=4)).any(-1)
    assert changed.sum() > 1


def _encoder(per_patch_resize: bool = True) -> Encoder:
    torch.manual_seed(0)
    return EncoderConfig(
        supported_modality_names=[S2, LATLON],
        embedding_size=16,
        depth=2,
        num_heads=2,
        mlp_ratio=1.0,
        max_sequence_length=12,
        drop_path=0.0,
        max_patch_size=8,
        min_patch_size=1,
        spatial_pos_encoding="rope",
        per_patch_resize=per_patch_resize,
    ).build()


def _batch(ps: int, b: int = 2, t: int = 2, n: int = 4) -> MaskedOlmoEarthSample:
    """Patch-consistent random masks (per token cell, timestep and band set)."""
    g = torch.Generator().manual_seed(7)
    hw = n * ps
    nb = len(Modality.SENTINEL2_L2A.band_sets)
    cell = torch.where(torch.rand(b, n, n, t, nb, generator=g) < 0.5, ONLINE, DECODER)
    mask = cell.repeat_interleave(ps, 1).repeat_interleave(ps, 2).float()
    return MaskedOlmoEarthSample(
        timestamps=torch.cat(
            [
                torch.randint(1, 25, (b, t, 1), generator=g),
                torch.randint(0, 12, (b, t, 1), generator=g),
                torch.full((b, t, 1), 2021),
            ],
            -1,
        ),
        sentinel2_l2a=torch.randn(b, hw, hw, t, 12, generator=g),
        sentinel2_l2a_mask=mask,
        latlon=torch.randn(b, 2, generator=g),
        latlon_mask=torch.full((b, 1), ONLINE, dtype=torch.float32),
    )


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_hidden_inputs_do_not_leak_into_the_encoder(ps: int) -> None:
    """+100 on every hidden S2 value leaves every visible encoder output bit-identical."""
    encoder = _encoder().eval()
    batch = _batch(ps)
    mask = batch.sentinel2_l2a_mask
    assert mask is not None
    noise = torch.zeros_like(batch.sentinel2_l2a)
    for s, bands in enumerate(Modality.SENTINEL2_L2A.bandsets_as_indices()):
        noise[..., bands] = 100.0 * (mask[..., s : s + 1] != ONLINE)
    assert noise.any()
    noisy = batch._replace(sentinel2_l2a=batch.sentinel2_l2a + noise)
    with torch.no_grad():
        a = encoder(batch, patch_size=ps, input_res=10)["tokens_and_masks"]
        b = encoder(noisy, patch_size=ps, input_res=10)["tokens_and_masks"]
    visible = getattr(a, f"{S2}_mask") == ONLINE
    assert visible.any()
    assert torch.equal(getattr(a, S2)[visible], getattr(b, S2)[visible])


def test_default_encoder_leaks_below_the_base_patch_size() -> None:
    """The default whole-image resize lets hidden pixels move visible tokens at ps 4."""
    assert EncoderConfig(supported_modality_names=[S2]).per_patch_resize is False
    encoder = _encoder(per_patch_resize=False).eval()
    ps = 4
    batch = _batch(ps)
    mask = batch.sentinel2_l2a_mask
    assert mask is not None
    noise = torch.zeros_like(batch.sentinel2_l2a)
    for s, bands in enumerate(Modality.SENTINEL2_L2A.bandsets_as_indices()):
        noise[..., bands] = 100.0 * (mask[..., s : s + 1] != ONLINE)
    noisy = batch._replace(sentinel2_l2a=batch.sentinel2_l2a + noise)
    with torch.no_grad():
        a = encoder(batch, patch_size=ps, input_res=10)["tokens_and_masks"]
        b = encoder(noisy, patch_size=ps, input_res=10)["tokens_and_masks"]
    visible = getattr(a, f"{S2}_mask") == ONLINE
    assert not torch.equal(getattr(a, S2)[visible], getattr(b, S2)[visible])
