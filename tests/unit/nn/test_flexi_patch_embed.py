"""Unit tests for the flexi_patch_embed module."""

import pytest
import torch
from einops import rearrange

from olmoearth_pretrain.data.constants import Modality, ModalitySpec
from olmoearth_pretrain.nn.flexi_patch_embed import FlexiPatchEmbed, StridedConvStem
from olmoearth_pretrain.nn.flexi_vit import EncoderConfig


def _make_seeded_conv_and_linear_pair(
    modality: ModalitySpec,
    in_chans: int,
    embedding_size: int,
    patch_size_at_16: int,
    seed: int,
) -> tuple[FlexiPatchEmbed, FlexiPatchEmbed]:
    """Build conv/linear pairs from the same RNG seed (no weight copying)."""
    torch.manual_seed(seed)
    embed_conv = FlexiPatchEmbed(
        modality_spec=modality,
        base_patch_size_at_16=patch_size_at_16,
        in_chans=in_chans,
        embedding_size=embedding_size,
        use_linear_patch_embed=False,
    )
    torch.manual_seed(seed)
    embed_linear = FlexiPatchEmbed(
        modality_spec=modality,
        base_patch_size_at_16=patch_size_at_16,
        in_chans=in_chans,
        embedding_size=embedding_size,
        use_linear_patch_embed=True,
    )
    return embed_conv, embed_linear


def _make_weight_matched_conv_and_linear_pair(
    modality: ModalitySpec,
    in_chans: int,
    embedding_size: int,
    patch_size_at_16: int,
) -> tuple[FlexiPatchEmbed, FlexiPatchEmbed]:
    """Build conv/linear pair and explicitly match weights for forward equivalence checks."""
    torch.manual_seed(0)
    embed_conv = FlexiPatchEmbed(
        modality_spec=modality,
        base_patch_size_at_16=patch_size_at_16,
        in_chans=in_chans,
        embedding_size=embedding_size,
        use_linear_patch_embed=False,
    )
    embed_linear = FlexiPatchEmbed(
        modality_spec=modality,
        base_patch_size_at_16=patch_size_at_16,
        in_chans=in_chans,
        embedding_size=embedding_size,
        use_linear_patch_embed=True,
    )
    conv_weight = embed_conv.proj.weight.data
    linear_weight = rearrange(conv_weight, "o c p1 p2 -> o (p1 p2 c)")
    embed_linear.proj.weight.data.copy_(linear_weight)
    embed_linear.proj.bias.data.copy_(embed_conv.proj.bias.data)
    return embed_conv, embed_linear


@pytest.mark.parametrize("patch_size_at_16", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "modality_name",
    ["sentinel2_l2a", "sentinel1", "worldcover"],
)
def test_linear_vs_conv_patch_embed_init_equivalence(
    patch_size_at_16: int, modality_name: str
) -> None:
    """Linear and Conv2d patch projection params initialize identically with same seed."""
    modality = getattr(Modality, modality_name.upper())
    in_chans = modality.num_bands
    embedding_size = 32

    embed_conv, embed_linear = _make_seeded_conv_and_linear_pair(
        modality=modality,
        in_chans=in_chans,
        embedding_size=embedding_size,
        patch_size_at_16=patch_size_at_16,
        seed=123,
    )

    conv_weight_flat = embed_conv.proj.weight.detach().reshape(embedding_size, -1)
    linear_weight = embed_linear.proj.weight.detach()
    assert torch.allclose(conv_weight_flat, linear_weight), (
        f"Weight init mismatch ({modality_name}, ps={patch_size_at_16})"
    )
    assert torch.allclose(embed_conv.proj.bias, embed_linear.proj.bias), (
        f"Bias init mismatch ({modality_name}, ps={patch_size_at_16})"
    )


@pytest.mark.parametrize("patch_size_at_16", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "modality_name",
    ["sentinel2_l2a", "sentinel1", "worldcover"],
)
def test_linear_vs_conv_patch_embed_equivalence(
    patch_size_at_16: int, modality_name: str
) -> None:
    """Linear and Conv2d patch embeddings produce identical outputs with equivalent weights."""
    modality = getattr(Modality, modality_name.upper())
    in_chans = modality.num_bands
    embedding_size = 32

    embed_conv, embed_linear = _make_weight_matched_conv_and_linear_pair(
        modality, in_chans, embedding_size, patch_size_at_16
    )

    p_h, _ = embed_conv.base_patch_size
    H = W = max(p_h * 2, 16)

    x_4d = torch.randn(2, H, W, in_chans)
    out_conv = embed_conv(x_4d)
    out_linear = embed_linear(x_4d)
    assert out_conv.shape == out_linear.shape
    assert torch.allclose(out_conv, out_linear, atol=1e-5), (
        f"4D mismatch ({modality_name}, ps={patch_size_at_16}): "
        f"max diff={(out_conv - out_linear).abs().max().item()}"
    )

    x_5d = torch.randn(2, H, W, 3, in_chans)
    out_conv_5d = embed_conv(x_5d)
    out_linear_5d = embed_linear(x_5d)
    assert out_conv_5d.shape == out_linear_5d.shape
    assert torch.allclose(out_conv_5d, out_linear_5d, atol=1e-5), (
        f"5D mismatch ({modality_name}, ps={patch_size_at_16}): "
        f"max diff={(out_conv_5d - out_linear_5d).abs().max().item()}"
    )


@pytest.mark.parametrize("patch_size_at_16", [1, 2, 4, 8])
def test_linear_vs_conv_spatial_ordering(patch_size_at_16: int) -> None:
    """Verify linear patch embed preserves spatial ordering — no pixel swaps or flips."""
    modality = Modality.SENTINEL2_L2A
    in_chans = modality.num_bands
    embedding_size = 32

    torch.manual_seed(0)
    embed_conv = FlexiPatchEmbed(
        modality_spec=modality,
        base_patch_size_at_16=patch_size_at_16,
        in_chans=in_chans,
        embedding_size=embedding_size,
        use_linear_patch_embed=False,
    )

    p_h, _ = embed_conv.base_patch_size
    with torch.no_grad():
        embed_conv.proj.weight.zero_()
        embed_conv.proj.bias.zero_()
        for i in range(min(embedding_size, in_chans)):
            embed_conv.proj.weight[i, i, :, :] = 1.0

    embed_linear = FlexiPatchEmbed(
        modality_spec=modality,
        base_patch_size_at_16=patch_size_at_16,
        in_chans=in_chans,
        embedding_size=embedding_size,
        use_linear_patch_embed=True,
    )
    conv_weight = embed_conv.proj.weight.data
    linear_weight = rearrange(conv_weight, "o c p1 p2 -> o (p1 p2 c)")
    embed_linear.proj.weight.data.copy_(linear_weight)
    embed_linear.proj.bias.data.copy_(embed_conv.proj.bias.data)

    H = W = max(p_h * 4, 32)
    x = torch.arange(H * W * in_chans, dtype=torch.float32).reshape(1, H, W, in_chans)

    out_conv = embed_conv(x)
    out_linear = embed_linear(x)

    assert torch.allclose(out_conv, out_linear, atol=1e-5), (
        f"Spatial ordering mismatch (ps={patch_size_at_16}): "
        f"max diff={(out_conv - out_linear).abs().max().item()}"
    )
    assert not torch.allclose(out_conv[0, 0, 0], out_conv[0, 0, 1]), (
        "Adjacent patches should differ with spatially-varying input"
    )


@pytest.mark.parametrize("patch_size_at_16", [2, 4, 8])
@pytest.mark.parametrize("runtime_patch_size", [1, 2, 4])
def test_linear_vs_conv_with_flexi_patch_resize(
    patch_size_at_16: int, runtime_patch_size: int
) -> None:
    """Linear and conv match when runtime patch_size differs from base (triggers interpolation)."""
    if runtime_patch_size >= patch_size_at_16:
        pytest.skip("runtime_patch_size must be smaller than base to trigger resize")

    modality = Modality.SENTINEL2_L2A
    in_chans = modality.num_bands
    embedding_size = 32

    embed_conv, embed_linear = _make_weight_matched_conv_and_linear_pair(
        modality, in_chans, embedding_size, patch_size_at_16
    )

    p_h, _ = embed_conv.base_patch_size
    H = W = max(p_h * 4, 32)
    x = torch.randn(2, H, W, 2, in_chans)

    out_conv = embed_conv(x, patch_size=runtime_patch_size)
    out_linear = embed_linear(x, patch_size=runtime_patch_size)

    assert out_conv.shape == out_linear.shape
    assert torch.allclose(out_conv, out_linear, atol=1e-5), (
        f"Flexi resize mismatch (base={patch_size_at_16}, runtime={runtime_patch_size}): "
        f"max diff={(out_conv - out_linear).abs().max().item()}"
    )


def test_encoder_config_all_modalities_patch_embed_init_equivalence() -> None:
    """EncoderConfig with all modalities initializes conv/linear patch embeds equivalently."""
    all_modalities = Modality.names()

    base_kwargs = dict(
        supported_modality_names=all_modalities,
        embedding_size=32,
        num_heads=4,
        depth=2,
        mlp_ratio=2.0,
        max_patch_size=8,
        max_sequence_length=12,
    )

    torch.manual_seed(321)
    conv_encoder = EncoderConfig(
        **base_kwargs,  # type: ignore
        use_linear_patch_embed=False,
    ).build()

    torch.manual_seed(321)
    linear_encoder = EncoderConfig(
        **base_kwargs,  # type: ignore
        use_linear_patch_embed=True,
    ).build()

    compared_modules = 0
    for (
        modality_name,
        conv_modality_modules,
    ) in conv_encoder.patch_embeddings.per_modality_embeddings.items():
        linear_modality_modules = (
            linear_encoder.patch_embeddings.per_modality_embeddings[modality_name]
        )
        for module_name, conv_module in conv_modality_modules.items():
            linear_module = linear_modality_modules[module_name]
            if not isinstance(conv_module, FlexiPatchEmbed):
                continue
            assert isinstance(linear_module, FlexiPatchEmbed)
            compared_modules += 1

            conv_weight_flat = conv_module.proj.weight.detach().reshape(
                conv_module.proj.weight.shape[0], -1
            )
            linear_weight = linear_module.proj.weight.detach()
            assert torch.allclose(conv_weight_flat, linear_weight), (
                f"Init mismatch for {modality_name}/{module_name} weights"
            )
            assert torch.allclose(conv_module.proj.bias, linear_module.proj.bias), (
                f"Init mismatch for {modality_name}/{module_name} bias"
            )

    assert compared_modules > 0, "Expected at least one spatial FlexiPatchEmbed module"


def _make_conv_stem_embed() -> FlexiPatchEmbed:
    torch.manual_seed(0)
    return FlexiPatchEmbed(
        modality_spec=Modality.SENTINEL2_L2A,
        base_patch_size_at_16=8,
        in_chans=4,
        embedding_size=32,
        patch_embed_hidden_sizes=[16],
        conv_stem_channels=[8, 8, 8],
    )


def test_conv_stem_starts_as_no_op() -> None:
    """The zero-initialized conv stem leaves the patch embedding unchanged."""
    embed = _make_conv_stem_embed()
    x = torch.randn(2, 24, 16, 3, 4)
    with_stem = embed(x, patch_size=8)
    embed.conv_stem = None
    assert torch.equal(with_stem, embed(x, patch_size=8))
    assert with_stem.shape == (2, 3, 2, 3, 32)


def test_conv_stem_ignores_invisible_pixels() -> None:
    """Pixels of tokens outside ``pixel_visible`` never reach visible tokens."""
    embed = _make_conv_stem_embed()
    torch.nn.init.normal_(embed.conv_stem.out.weight)
    x = torch.randn(1, 24, 24, 2, 4)
    token_visible = torch.rand(1, 3, 3, 2) > 0.5
    token_visible[0, 1, 1, :] = True
    token_visible[0, 0, 1, :] = False
    visible = token_visible.repeat_interleave(8, 1).repeat_interleave(8, 2)
    x_perturbed = torch.where(visible[..., None], x, torch.randn_like(x) * 10)
    a = embed(x, patch_size=8, pixel_visible=visible)
    b = embed(x_perturbed, patch_size=8, pixel_visible=visible)
    assert torch.equal(a[token_visible], b[token_visible])
    # Without the visibility mask the overlapping stem does read the neighbours.
    a = embed(x, patch_size=8)
    b = embed(x_perturbed, patch_size=8)
    assert not torch.allclose(a[0, 1, 1], b[0, 1, 1])


def test_conv_stem_strides_must_reach_patch_size() -> None:
    """Two stride-2 convs cannot tile a patch size of 8."""
    with pytest.raises(ValueError):
        FlexiPatchEmbed(
            modality_spec=Modality.SENTINEL2_L2A,
            base_patch_size_at_16=8,
            in_chans=4,
            embedding_size=32,
            conv_stem_channels=[8, 8],
        )


def test_strided_conv_stem_matches_conv2d() -> None:
    """The im2col + Linear stem equals 3x3 stride-2 Conv2d layers and a 1x1 Conv2d."""
    torch.manual_seed(0)
    stem = StridedConvStem(5, [8, 16], 32)
    torch.nn.init.normal_(stem.out.weight)
    convs = []
    for layer in stem.layers:
        out_ch, in9 = layer.weight.shape
        conv = torch.nn.Conv2d(in9 // 9, out_ch, kernel_size=3, stride=2, padding=1)
        conv.weight.data = rearrange(
            layer.weight.data, "o (ky kx i) -> o i ky kx", ky=3, kx=3
        )
        conv.bias.data = layer.bias.data
        convs += [conv, torch.nn.ReLU()]
    final = torch.nn.Conv2d(16, 32, kernel_size=1)
    final.weight.data = stem.out.weight.data[:, :, None, None]
    final.bias.data = stem.out.bias.data
    ref = torch.nn.Sequential(*convs, final)
    x = torch.randn(3, 12, 20, 5)
    expected = rearrange(ref(rearrange(x, "n h w c -> n c h w")), "n c h w -> n h w c")
    assert torch.allclose(stem(x), expected, atol=1e-5)
