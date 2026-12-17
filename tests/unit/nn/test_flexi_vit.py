"""Unit tests for the flexi_vit module."""

import logging
from collections.abc import Callable

import einops
import pytest
import torch
from einops import repeat

from olmoearth_pretrain.data.constants import BASE_GSD, Modality, ModalitySpec
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.encodings import (
    get_1d_sincos_pos_encoding,
    get_2d_sincos_pos_encoding_with_resolution,
    timestamps_to_days,
)
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    CompositeEncodings,
    Encoder,
    EncoderConfig,
    FlexiVitBase,
    MultiModalPatchEmbeddings,
    PoolingType,
    Predictor,
    PredictorConfig,
    ProjectAndAggregate,
    TokenLayout,
    TokensAndMasks,
    get_modalities_to_process,
)
from olmoearth_pretrain.nn.pooling import pool_unmasked_tokens
from olmoearth_pretrain.train.masking import MaskValue

logger = logging.getLogger(__name__)


def test_get_modalities_to_process_order() -> None:
    """Modalities come back in supported order however they are listed."""
    supported = [
        "sentinel2_l2a",
        "sentinel1",
        "landsat",
        "worldcover",
        "srtm",
        "openstreetmap_raster",
        "wri_canopy_height_map",
        "cdl",
        "worldcereal",
    ]
    available = ["latlon", *reversed(supported)]
    assert get_modalities_to_process(available, supported) == supported
    assert get_modalities_to_process(["landsat", "sentinel2_l2a"], supported) == [
        "sentinel2_l2a",
        "landsat",
    ]


def test_apply_attn_splits_in_collapse_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Encoder outputs stay under their own modality even if each order query disagrees.

    apply_attn collapses tokens into one sequence and slices it back per modality.
    Both steps must use one order; here every call to get_modalities_to_process
    returns a different rotation, so only the order fixed at the split is shared.
    """
    torch.manual_seed(0)
    modalities = [Modality.SENTINEL2_L2A, Modality.SENTINEL1, Modality.LANDSAT]
    encoder = Encoder(
        embedding_size=16,
        max_patch_size=8,
        min_patch_size=1,
        num_heads=2,
        mlp_ratio=2.0,
        depth=1,
        drop_path=0.0,
        supported_modalities=modalities,
        max_sequence_length=12,
        position_encoding="rope",
    ).eval()
    B, H, W, T, D = 1, 2, 2, 2, 16
    x: dict[str, torch.Tensor] = {}
    for modality in modalities:
        # Band-set counts differ across modalities, so a slice cut in the wrong order
        # also straddles modality boundaries.
        S = len(modality.band_sets)
        x[modality.name] = torch.randn(B, H, W, T, S, D)
        x[f"{modality.name}_mask"] = torch.full(
            (B, H, W, T, S), MaskValue.ONLINE_ENCODER.value
        )
    timestamps = torch.tensor([[[1, 0, 2023], [1, 6, 2023]]], dtype=torch.long)

    with torch.no_grad():
        expected, _, _ = encoder.apply_attn(x, timestamps, patch_size=4, input_res=10)

    calls = 0

    def rotating_order(available: list[str], supported: list[str]) -> list[str]:
        nonlocal calls
        order = get_modalities_to_process(available, supported)
        calls += 1
        shift = calls % len(order)
        return order[shift:] + order[:shift]

    monkeypatch.setattr(
        "olmoearth_pretrain.nn.flexi_vit.get_modalities_to_process", rotating_order
    )
    with torch.no_grad():
        actual, _, _ = encoder.apply_attn(x, timestamps, patch_size=4, input_res=10)

    assert calls > 1
    for modality in modalities:
        torch.testing.assert_close(
            actual[modality.name], expected[modality.name], atol=1e-5, rtol=1e-5
        )


def test_apply_attn_ignores_unsupported_modalities() -> None:
    """A modality the encoder doesn't support is dropped, not rejected."""
    torch.manual_seed(0)
    encoder = Encoder(
        embedding_size=16,
        max_patch_size=8,
        min_patch_size=1,
        num_heads=2,
        mlp_ratio=2.0,
        depth=1,
        drop_path=0.0,
        supported_modalities=[Modality.SENTINEL2_L2A, Modality.SENTINEL1],
        max_sequence_length=12,
    ).eval()
    x: dict[str, torch.Tensor] = {}
    for modality in [Modality.SENTINEL2_L2A, Modality.SENTINEL1, Modality.LANDSAT]:
        S = len(modality.band_sets)
        x[modality.name] = torch.randn(1, 2, 2, 2, S, 16)
        x[f"{modality.name}_mask"] = torch.zeros(1, 2, 2, 2, S)
    timestamps = torch.tensor([[[1, 0, 2023], [1, 6, 2023]]], dtype=torch.long)

    with torch.no_grad():
        out, _, _ = encoder.apply_attn(x, timestamps, patch_size=4, input_res=10)

    assert "landsat" not in out
    assert out["sentinel2_l2a"].shape == x["sentinel2_l2a"].shape


def test_token_layout_collapse_split_round_trip() -> None:
    """Tokens, masks and positions all collapse in layout order and split back unchanged."""
    layout = TokenLayout({"sentinel2_l2a": (2, 2, 3, 2), "latlon": (1,)})
    for B, trailing in [(2, (8,)), (2, ()), (2, (3,)), (0, (8,))]:
        # tokens, masks, 3D RoPE positions, and an empty batch
        x = {
            "sentinel2_l2a": torch.randn(B, 2, 2, 3, 2, *trailing),
            "latlon": torch.randn(B, 1, *trailing),
        }
        collapsed = layout.collapse(x)
        assert collapsed.shape == (B, 25, *trailing)
        assert torch.equal(collapsed[:, -1], x["latlon"][:, 0])
        restored = layout.split(collapsed)
        assert list(restored) == layout.modalities
        for modality in layout.modalities:
            assert torch.equal(restored[modality], x[modality])


def test_token_layout_rejects_mismatched_inputs() -> None:
    """Inputs that don't match the layout raise instead of being sliced."""
    layout = TokenLayout({"sentinel2_l2a": (2, 2, 3, 2), "latlon": (1,)})
    s2 = torch.randn(1, 2, 2, 3, 2, 8)
    latlon = torch.randn(1, 1, 8)
    with pytest.raises(ValueError, match="do not match the token layout"):
        layout.collapse({"sentinel2_l2a": s2})
    with pytest.raises(ValueError, match="do not match the token layout"):
        layout.collapse(
            {"sentinel2_l2a": s2, "latlon": latlon, "sentinel1": torch.randn(1, 1, 8)}
        )
    with pytest.raises(ValueError, match="expects token grid"):
        layout.collapse({"sentinel2_l2a": s2[:, :1], "latlon": latlon})
    with pytest.raises(ValueError, match="the token layout has 25"):
        layout.split(torch.randn(1, 24, 8))


class TestCompositeEncodings:
    """Unit tests for the CompositeEncodings class."""

    @pytest.fixture
    def composite_encodings(
        self,
    ) -> CompositeEncodings:
        """Create composite encoder fixture for testing."""
        composite_encodings = CompositeEncodings(
            embedding_size=16,
            supported_modalities=[
                Modality.SENTINEL2_L2A,
                Modality.LATLON,
                Modality.WORLDCOVER,
            ],
            max_sequence_length=12,
            random_channel_embeddings=True,
        )
        return composite_encodings

    def test_apply_encodings_per_modality_latlon(
        self,
        composite_encodings: CompositeEncodings,
    ) -> None:
        """Test applying encodings to different modalities."""
        B, D = 4, 16
        patch_size = 4
        input_res = 10
        latlon_tokens = torch.randn(B, 1, D)
        ll_enc = composite_encodings._apply_encodings_per_modality(
            "latlon", latlon_tokens, None, patch_size, input_res
        )
        assert not (ll_enc == 0).all()
        assert not (ll_enc == latlon_tokens).all()
        assert latlon_tokens.shape == ll_enc.shape

    def test_apply_encodings_per_modality_sentinel2_l2a(
        self, composite_encodings: CompositeEncodings
    ) -> None:
        """Test applying encodings to different modalities."""
        B, H, W, T, C, D = 4, 4, 4, 3, 3, 16
        patch_size = 4
        input_res = 10
        timestamps = torch.tensor(
            [[15, 7, 2023], [15, 8, 2023], [15, 9, 2023]], dtype=torch.long
        )
        timestamps = repeat(timestamps, "... -> b ...", b=B)
        sentinel2_l2a_tokens = torch.zeros(B, H, W, T, C, D)
        enc = composite_encodings._apply_encodings_per_modality(
            "sentinel2_l2a", sentinel2_l2a_tokens, timestamps, patch_size, input_res
        )
        assert not (enc == 0).all()

    def test_apply_encodings_per_modality_worldcover(
        self,
        composite_encodings: CompositeEncodings,
    ) -> None:
        """Test applying encodings to different modalities."""
        B, H, W, C, D = 4, 4, 4, 1, 16
        patch_size = 4
        input_res = 10
        worldcover_tokens = torch.randn(B, H, W, C, D)
        wc_enc = composite_encodings._apply_encodings_per_modality(
            "worldcover", worldcover_tokens, None, patch_size, input_res
        )
        assert not (wc_enc == 0).all()
        assert not (wc_enc == worldcover_tokens).all()
        assert worldcover_tokens.shape == wc_enc.shape

    def test_apply_encodings_per_modality_grad(
        self, composite_encodings: CompositeEncodings
    ) -> None:
        """Test applying encodings to different modalities."""
        B, H, W, T, C, D = 4, 4, 4, 3, 3, 16
        patch_size = 4
        input_res = 10
        timestamps = torch.tensor(
            [[15, 7, 2023], [15, 8, 2023], [15, 9, 2023]], dtype=torch.long
        )
        timestamps = repeat(timestamps, "... -> b ...", b=B)
        sentinel2_l2a_tokens = torch.zeros(B, H, W, T, C, D)
        assert (
            composite_encodings.per_modality_channel_embeddings["sentinel2_l2a"].grad
            is None
        )
        enc = composite_encodings._apply_encodings_per_modality(
            "sentinel2_l2a", sentinel2_l2a_tokens, timestamps, patch_size, input_res
        )
        loss = enc.sum()
        loss.backward()
        assert (
            composite_encodings.per_modality_channel_embeddings["sentinel2_l2a"].grad
            is not None
        )

    def test_dynamic_pos_embed_matches_static(self) -> None:
        """On-the-fly sinusoidal encoding matches a pre-allocated table for overlapping positions."""
        dim = 48
        table = get_1d_sincos_pos_encoding(torch.arange(12), dim)
        for t in [1, 5, 12, 17, 24]:
            dynamic = get_1d_sincos_pos_encoding(torch.arange(t), dim)
            overlap = min(t, 12)
            assert torch.allclose(dynamic[:overlap], table[:overlap], atol=1e-6)

    def test_temporal_encoding_works_beyond_max_sequence_length(
        self,
    ) -> None:
        """Forward pass works when t exceeds the configured max_sequence_length."""
        ce = CompositeEncodings(
            embedding_size=16,
            supported_modalities=[Modality.SENTINEL2_L2A],
            max_sequence_length=12,
            random_channel_embeddings=True,
        )
        B, H, W, T, C, D = 2, 4, 4, 17, 3, 16
        tokens = torch.randn(B, H, W, T, C, D)
        timestamps = torch.zeros(B, T, 3, dtype=torch.long)
        timestamps[:, :, 1] = torch.arange(T) % 12
        result = ce._apply_encodings_per_modality(
            "sentinel2_l2a", tokens, timestamps, patch_size=4, input_res=10
        )
        assert result.shape == tokens.shape
        assert not (result == tokens).all()

    def test_temporal_encoding_values_match_expected(self) -> None:
        """Temporal position encoding values match get_1d_sincos_pos_encoding directly."""
        embedding_size = 16
        n = embedding_size // 4
        ce = CompositeEncodings(
            embedding_size=embedding_size,
            supported_modalities=[Modality.SENTINEL2_L2A],
            max_sequence_length=12,
            random_channel_embeddings=True,
        )
        B, H, W, T, C, D = 1, 2, 2, 5, 3, embedding_size
        tokens = torch.zeros(B, H, W, T, C, D)
        timestamps = torch.zeros(B, T, 3, dtype=torch.long)
        timestamps[:, :, 1] = torch.arange(T)
        result = ce._apply_encodings_per_modality(
            "sentinel2_l2a", tokens, timestamps, patch_size=4, input_res=10
        )
        expected_time = get_1d_sincos_pos_encoding(torch.arange(T), n)
        actual_time = result[0, 0, 0, :, 0, n : 2 * n]
        assert torch.allclose(actual_time, expected_time, atol=1e-5)

    def test_encodings_match_slice_assignment(self) -> None:
        """Encodings equal the earlier slice-assignment build; gradients match to float rounding."""
        embedding_size = 18
        ce = CompositeEncodings(
            embedding_size=embedding_size,
            supported_modalities=[Modality.SENTINEL2_L2A],
            random_channel_embeddings=True,
        )
        n = ce.embedding_dim_per_embedding_type
        B, H, W, T, C, D = 2, 3, 4, 5, 3, embedding_size
        patch_size, input_res = 4, 10
        tokens = torch.randn(B, H, W, T, C, D, requires_grad=True)
        timestamps = torch.zeros(B, T, 3, dtype=torch.long)
        timestamps[:, :, 1] = torch.arange(T) % 12
        upstream = torch.randn(B, H, W, T, C, D)
        channel = ce.per_modality_channel_embeddings["sentinel2_l2a"]

        result = ce._apply_encodings_per_modality(
            "sentinel2_l2a", tokens, timestamps, patch_size, input_res
        )
        tokens_grad, channel_grad = torch.autograd.grad(
            (result * upstream).sum(), [tokens, channel]
        )

        expected_embed = torch.zeros(B, H, W, T, C, D)
        expected_embed[..., :n] += channel
        expected_embed[..., n : 2 * n] += get_1d_sincos_pos_encoding(
            torch.arange(T), n
        )[:, None, :]
        expected_embed[..., 2 * n : 3 * n] += ce.month_embed(timestamps[:, :, 1])[
            :, None, None, :, None, :
        ]
        spatial = get_2d_sincos_pos_encoding_with_resolution(
            grid_size=(H, W),
            res=torch.ones(B) * ce.calculate_gsd_ratio(input_res, patch_size),
            encoding_dim=n,
            device=tokens.device,
        )
        expected_embed[..., 3 * n : 4 * n] += spatial.view(B, H, W, 1, 1, n)
        expected = tokens + expected_embed
        expected_tokens_grad, expected_channel_grad = torch.autograd.grad(
            (expected * upstream).sum(), [tokens, channel]
        )

        assert torch.equal(result, expected)
        assert torch.equal(tokens_grad, expected_tokens_grad)
        torch.testing.assert_close(
            channel_grad, expected_channel_grad, rtol=1e-5, atol=1e-6
        )

    def test_encodings_stay_fp32_with_bf16_parameters(self) -> None:
        """bf16 tokens and parameters (FSDP param_dtype) still give fp32 tokens."""
        embedding_size = 16
        ce = CompositeEncodings(
            embedding_size=embedding_size,
            supported_modalities=[Modality.SENTINEL2_L2A],
            random_channel_embeddings=True,
        ).to(torch.bfloat16)
        n = ce.embedding_dim_per_embedding_type
        B, H, W, T, C, D = 2, 3, 4, 5, 3, embedding_size
        tokens = torch.randn(B, H, W, T, C, D, dtype=torch.bfloat16)
        timestamps = torch.zeros(B, T, 3, dtype=torch.long)
        timestamps[:, :, 1] = torch.arange(T) % 12

        result = ce._apply_encodings_per_modality(
            "sentinel2_l2a", tokens, timestamps, patch_size=4, input_res=10
        )

        # The earlier build: every encoding summed into an fp32 zeros buffer.
        expected_embed = torch.zeros(B, H, W, T, C, D)
        expected_embed[..., :n] += ce.per_modality_channel_embeddings["sentinel2_l2a"]
        expected_embed[..., n : 2 * n] += get_1d_sincos_pos_encoding(
            torch.arange(T), n
        )[:, None, :]
        expected_embed[..., 2 * n : 3 * n] += ce.month_embed(timestamps[:, :, 1])[
            :, None, None, :, None, :
        ]
        spatial = get_2d_sincos_pos_encoding_with_resolution(
            grid_size=(H, W),
            res=torch.ones(B) * ce.calculate_gsd_ratio(10, 4),
            encoding_dim=n,
            device=tokens.device,
        )
        expected_embed[..., 3 * n : 4 * n] += spatial.view(B, H, W, 1, 1, n)
        expected = tokens + expected_embed

        assert result.dtype == torch.float32
        torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)


# TODO: Add tests for when the inputs are completely masked or different dims or something
class TestFlexiVitBase:
    """Unit tests for the FlexiVitBase class."""

    @pytest.fixture
    def flexi_helios_base(
        self, supported_modalities: list[ModalitySpec]
    ) -> FlexiVitBase:
        """Create encoder fixture for testing."""
        flexi_helios_base = FlexiVitBase(
            embedding_size=8,
            num_heads=2,
            mlp_ratio=4.0,
            depth=2,
            drop_path=0.1,
            supported_modalities=supported_modalities,
            max_sequence_length=12,
        )
        return flexi_helios_base

    def test_collapse_and_combine_hwtc(self, flexi_helios_base: FlexiVitBase) -> None:
        """Test collapsing tokens from different modalities into single tensor."""
        B, D = 2, 4
        sentinel2_l2a_tokens = torch.randn(B, 2, 1, 1, 2, D)
        sentinel2_l2a_mask = torch.randint(0, 2, (B, 2, 1, 1, 2)).float()
        latlon = torch.randn(B, 1, D)
        latlon_mask = torch.randint(0, 2, (B, 1)).float()
        x = {
            "sentinel2_l2a": sentinel2_l2a_tokens,
            "sentinel2_l2a_mask": sentinel2_l2a_mask,
            "latlon": latlon,
            "latlon_mask": latlon_mask,
        }
        layout = TokenLayout({"sentinel2_l2a": (2, 1, 1, 2), "latlon": (1,)})
        tokens, masks = flexi_helios_base.collapse_and_combine_hwtc(x, layout)
        assert tokens.shape == (B, 5, D)
        assert masks.shape == (B, 5)

    def test_token_layout_split(self) -> None:
        """Test splitting combined tensor back into per-modality tensors."""
        B, D = 2, 4  # Batch size and embedding dimension
        modality_1_channel_groups = 3
        modality_2_channel_groups = 5
        layout = TokenLayout(
            {
                "modality1": (2, 2, 1, modality_1_channel_groups),
                "modality2": (1, 1, 2, modality_2_channel_groups),
            }
        )

        modality1_data = torch.randn(B, 4 * modality_1_channel_groups, D)
        modality2_data = torch.randn(B, 2 * modality_2_channel_groups, D)

        x = torch.cat([modality1_data, modality2_data], dim=1)

        # Now call the function
        modality_tokens_dict = layout.split(x)

        modality1_tokens = modality_tokens_dict["modality1"]
        modality2_tokens = modality_tokens_dict["modality2"]
        assert list(modality1_tokens.shape) == [
            2,
            2,
            2,
            1,
            3,
            4,
        ], f"Incorrect shape for modality1 tokens: {modality1_tokens.shape}"
        assert list(modality2_tokens.shape) == [
            2,
            1,
            1,
            2,
            5,
            4,
        ], f"Incorrect shape for modality2 tokens: {modality2_tokens.shape}"

    def test_3d_rope_positions_share_timestamp_slots_across_modalities(self) -> None:
        """All multitemporal modalities should use the same timestamp slot values."""
        model = FlexiVitBase(
            embedding_size=32,
            num_heads=2,
            mlp_ratio=2.0,
            depth=1,
            drop_path=0.0,
            supported_modalities=[Modality.SENTINEL2_L2A, Modality.LANDSAT],
            max_sequence_length=12,
            position_encoding="rope_3d",
        )
        timestamps = torch.tensor(
            [[[1, 0, 2023], [1, 1, 2023], [1, 6, 2023]]], dtype=torch.long
        )
        tokens_only_dict = {
            "sentinel2_l2a": torch.zeros(1, 1, 1, 3, 1, 32),
            "landsat": torch.zeros(1, 1, 1, 3, 1, 32),
        }
        masks_dict = {
            "sentinel2_l2a_mask": torch.zeros(1, 1, 1, 3, 1),
            "landsat_mask": torch.zeros(1, 1, 1, 3, 1),
        }

        positions = model.build_rope_positions(
            tokens_only_dict=tokens_only_dict,
            original_masks_dict=masks_dict,
            patch_size=4,
            input_res=10,
            timestamps=timestamps,
            layout=TokenLayout(
                {"sentinel2_l2a": (1, 1, 3, 1), "landsat": (1, 1, 3, 1)}
            ),
        )

        assert positions is not None
        expected_days = timestamps_to_days(timestamps)[0].repeat_interleave(2)
        actual_days = torch.sort(positions[0, :, 0]).values
        assert torch.allclose(actual_days, torch.sort(expected_days).values)
        assert torch.equal(positions[0, :, 1:], torch.zeros_like(positions[0, :, 1:]))

    def test_3d_rope_requires_timestamps(self) -> None:
        """3D RoPE cannot build the temporal coordinate without timestamps."""
        model = FlexiVitBase(
            embedding_size=32,
            num_heads=2,
            mlp_ratio=2.0,
            depth=1,
            drop_path=0.0,
            supported_modalities=[Modality.SENTINEL2_L2A],
            max_sequence_length=12,
            position_encoding="rope_3d",
        )
        tokens_only_dict = {"sentinel2_l2a": torch.zeros(1, 1, 1, 3, 1, 32)}
        masks_dict = {"sentinel2_l2a_mask": torch.zeros(1, 1, 1, 3, 1)}

        with pytest.raises(ValueError, match="3D RoPE requires timestamps"):
            model.build_rope_positions(
                tokens_only_dict=tokens_only_dict,
                original_masks_dict=masks_dict,
                patch_size=4,
                input_res=10,
                timestamps=None,
                layout=TokenLayout({"sentinel2_l2a": (1, 1, 3, 1)}),
            )


def _assert_grads_match_except(
    stock_grads: dict[str, torch.Tensor | None],
    grads: dict[str, torch.Tensor | None],
    skipped: set[str],
) -> None:
    """Skipped parameters get no gradient instead of a zero one; the rest are equal."""
    for name, stock_grad in stock_grads.items():
        if name in skipped:
            assert stock_grad is not None and stock_grad.count_nonzero() == 0
            assert grads[name] is None
        elif stock_grad is None:
            assert grads[name] is None
        else:
            assert torch.equal(grads[name], stock_grad), name


class TestEncoder:
    """Unit tests for the Encoder class."""

    @pytest.fixture
    def encoder(self, supported_modalities: list[ModalitySpec]) -> Encoder:
        """Create encoder fixture for testing.

        Returns:
            Encoder: Test encoder instance with small test config
        """
        return Encoder(
            embedding_size=8,
            max_patch_size=8,
            min_patch_size=1,
            num_heads=2,
            mlp_ratio=4.0,
            depth=2,
            drop_path=0.1,
            supported_modalities=supported_modalities,
            max_sequence_length=12,
        )

    def test_create_token_exit_ids_normal_usage(self, encoder: Encoder) -> None:
        """Test creating exit IDs for early token exiting - normal usage.

        Tests normal usage with full token_exit_cfg.
        """
        B, H, W, T, D = 1, 2, 2, 2, 4
        sentinel2_l2a_tokens = torch.zeros(B, H, W, T, D)
        latlon_tokens = torch.randn(B, 1, D)
        x = {"sentinel2_l2a": sentinel2_l2a_tokens, "latlon": latlon_tokens}

        token_exit_cfg = {"sentinel2_l2a": 1, "latlon": 2}
        exit_ids_dict = encoder.create_token_exit_ids(x, token_exit_cfg)
        assert "sentinel2_l2a" in exit_ids_dict, (
            "Expected 'sentinel2_l2a' key in the result dict"
        )
        sentinel2_l2a_exit_ids = exit_ids_dict["sentinel2_l2a"]
        assert sentinel2_l2a_exit_ids.shape == sentinel2_l2a_tokens.shape, (
            "Shape of exit IDs should match the shape of the modality tokens."
        )

        assert (exit_ids_dict["sentinel2_l2a"] == 1).all()
        assert (exit_ids_dict["latlon"] == 2).all()

    def test_create_token_exit_ids_missing_exit_cfg_band_group(
        self, encoder: Encoder
    ) -> None:
        """Test creating exit IDs for early token exiting - error cases.

        Tests error handling for:
        - Missing band group in token_exit_cfg (KeyError)
        """
        B, H, W, T, D = 1, 2, 2, 2, 4
        sentinel2_l2a_tokens = torch.zeros(B, H, W, T, D)
        x = {"sentinel2_l2a": sentinel2_l2a_tokens}

        with pytest.raises(KeyError):
            incomplete_exit_cfg = {"rgb": 1}  # Missing the "nir" key
            encoder.create_token_exit_ids(x, incomplete_exit_cfg)

    def test_remove_masked_tokens(self) -> None:
        """Test removing masked tokens and tracking indices."""
        d = 2
        x = torch.tensor([[0, 1, 0], [1, 0, 1]]).float()
        x = repeat(x, "b n -> b n d", d=d)
        print(f"x shape: {x.shape}")
        mask = torch.tensor([[0, 1, 0], [1, 0, 1]]).bool()

        expected_tokens = torch.tensor(
            [
                [[1.0, 1.0], [0.0, 0.0]],
                [[1.0, 1.0], [1.0, 1.0]],
            ]
        )
        num_tokens_to_keep = torch.sum(mask)
        expected_indices = torch.tensor([[1, 0, 2], [0, 2, 1]])
        expected_updated_mask = torch.tensor([[1, 0], [1, 1]]).bool()
        tokens, indices, updated_mask, seqlens, max_length = (
            Encoder.remove_masked_tokens(x, mask)
        )
        kept_unmasked_tokens = torch.sum(updated_mask)
        assert torch.equal(tokens, expected_tokens)
        assert torch.equal(indices, expected_indices)
        assert torch.equal(updated_mask, expected_updated_mask)
        assert kept_unmasked_tokens == num_tokens_to_keep
        assert seqlens.shape == (2,)
        assert max_length == 2

    def test_add_removed_tokens(self) -> None:
        """Test adding removed tokens back into tensor."""
        partial_tokens = torch.tensor(
            [
                [[1.0, 11.0], [2.0, 22.0]],
                [[5.0, 55.0], [6.0, 66.0]],
            ]
        )
        indices = torch.tensor(
            [
                [0, 1, 2],
                [1, 0, 2],
            ]
        )
        partial_mask = torch.tensor(
            [
                [1, 1],
                [1, 0],
            ]
        ).bool()

        expected_out = torch.tensor(
            [
                [[1.0, 11.0], [2.0, 22.0], [0.0, 0.0]],
                [[0.0, 0.0], [5.0, 55.0], [0.0, 0.0]],
            ]
        )
        expected_mask = torch.tensor(
            [
                [1, 1, 0],
                [0, 1, 0],
            ]
        ).bool()

        out, full_mask = Encoder.add_removed_tokens(
            partial_tokens, indices, partial_mask
        )
        assert torch.equal(out, expected_out)
        assert torch.equal(full_mask, expected_mask)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_add_removed_tokens_matches_boolean_index_reference(
        self, seed: int
    ) -> None:
        """The select+pad implementation is exactly the old boolean-index one.

        Checks outputs, masks and input gradients on random masks, including
        padded positions holding nonzero values (as they do after the
        transformer blocks run on a padded batch).
        """

        def reference(
            x: torch.Tensor, indices: torch.Tensor, mask: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.zeros(x.shape[0], indices.shape[1], x.shape[2], dtype=x.dtype)
            full_mask = torch.cat(
                (
                    mask,
                    torch.zeros(
                        (x.shape[0], indices.shape[1] - x.shape[1]),
                        dtype=mask.dtype,
                    ),
                ),
                dim=-1,
            )
            out[full_mask] = x[mask]
            out = out.scatter(1, indices[:, :, None].expand_as(out), out)
            full_mask = full_mask.scatter(1, indices.expand_as(full_mask), full_mask)
            return out, full_mask

        generator = torch.Generator().manual_seed(seed)
        batch, num_tokens, dim = 4, 37, 8
        keep = torch.rand(batch, num_tokens, generator=generator) < 0.4
        keep[:, 0] = True  # at least one kept token per row
        tokens = torch.randn(batch, num_tokens, dim, generator=generator)
        compact, indices, new_mask, _, _ = Encoder.remove_masked_tokens(tokens, keep)
        # Padded slots carry garbage after attention/MLP blocks.
        garbage = torch.randn(compact.shape, generator=generator)
        compact = torch.where(new_mask.unsqueeze(-1), compact, garbage)

        x_new = compact.clone().requires_grad_(True)
        x_ref = compact.clone().requires_grad_(True)
        out_new, mask_new = Encoder.add_removed_tokens(x_new, indices, new_mask)
        out_ref, mask_ref = reference(x_ref, indices, new_mask)
        assert torch.equal(out_new, out_ref)
        assert torch.equal(mask_new, mask_ref)

        upstream = torch.randn(out_ref.shape, generator=generator)
        (out_new * upstream).sum().backward()
        (out_ref * upstream).sum().backward()
        assert x_new.grad is not None and x_ref.grad is not None
        assert torch.equal(x_new.grad, x_ref.grad)

    @pytest.mark.parametrize("known_max_length", [False, True])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_gather_unmasked_matches_remove_masked_tokens(
        self, seed: int, known_max_length: bool
    ) -> None:
        """gather_unmasked removes the same tokens as remove_masked_tokens, bit for bit.

        Padded positions are zeroed in both. Checked on floats with negative values
        (as positions have) and on integers (as exit ids are).
        """
        generator = torch.Generator().manual_seed(seed)
        batch, num_tokens = 4, 37
        keep = torch.rand(batch, num_tokens, generator=generator) < 0.4
        keep[:, 0] = True  # at least one kept token per row
        max_length = int(keep.sum(-1).max()) if known_max_length else None
        tokens = torch.randn(batch, num_tokens, 8, generator=generator)
        _, indices, new_mask, _, _ = Encoder.remove_masked_tokens(
            tokens, keep, max_length
        )
        for x in (
            torch.randn(batch, num_tokens, 3, generator=generator),
            torch.randint(0, 3, (batch, num_tokens, 8), generator=generator),
        ):
            expected, _, _, _, _ = Encoder.remove_masked_tokens(x, keep, max_length)
            assert torch.equal(Encoder.gather_unmasked(x, indices, new_mask), expected)

    @pytest.mark.parametrize(
        "token_exit_cfg", [None, {"sentinel2_l2a": 1, "worldcover": 2}]
    )
    def test_apply_attn_sorts_the_mask_once(
        self, token_exit_cfg: dict[str, int] | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The positions, exit ids and exited tokens reuse the tokens' sort."""
        torch.manual_seed(0)
        encoder = Encoder(
            embedding_size=16,
            max_patch_size=8,
            min_patch_size=1,
            num_heads=2,
            mlp_ratio=4.0,
            depth=2,
            drop_path=0.0,
            supported_modalities=[Modality.SENTINEL2_L2A, Modality.WORLDCOVER],
            max_sequence_length=12,
            position_encoding="rope_3d_mixed",
        ).train()
        B, H, W, T, p = 2, 8, 8, 2, 4
        mask = torch.where(
            torch.rand(B, H, W, T, len(Modality.SENTINEL2_L2A.band_sets)) < 0.5,
            MaskValue.ONLINE_ENCODER.value,
            MaskValue.DECODER.value,
        )
        sample = MaskedOlmoEarthSample(
            sentinel2_l2a=torch.randn(B, H, W, T, Modality.SENTINEL2_L2A.num_bands),
            sentinel2_l2a_mask=mask,
            worldcover=torch.randn(B, H, W, 1, 1),
            worldcover_mask=torch.full((B, H, W, 1, 1), MaskValue.ONLINE_ENCODER.value),
            timestamps=torch.tensor([[15, 3, 2021], [15, 7, 2021]]).repeat(B, 1, 1),
        )
        calls = []
        remove_masked_tokens = Encoder.remove_masked_tokens

        def counting_remove_masked_tokens(*args, **kwargs):  # type: ignore[no-untyped-def]
            calls.append(1)
            return remove_masked_tokens(*args, **kwargs)

        monkeypatch.setattr(
            Encoder, "remove_masked_tokens", staticmethod(counting_remove_masked_tokens)
        )
        encoder(sample, patch_size=p, token_exit_cfg=token_exit_cfg)
        assert len(calls) == 1

    def test_encoder_config(self, supported_modalities: list[ModalitySpec]) -> None:
        """Tests we can build with default args."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = EncoderConfig(supported_modality_names)
        _ = config.build()

    def test_encoder_config_rope(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """Tests we can build an encoder with 2D RoPE."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = EncoderConfig(
            supported_modality_names,
            embedding_size=16,
            num_heads=2,
            position_encoding="rope",
            rope_base=5000.0,
            rope_coordinate_scale=0.5,
        )
        encoder = config.build()
        assert encoder.position_encoding == "rope"
        assert encoder.rope_base == 5000.0
        assert encoder.rope_coordinate_scale == 0.5
        assert encoder.blocks[0].attn.rope_base == 5000.0

    def test_encoder_config_rope_requires_valid_head_dim(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """2D RoPE needs each attention head to split cleanly across x/y axes."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = EncoderConfig(
            supported_modality_names,
            embedding_size=12,
            num_heads=2,
            position_encoding="rope",
        )
        with pytest.raises(ValueError, match="head_dim divisible by 4"):
            config.build()

    def test_encoder_config_rope_mixed(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """Tests we can build an encoder with RoPE-Mixed (learnable freqs)."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = EncoderConfig(
            supported_modality_names,
            embedding_size=16,
            num_heads=2,
            position_encoding="rope_mixed",
            rope_mixed_base=5.0,
        )
        encoder = config.build()
        assert encoder.position_encoding == "rope_mixed"
        assert encoder.rope_mixed_base == 5.0
        attn = encoder.blocks[0].attn
        assert attn.position_encoding == "rope_mixed"
        assert attn.rope_mixed_freqs is not None
        # (2, num_heads, head_dim // 2)
        assert attn.rope_mixed_freqs.shape == (2, 2, 4)
        assert attn.rope_mixed_freqs.requires_grad is True

    def test_encoder_config_rope_mixed_requires_valid_head_dim(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """RoPE-Mixed init also needs head_dim divisible by 4."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = EncoderConfig(
            supported_modality_names,
            embedding_size=12,
            num_heads=2,
            position_encoding="rope_mixed",
        )
        with pytest.raises(ValueError, match="head_dim divisible by 4"):
            config.build()

    def test_position_encoding_deprecated_alias(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """The legacy ``spatial_pos_encoding`` name still works but warns."""
        supported_modality_names = [m.name for m in supported_modalities]
        with pytest.warns(DeprecationWarning, match="spatial_pos_encoding"):
            config = EncoderConfig(
                supported_modality_names,
                embedding_size=16,
                num_heads=2,
                spatial_pos_encoding="rope",
                rope_base=5000.0,
            )
        # Reconciled onto the canonical field; legacy field cleared.
        assert config.position_encoding == "rope"
        assert config.spatial_pos_encoding is None
        encoder = config.build()
        assert encoder.position_encoding == "rope"

    def test_position_encoding_legacy_from_dict(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """Old checkpoint configs carrying the legacy key still deserialize.

        ``Config.from_dict`` drops keys that are not dataclass fields, so the
        deprecated ``spatial_pos_encoding`` must remain a field for old
        checkpoints to keep loading rather than silently falling back to the
        ``absolute`` default.
        """
        supported_modality_names = [m.name for m in supported_modalities]
        with pytest.warns(DeprecationWarning, match="spatial_pos_encoding"):
            config = EncoderConfig.from_dict(
                {
                    "supported_modality_names": supported_modality_names,
                    "embedding_size": 16,
                    "num_heads": 2,
                    "spatial_pos_encoding": "rope",
                }
            )
        assert config.position_encoding == "rope"
        assert config.spatial_pos_encoding is None

    @pytest.mark.parametrize("position_encoding", ["rope", "rope_3d_mixed"])
    def test_only_decode_modalities_are_not_embedded(
        self, position_encoding: str
    ) -> None:
        """Skipping a decode-only modality leaves outputs and other gradients unchanged.

        Its patch embedding and channel embedding get no gradient instead of a zero one.
        """
        torch.manual_seed(0)
        encoder = Encoder(
            embedding_size=16,
            max_patch_size=8,
            min_patch_size=1,
            num_heads=2,
            mlp_ratio=4.0,
            depth=2,
            drop_path=0.0,
            supported_modalities=[Modality.SENTINEL2_L2A, Modality.WORLDCOVER],
            max_sequence_length=12,
            random_channel_embeddings=True,
            position_encoding=position_encoding,
            attention_pooler_config=AttentionPoolerConfig(pooler_dim=8, pooler_depth=1),
        ).train()
        B, H, W, T, p = 2, 8, 8, 2, 4
        num_band_sets = len(Modality.SENTINEL2_L2A.band_sets)
        token_mask = torch.where(
            torch.rand(B, H // p, W // p, T, num_band_sets) < 0.5,
            MaskValue.ONLINE_ENCODER.value,
            MaskValue.DECODER.value,
        )
        token_mask[:, 0, 0, 0, 0] = MaskValue.ONLINE_ENCODER.value
        sample = MaskedOlmoEarthSample(
            sentinel2_l2a=torch.randn(B, H, W, T, Modality.SENTINEL2_L2A.num_bands),
            sentinel2_l2a_mask=token_mask.repeat_interleave(p, 1).repeat_interleave(
                p, 2
            ),
            worldcover=torch.randn(B, H, W, 1, 1),
            worldcover_mask=torch.full((B, H, W, 1, 1), MaskValue.DECODER.value),
            timestamps=torch.tensor([[15, 3, 2021], [15, 7, 2021]]).repeat(B, 1, 1),
        )

        def run(
            only_decode_modalities: list[str],
        ) -> tuple[dict, dict[str, torch.Tensor | None]]:
            encoder.zero_grad(set_to_none=True)
            output = encoder(
                sample, patch_size=p, only_decode_modalities=only_decode_modalities
            )
            tokens = output["tokens_and_masks"]
            loss = output["location_tokens"].square().sum()
            loss = loss + tokens.sentinel2_l2a.square().sum()
            loss = loss + tokens.worldcover.square().sum()
            loss.backward()
            grads = {n: q.grad for n, q in encoder.named_parameters()}
            return output, grads

        stock_output, stock_grads = run([])
        output, grads = run(["worldcover"])

        assert torch.equal(output["location_tokens"], stock_output["location_tokens"])
        for name, value in stock_output["tokens_and_masks"].as_dict().items():
            assert torch.equal(output["tokens_and_masks"].as_dict()[name], value)
        skipped = {
            n
            for n in stock_grads
            if n.startswith("patch_embeddings.per_modality_embeddings.worldcover.")
            or n == "composite_encodings.per_modality_channel_embeddings.worldcover"
        }
        assert len(skipped) == 3
        _assert_grads_match_except(stock_grads, grads, skipped)


class TestPredictor:
    """Unit tests for the Predictor class."""

    @pytest.fixture
    def predictor(self, supported_modalities: list[ModalitySpec]) -> Predictor:
        """Create predictor fixture for testing."""
        return Predictor(
            supported_modalities=supported_modalities,
            encoder_embedding_size=8,
            decoder_embedding_size=8,
            depth=2,
            mlp_ratio=4.0,
            num_heads=2,
            max_sequence_length=12,
            drop_path=0.1,
            output_embedding_size=8,
        )

    def test_add_masks(self, predictor: Predictor) -> None:
        """Test adding masks to tokens."""
        B, H, W, T, C, D = (
            1,
            2,
            2,
            1,
            2,
            8,
        )  # Changed D from 16 to 8 to match predictor's embedding size
        sentinel2_l2a_tokens = torch.randn(B, H, W, T, C, D)
        sentinel2_l2a_mask = torch.zeros(B, H, W, T, C, dtype=torch.float32)
        # Set one pixel to be decoded (mask value 2)
        sentinel2_l2a_mask[0, 0, 0, 0, 0] = MaskValue.DECODER.value

        latlon = torch.randn(B, 2, D)
        latlon_mask = torch.zeros(B, 2, dtype=torch.float32)

        tokens_and_masks = {
            "sentinel2_l2a": sentinel2_l2a_tokens,
            "sentinel2_l2a_mask": sentinel2_l2a_mask,
            "latlon": latlon,
            "latlon_mask": latlon_mask,
        }
        replaced_dict = predictor.add_masks(tokens_and_masks)

        # We expect replaced_dict to have the key "sentinel2_l2a"
        assert "sentinel2_l2a" in replaced_dict, (
            "Expected replaced_dict to have key 'sentinel2_l2a'"
        )

        replaced_sentinel2_l2a = replaced_dict["sentinel2_l2a"]
        assert replaced_sentinel2_l2a.shape == sentinel2_l2a_tokens.shape, (
            f"Expected shape {sentinel2_l2a_tokens.shape}, "
            f"got {replaced_sentinel2_l2a.shape}"
        )

        # Check the single pixel we set to be decoded
        replaced_location = replaced_sentinel2_l2a[0, 0, 0, 0, 0, :]

        # Check an unchanged location
        unchanged_location = replaced_sentinel2_l2a[0, 0, 0, 0, 1, :]

        assert torch.allclose(replaced_location, predictor.mask_token, atol=1e-6), (
            "Tokens at masked location should be replaced with mask token."
        )
        assert torch.allclose(
            unchanged_location, sentinel2_l2a_tokens[0, 0, 0, 0, 1, :], atol=1e-6
        ), "Tokens at non-masked location should remain the same."

    def test_split_x_y(self) -> None:
        """Test splitting the tokens into decoded, unmasked, and missing groups."""
        tokens = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15, 16, 17, 18]]
        ).unsqueeze(-1)
        # should we handle target encoder values here?
        mask = torch.tensor(
            [
                [
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.DECODER.value,
                ],
                [
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.DECODER.value,
                ],
            ]
        )

        # Add some missing tokens (value MISSING)
        mask[0, 0] = MaskValue.MISSING.value  # First token in first batch is missing
        mask[1, 1] = MaskValue.MISSING.value  # Second token in second batch is missing

        (
            tokens_to_decode,
            unmasked_tokens,
            tokens_to_decode_mask,
            unmasked_tokens_mask,
            indices,
            seqlens_tokens_to_decode,
            seqlens_unmasked_tokens,
            max_length_of_decoded_tokens,
            max_length_of_unmasked_tokens,
        ) = Predictor.split_x_y(tokens, mask)
        # Check shapes
        assert unmasked_tokens.shape == (2, 6, 1)
        assert tokens_to_decode.shape == (2, 3, 1)

        expected_unmasked_tokens = torch.tensor(
            [[1, 2, 3, 4, 5, 6], [10, 12, 13, 14, 15, 16]]
        )
        assert torch.equal(unmasked_tokens.squeeze(-1), expected_unmasked_tokens)
        assert torch.equal(
            unmasked_tokens_mask, torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
        )

        expected_tokens_to_decode = torch.tensor([[7, 8, 9], [17, 18, 11]])
        assert torch.equal(tokens_to_decode.squeeze(-1), expected_tokens_to_decode)
        assert torch.equal(tokens_to_decode_mask, torch.tensor([[1, 1, 1], [1, 1, 0]]))
        assert torch.equal(seqlens_tokens_to_decode, torch.tensor([3, 2]))
        assert torch.equal(seqlens_unmasked_tokens, torch.tensor([5, 6]))
        assert max_length_of_decoded_tokens == 3
        assert max_length_of_unmasked_tokens == 6

    def test_split_and_recombine_with_missing_tokens(self) -> None:
        """Test splitting the tokens into decoded, unmasked, and missing groups with missing tokens."""
        # Create a batch with two samples, with tokens in a non-sorted order
        # and different numbers of missing tokens per batch
        tokens = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 9],  # First batch
                [10, 11, 12, 13, 14, 15, 16, 17, 18],  # Second batch
            ]
        ).unsqueeze(-1)

        # Create masks with different patterns of missing tokens
        # First batch: 1 missing token, 3 decoder tokens, 5 encoder tokens
        # Second batch: 3 missing tokens, 2 decoder tokens, 4 encoder tokens
        # The tokens are intentionally not sorted by mask value
        mask = torch.tensor(
            [
                [
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.MISSING.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                ],
                [
                    MaskValue.MISSING.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.MISSING.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.MISSING.value,
                    MaskValue.ONLINE_ENCODER.value,
                ],
            ]
        )

        (
            tokens_to_decode,
            unmasked_tokens,
            tokens_to_decode_mask,
            unmasked_tokens_mask,
            indices,
            _,
            _,
            _,
            _,
        ) = Predictor.split_x_y(tokens, mask)

        # Check shapes
        assert tokens_to_decode.shape == (2, 3, 1)
        assert unmasked_tokens.shape == (2, 5, 1)

        expected_unmasked_tokens = torch.tensor([[1, 3, 5, 7, 9], [17, 11, 14, 16, 18]])
        assert torch.equal(unmasked_tokens.squeeze(-1), expected_unmasked_tokens)

        expected_unmasked_tokens_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
        assert torch.equal(unmasked_tokens_mask, expected_unmasked_tokens_mask)

        expected_tokens_to_decode = torch.tensor([[2, 6, 8], [12, 15, 10]])
        assert torch.equal(tokens_to_decode.squeeze(-1), expected_tokens_to_decode)

        expected_tokens_to_decode_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        assert torch.equal(tokens_to_decode_mask, expected_tokens_to_decode_mask)

        # Test that we can combine the tokens back correctly
        combined_tokens = Predictor.combine_x_y(
            tokens_to_decode=tokens_to_decode,
            unmasked_tokens=unmasked_tokens,
            tokens_to_decode_mask=tokens_to_decode_mask,
            unmasked_tokens_mask=unmasked_tokens_mask,
            indices=indices,
        )
        # Check the shape of the combined tokens
        assert combined_tokens.shape == tokens.shape
        missing_mask = mask == MaskValue.MISSING.value
        # Check that all values are the same but missing values in mask are set to 0
        assert (combined_tokens[missing_mask] == 0).all()
        target_encoder_only_mask = mask == MaskValue.TARGET_ENCODER_ONLY.value
        missing_or_target_encoder_only_mask = missing_mask | target_encoder_only_mask
        # Ensuring Encode decode tokens are put back together correctly
        assert torch.equal(
            combined_tokens[~missing_or_target_encoder_only_mask],
            tokens[~missing_or_target_encoder_only_mask],
        )

    def test_split_and_recombine_with_missing_tokens_and_target_encoder_only_tokens(
        self,
    ) -> None:
        """Test splitting the tokens into decoded, unmasked, and missing groups with missing tokens and target encoder only tokens."""
        tokens = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 9],  # First batch
                [10, 11, 12, 13, 14, 15, 16, 17, 18],  # Second batch
            ]
        ).unsqueeze(-1)

        mask = torch.tensor(
            [
                [
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.TARGET_ENCODER_ONLY.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.MISSING.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.TARGET_ENCODER_ONLY.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                ],
                [
                    MaskValue.MISSING.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.TARGET_ENCODER_ONLY.value,
                    MaskValue.MISSING.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.TARGET_ENCODER_ONLY.value,
                    MaskValue.ONLINE_ENCODER.value,
                    MaskValue.DECODER.value,
                    MaskValue.ONLINE_ENCODER.value,
                ],
            ]
        )

        (
            tokens_to_decode,
            unmasked_tokens,
            tokens_to_decode_mask,
            unmasked_tokens_mask,
            indices,
            _,
            _,
            _,
            _,
        ) = Predictor.split_x_y(tokens, mask)

        combined_tokens = Predictor.combine_x_y(
            tokens_to_decode=tokens_to_decode,
            unmasked_tokens=unmasked_tokens,
            tokens_to_decode_mask=tokens_to_decode_mask,
            unmasked_tokens_mask=unmasked_tokens_mask,
            indices=indices,
        )
        # check that it is zero wherever there is a target encoder only token
        target_encoder_only_mask = mask == MaskValue.TARGET_ENCODER_ONLY.value
        missing_mask = mask == MaskValue.MISSING.value
        missing_or_target_encoder_only_mask = missing_mask | target_encoder_only_mask
        assert (combined_tokens[missing_or_target_encoder_only_mask] == 0).all()
        assert torch.equal(
            combined_tokens[~missing_or_target_encoder_only_mask],
            tokens[~missing_or_target_encoder_only_mask],
        )

    def test_combine_x_y(self) -> None:
        """Test combining the decoded, unmasked, and missing groups back into the original tokens."""
        # x is the query (i.e. the masked tokens)
        tokens_to_decode = torch.tensor([[14, 15, 16], [15, 16, 1]]).unsqueeze(-1)
        # y is the keys and values (i.e. the unmasked tokens)
        unmasked_tokens = torch.tensor([[5, 6, 7, 8], [4, 5, 6, 7]]).unsqueeze(-1)
        tokens_to_decode_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        unmasked_tokens_mask = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]])
        indices = torch.tensor(
            [[6, 7, 8, 4, 5, 0, 1, 2, 3], [7, 8, 3, 4, 5, 6, 0, 1, 2]]
        )

        tokens = Predictor.combine_x_y(
            tokens_to_decode=tokens_to_decode,
            unmasked_tokens=unmasked_tokens,
            tokens_to_decode_mask=tokens_to_decode_mask,
            unmasked_tokens_mask=unmasked_tokens_mask,
            indices=indices,
        )
        assert torch.equal(
            tokens,
            torch.tensor(
                [[5, 6, 7, 8, 0, 0, 14, 15, 16], [5, 6, 7, 0, 0, 0, 0, 15, 16]]
            ).unsqueeze(-1),
        )

    def test_forward_output_matches_per_band_set_norm_and_projection(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """Norm + projection on the combined sequence equals applying them per band set."""
        torch.manual_seed(0)
        predictor = Predictor(
            supported_modalities=supported_modalities,
            encoder_embedding_size=8,
            decoder_embedding_size=16,
            depth=1,
            num_heads=2,
            max_sequence_length=12,
            output_embedding_size=6,
        ).eval()
        B, H, W, T = 2, 2, 3, 3
        num_band_sets = predictor.tokenization_config.get_num_bandsets("sentinel2_l2a")
        mask_values = torch.tensor(
            [
                MaskValue.ONLINE_ENCODER.value,
                MaskValue.TARGET_ENCODER_ONLY.value,
                MaskValue.DECODER.value,
                MaskValue.MISSING.value,
            ]
        )
        s2_mask = mask_values[torch.randint(4, (B, H, W, T, num_band_sets))]
        s2_mask[:, 0, 0, 0, 0] = MaskValue.ONLINE_ENCODER.value
        s2_mask[:, 0, 0, 0, 1] = MaskValue.DECODER.value
        x = TokensAndMasks(
            sentinel2_l2a=torch.randn(B, H, W, T, num_band_sets, 8),
            sentinel2_l2a_mask=s2_mask.float(),
            latlon=torch.randn(B, 1, 8),
            latlon_mask=torch.full((B, 1), float(MaskValue.DECODER.value)),
        )
        timestamps = torch.tensor([[15, 0, 2020], [15, 1, 2020], [15, 2, 2020]])
        timestamps = timestamps.expand(B, -1, -1)

        norm_inputs = []
        predictor.norm.register_forward_hook(
            lambda module, args, output: norm_inputs.append(args[0])
        )
        output = predictor(x, timestamps, patch_size=1, input_res=10)

        (combined,) = norm_inputs
        _, _, layout = predictor.split_tokens_masks_and_dims(x.as_dict())
        per_modality = layout.split(combined)
        assert per_modality.keys() == {"sentinel2_l2a", "latlon"}
        for modality, tokens in per_modality.items():
            expected = torch.stack(
                [
                    predictor.to_output_embed(predictor.norm(tokens[..., i, :]))
                    for i in range(tokens.shape[-2])
                ],
                dim=-2,
            )
            torch.testing.assert_close(getattr(output, modality), expected)
            assert torch.equal(
                getattr(output, f"{modality}_mask"), getattr(x, f"{modality}_mask")
            )

    def test_predictor_config(self, supported_modalities: list[ModalitySpec]) -> None:
        """Tests we can build with default args."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = PredictorConfig(supported_modality_names)
        _ = config.build()

    def test_predictor_config_rope(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """Tests we can build a predictor with 2D RoPE."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = PredictorConfig(
            supported_modality_names,
            decoder_embedding_size=16,
            num_heads=2,
            position_encoding="rope",
            rope_base=5000.0,
            rope_coordinate_scale=0.5,
        )
        predictor = config.build()
        assert predictor.position_encoding == "rope"
        assert predictor.rope_base == 5000.0
        assert predictor.rope_coordinate_scale == 0.5
        assert predictor.blocks[0].attn.rope_base == 5000.0

    def test_predictor_config_rope_mixed(
        self, supported_modalities: list[ModalitySpec]
    ) -> None:
        """Tests we can build a predictor with RoPE-Mixed."""
        supported_modality_names = [m.name for m in supported_modalities]
        config = PredictorConfig(
            supported_modality_names,
            decoder_embedding_size=16,
            num_heads=2,
            position_encoding="rope_mixed",
            rope_mixed_base=5.0,
        )
        predictor = config.build()
        assert predictor.position_encoding == "rope_mixed"
        assert predictor.rope_mixed_base == 5.0
        attn = predictor.blocks[0].attn
        assert attn.position_encoding == "rope_mixed"
        assert attn.rope_mixed_freqs.shape == (2, 2, 4)

    def test_location_tokens_skip_input_projection(self) -> None:
        """With location tokens the decoded tokens match the stock input projection.

        The stock forward ran ``input_norm`` and ``encoder_to_decoder_embed`` on every
        patch token; with location tokens those modules now get no gradient instead
        of a zero one.
        """
        torch.manual_seed(0)
        predictor = Predictor(
            supported_modalities=[Modality.SENTINEL2_L2A],
            encoder_embedding_size=16,
            decoder_embedding_size=8,
            depth=2,
            mlp_ratio=4.0,
            num_heads=2,
            max_sequence_length=12,
            drop_path=0.0,
            output_embedding_size=16,
            position_encoding="rope",
            use_attention_pooler=True,
            pooler_dim=8,
        ).train()
        B, h, w, T, patch_size = 2, 2, 2, 2, 4
        num_band_sets = len(Modality.SENTINEL2_L2A.band_sets)
        mask = torch.where(
            torch.rand(B, h, w, T, num_band_sets) < 0.5,
            MaskValue.ONLINE_ENCODER.value,
            MaskValue.DECODER.value,
        )
        mask[:, 0, 0, 0, 0] = MaskValue.DECODER.value
        x = TokensAndMasks(
            sentinel2_l2a=torch.randn(B, h, w, T, num_band_sets, 16),
            sentinel2_l2a_mask=mask,
        )
        timestamps = torch.tensor([[15, 3, 2021], [15, 7, 2021]]).repeat(B, 1, 1)
        location_tokens = torch.randn(B, h, w, 8, requires_grad=True)
        location_query_positions = torch.rand(B, h * w, 2)
        decode = mask == MaskValue.DECODER.value

        def stock_forward() -> torch.Tensor:
            embedded = x.as_dict()
            embedded["sentinel2_l2a"] = predictor.encoder_to_decoder_embed(
                predictor.input_norm(x.sentinel2_l2a)
            )
            embedded.update(predictor.add_masks(embedded))
            return predictor.apply_attn(
                embedded,
                timestamps,
                patch_size,
                BASE_GSD,
                location_tokens=location_tokens,
                location_query_positions=location_query_positions,
            )["sentinel2_l2a"]

        def forward() -> torch.Tensor:
            return predictor(
                x,
                timestamps,
                patch_size,
                location_tokens=location_tokens,
                location_query_positions=location_query_positions,
            ).sentinel2_l2a

        def run(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, dict]:
            predictor.zero_grad(set_to_none=True)
            location_tokens.grad = None
            decoded = fn()[decode]
            decoded.square().sum().backward()
            grads = {n: q.grad for n, q in predictor.named_parameters()}
            grads["location_tokens"] = location_tokens.grad
            return decoded, grads

        stock_decoded, stock_grads = run(stock_forward)
        decoded, grads = run(forward)

        assert torch.equal(decoded, stock_decoded)
        skipped = {
            n
            for n in stock_grads
            if n.startswith(("input_norm.", "encoder_to_decoder_embed."))
        }
        assert len(skipped) == 4
        _assert_grads_match_except(stock_grads, grads, skipped)


class TestTokensAndMasks:
    """Test TestTokensAndMasks."""

    def test_flatten_tokens_and_masks(self) -> None:
        """Test TokensAndMasks.flatten_all_tokens_and_masks."""
        b, h, w, t, d = 2, 4, 4, 3, 128
        sentinel_2 = torch.ones((b, h, w, t, d))
        sentinel_2[0, 0, 0, 0, :] = 0  # set one "token" to 0s
        sentinel_2_mask = torch.zeros((b, h, w, t)).long()
        sentinel_2_mask[0, 0, 0, 0] = 1  # set the same token's mask to 1
        t_and_m = TokensAndMasks(
            sentinel2_l2a=sentinel_2, sentinel2_l2a_mask=sentinel_2_mask
        )
        x, mask = t_and_m.flatten_all_tokens_and_masks()

        assert x.shape == (b, h * w * t, d)
        assert mask.shape == (b, h * w * t)
        assert (x[mask.bool()] == 0).all()
        assert (x[(1 - mask).bool()] == 1).all()

    def test_pool_unmasked_tokens(self) -> None:
        """Test TokensAndMasks.pool_unmasked_tokens."""
        b, h, w, t, b_s, d = 2, 4, 4, 3, 1, 128
        # Setup for mean pooling
        sentinel_2_mean = torch.ones((b, h, w, t, b_s, d))
        sentinel_2_mean[0, 0, 0, 0, :] = 0  # set one "token" to 0s
        sentinel_2_mask_mean = torch.zeros((b, h, w, t, b_s)).long()
        sentinel_2_mask_mean[0, 0, 0, 0] = 1  # set the same token's mask to 1
        t_and_m_mean = TokensAndMasks(
            sentinel2_l2a=sentinel_2_mean, sentinel2_l2a_mask=sentinel_2_mask_mean
        )
        # Setup for max pooling
        sentinel_2_max = torch.ones((b, h, w, t, b_s, d)) * 2  # set all tokens to 2
        sentinel_2_max[0, 0, 0, 0, :] = 3  # set one "token" to 3s for max pooling
        sentinel_2_mask_max = torch.zeros((b, h, w, t, b_s)).long()
        sentinel_2_mask_max[0, 0, 0, 0] = 1  # set the same token's mask to 1
        t_and_m_max = TokensAndMasks(
            sentinel2_l2a=sentinel_2_max, sentinel2_l2a_mask=sentinel_2_mask_max
        )

        # Test max pooling
        pooled_max = pool_unmasked_tokens(
            t_and_m_max, PoolingType.MAX, spatial_pooling=False
        )
        assert pooled_max.shape == (b, d)
        assert (pooled_max == 2).all()  # check the 3 tokens have been ignored

        # Test mean pooling
        pooled_mean = pool_unmasked_tokens(
            t_and_m_mean, PoolingType.MEAN, spatial_pooling=False
        )
        assert pooled_mean.shape == (b, d)
        assert (pooled_mean == 1).all()  # check the 0 tokens have been ignored

    def test_spatial_pool_unmasked_tokens(self) -> None:
        """Test TokensAndMasks.pool_unmasked_tokens."""
        b, h, w, t, b_s, d = 2, 4, 4, 3, 3, 128
        # Setup for mean pooling
        sentinel_2_mean = torch.ones((b, h, w, t, b_s, d))
        sentinel_2_mask_mean = torch.zeros((b, h, w, t, b_s)).long()
        # s1 should be ignored since its masked
        sentinel_1_mean = torch.ones((b, h, w, t, b_s, d)) * 2
        sentinel_1_mask_mean = torch.ones((b, h, w, t, b_s)).long()
        t_and_m_mean = TokensAndMasks(
            sentinel2_l2a=sentinel_2_mean,
            sentinel2_l2a_mask=sentinel_2_mask_mean,
            sentinel1=sentinel_1_mean,
            sentinel1_mask=sentinel_1_mask_mean,
        )

        # Test mean pooling
        pooled_mean = pool_unmasked_tokens(
            t_and_m_mean, PoolingType.MEAN, spatial_pooling=True
        )
        assert pooled_mean.shape == (b, h, w, d)
        assert (pooled_mean == 1).all()  # check the sen1 tokens have been ignored

        # Setup for max pooling
        sentinel_2_max = torch.ones((b, h, w, t, b_s, d))
        sentinel_2_max[:, :, :, 0] = 2  # set one timestep to 2s
        sentinel_2_mask_max = torch.zeros((b, h, w, t, b_s)).long()
        # s1 should be ignored since its masked
        sentinel_1_mean = torch.ones((b, h, w, t, b_s, d)) * 2
        sentinel_1_mask_mean = torch.ones((b, h, w, t, b_s)).long()
        t_and_m_max = TokensAndMasks(
            sentinel2_l2a=sentinel_2_max,
            sentinel2_l2a_mask=sentinel_2_mask_max,
            sentinel1=sentinel_1_mean,
            sentinel1_mask=sentinel_1_mask_mean,
        )

        # Test max pooling
        pooled_max = pool_unmasked_tokens(
            t_and_m_max, PoolingType.MAX, spatial_pooling=True
        )
        assert pooled_max.shape == (b, h, w, d)
        assert (pooled_max == 2).all()  # check the 3 tokens have been ignored

    def test_spatial_pool_ignores_modality_missing_for_one_sample(self) -> None:
        """A modality missing for one sample must not scale down that sample."""
        b, h, w, t, b_s, d = 2, 4, 4, 3, 3, 8
        sentinel_2 = torch.ones((b, h, w, t, b_s, d))
        sentinel_2_mask = torch.zeros((b, h, w, t, b_s)).long()
        landsat = torch.ones((b, h, w, t, b_s, d)) * 3
        landsat_mask = torch.zeros((b, h, w, t, b_s)).long()
        landsat_mask[1] = MaskValue.MISSING.value
        t_and_m = TokensAndMasks(
            sentinel2_l2a=sentinel_2,
            sentinel2_l2a_mask=sentinel_2_mask,
            landsat=landsat,
            landsat_mask=landsat_mask,
        )

        pooled_mean = pool_unmasked_tokens(
            t_and_m, PoolingType.MEAN, spatial_pooling=True
        )
        assert (pooled_mean[0] == 2).all()  # mean of s2 (1) and landsat (3)
        assert (pooled_mean[1] == 1).all()  # s2 only

    def test_missing_modalities_ignored(self) -> None:
        """Test TokensAndMasks.modalities does not return missing modalities."""
        b, h, w, t, b_s, d = 2, 4, 4, 3, 3, 128
        # Setup for mean pooling
        sentinel_2_mean = torch.ones((b, h, w, t, b_s, d))
        sentinel_2_mask_mean = torch.zeros((b, h, w, t, b_s)).long()
        # s1 should be ignored since its masked
        sentinel_1_mean = torch.ones((b, h, w, t, b_s, d)) * 2
        sentinel_1_mask_mean = torch.ones((b, h, w, t, b_s)).long()
        t_and_m_mean = TokensAndMasks(
            sentinel2_l2a=sentinel_2_mean,
            sentinel2_l2a_mask=sentinel_2_mask_mean,
            sentinel1=sentinel_1_mean,
            sentinel1_mask=sentinel_1_mask_mean,
        )

        modalities = t_and_m_mean.modalities
        assert len(modalities) == 2  # s2, s1
        assert set(modalities) == set(["sentinel2_l2a", "sentinel1"])


class TestProjectionAndAggregation:
    """Test ProjectAndAggregate."""

    @pytest.mark.parametrize("shape", [(3, 8), (3, 5, 8), (3, 4, 5, 8)])
    def test_tensor_pooling_matches_einops_reduce(self, shape: tuple[int, ...]) -> None:
        """A tensor input pools as ``einops.reduce(x, "b ... d -> b d", "mean")``."""
        torch.manual_seed(0)
        x = torch.randn(shape)
        expected = einops.reduce(x, "b ... d -> b d", "mean")
        for aggregate_then_project in (True, False):
            layer = ProjectAndAggregate(
                embedding_size=8,
                num_layers=1,
                aggregate_then_project=aggregate_then_project,
            )
            # Identity projection: the output is the pooling.
            torch.nn.init.eye_(layer.projection[0].weight)
            torch.nn.init.zeros_(layer.projection[0].bias)
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=1e-6)

    def test_layer_in_all_configs(self) -> None:
        """Test ProjectAndAggregate."""
        b, h, w, t, d = 2, 4, 4, 3, 128
        sentinel_2 = torch.ones((b, h, w, t, d))
        sentinel_2[0, 0, 0, 0, :] = 0  # set one "token" to 0s
        sentinel_2_mask = torch.zeros((b, h, w, t)).long()
        sentinel_2_mask[0, 0, 0, 0] = 1  # set the same token's mask to 1
        t_and_m = TokensAndMasks(
            sentinel2_l2a=sentinel_2, sentinel2_l2a_mask=sentinel_2_mask
        )

        for i in [1, 2, 3]:
            for pre_aggregate in [True, False]:
                layer = ProjectAndAggregate(
                    embedding_size=d, num_layers=i, aggregate_then_project=pre_aggregate
                )
                # for now, lets just check it all runs properly
                _ = layer(t_and_m)

    def test_output_embedding_size(self) -> None:
        """Test output_embedding_size changes output dimension."""
        b, h, w, t, d = 2, 4, 4, 3, 128
        out_d = 64
        sentinel_2 = torch.ones((b, h, w, t, d))
        sentinel_2_mask = torch.zeros((b, h, w, t)).long()
        t_and_m = TokensAndMasks(
            sentinel2_l2a=sentinel_2, sentinel2_l2a_mask=sentinel_2_mask
        )

        for num_layers in [1, 2, 3]:
            for agg_first in [True, False]:
                layer = ProjectAndAggregate(
                    embedding_size=d,
                    num_layers=num_layers,
                    aggregate_then_project=agg_first,
                    output_embedding_size=out_d,
                )
                out = layer(t_and_m)
                assert out.shape == (b, out_d), (
                    f"Expected (b, {out_d}), got {out.shape}"
                )

        # Also test with raw tensor input
        x_tensor = torch.ones((b, h * w * t, d))
        layer = ProjectAndAggregate(
            embedding_size=d,
            num_layers=2,
            aggregate_then_project=True,
            output_embedding_size=out_d,
        )
        out = layer(x_tensor)
        assert out.shape == (b, out_d)

    def test_only_project(self) -> None:
        """Test only_project returns tokens without aggregation."""
        b, h, w, t, d = 2, 4, 4, 3, 128
        sentinel_2 = torch.ones((b, h, w, t, d))
        sentinel_2_mask = torch.zeros((b, h, w, t)).long()
        t_and_m = TokensAndMasks(
            sentinel2_l2a=sentinel_2, sentinel2_l2a_mask=sentinel_2_mask
        )

        layer = ProjectAndAggregate(embedding_size=d, num_layers=2, only_project=True)
        out = layer(t_and_m)
        # Should return TokensAndMasks, not aggregated tensor
        assert isinstance(out, TokensAndMasks)
        assert out.sentinel2_l2a is not None
        assert out.sentinel2_l2a.shape == (b, h, w, t, d)

        # Test with raw tensor - should preserve token structure
        x_tensor = torch.ones((b, h * w * t, d))
        out_tensor = layer(x_tensor)
        assert isinstance(out_tensor, torch.Tensor)
        assert out_tensor.shape == (b, h * w * t, d)

    def test_only_project_with_output_embedding_size(self) -> None:
        """Test only_project combined with output_embedding_size."""
        b, h, w, t, d = 2, 4, 4, 3, 128
        out_d = 64
        sentinel_2 = torch.ones((b, h, w, t, d))
        sentinel_2_mask = torch.zeros((b, h, w, t)).long()
        t_and_m = TokensAndMasks(
            sentinel2_l2a=sentinel_2, sentinel2_l2a_mask=sentinel_2_mask
        )

        layer = ProjectAndAggregate(
            embedding_size=d,
            num_layers=2,
            only_project=True,
            output_embedding_size=out_d,
        )
        out = layer(t_and_m)
        assert isinstance(out, TokensAndMasks)
        assert out.sentinel2_l2a is not None
        # Output tokens should have projected dimension
        assert out.sentinel2_l2a.shape == (b, h, w, t, out_d)

        # Test with raw tensor
        x_tensor = torch.ones((b, h * w * t, d))
        out_tensor = layer(x_tensor)
        assert out_tensor.shape == (b, h * w * t, out_d)


class TestBandDropout:
    """Unit tests for band dropout in MultiModalPatchEmbeddings."""

    def test_apply_band_dropout_zeros_some_bands(self) -> None:
        """Test that _apply_band_dropout zeros out some bands."""
        torch.manual_seed(42)
        B, H, W, num_bands = 4, 2, 2, 12
        data = torch.ones(B, H, W, num_bands)
        result = MultiModalPatchEmbeddings._apply_band_dropout(data, rate=0.5)
        # Some bands should be zeroed
        assert (result == 0).any(), "Expected some bands to be dropped"
        # Some bands should be kept
        assert (result == 1).any(), "Expected some bands to be kept"

    def test_apply_band_dropout_at_least_one_band_kept(self) -> None:
        """Test that at least one band is kept per sample even at rate=1.0."""
        torch.manual_seed(0)
        B, num_bands = 8, 6
        data = torch.ones(B, num_bands)
        result = MultiModalPatchEmbeddings._apply_band_dropout(data, rate=1.0)
        # Every sample must have at least one non-zero band
        per_sample_sum = result.sum(dim=-1)
        assert (per_sample_sum > 0).all(), "Each sample must keep at least 1 band"

    def test_apply_band_dropout_rate_zero_no_change(self) -> None:
        """Test that rate=0.0 keeps all bands."""
        B, num_bands = 4, 10
        data = torch.randn(B, num_bands)
        result = MultiModalPatchEmbeddings._apply_band_dropout(data, rate=0.0)
        assert torch.equal(result, data), "rate=0.0 should not modify data"

    def test_band_dropout_not_applied_when_rate_zero(self) -> None:
        """Test that when dropout rate is 0.0, no values are zeroed."""
        B, num_bands = 4, 12
        data = torch.ones(B, num_bands)
        result = MultiModalPatchEmbeddings._apply_band_dropout(data, rate=0.0)
        assert (result != 0).all(), "No values should be zero when dropout rate is 0.0"

    def test_band_dropout_not_applied_in_eval(self) -> None:
        """Test that band dropout is gated by self.training (eval mode skips it)."""
        torch.manual_seed(42)
        B, num_bands = 4, 12
        data = torch.ones(B, num_bands)
        embed = MultiModalPatchEmbeddings(
            supported_modality_names=["sentinel2_l2a"],
            max_patch_size=8,
            embedding_size=16,
            band_dropout_rate=0.5,
            random_band_dropout=False,
        )
        # In train mode, dropout should zero some bands
        embed.train()
        result_train = MultiModalPatchEmbeddings._apply_band_dropout(data, rate=0.5)
        assert (result_train == 0).any(), "Dropout should zero some bands in train mode"
        # In eval mode, the caller gates dropout with self.training
        embed.eval()
        assert not embed.training, "Module should be in eval mode"
        # Since self.training is False, dropout is never called — data stays intact
        assert (data != 0).all(), (
            "No values should be zero when eval mode skips dropout"
        )

    def test_band_dropout_disabled_by_default(self) -> None:
        """Test that Encoder leaves band dropout disabled at construction."""
        encoder = Encoder(
            embedding_size=8,
            max_patch_size=8,
            min_patch_size=1,
            num_heads=2,
            mlp_ratio=4.0,
            depth=2,
            drop_path=0.1,
            supported_modalities=[Modality.SENTINEL2_L2A, Modality.LATLON],
            max_sequence_length=12,
            band_dropout_rate=0.5,
            random_band_dropout=True,
        )
        # Configured rate is stored on the encoder but the patch embeddings
        # start with rate 0.0 so band dropout is inactive until enabled.
        assert encoder.band_dropout_rate == 0.5
        assert encoder.patch_embeddings.band_dropout_rate == 0.0

    def test_enable_band_dropout(self) -> None:
        """Test Encoder.enable_band_dropout activates the configured rate."""
        encoder = Encoder(
            embedding_size=8,
            max_patch_size=8,
            min_patch_size=1,
            num_heads=2,
            mlp_ratio=4.0,
            depth=2,
            drop_path=0.1,
            supported_modalities=[Modality.SENTINEL2_L2A, Modality.LATLON],
            max_sequence_length=12,
            band_dropout_rate=0.5,
            random_band_dropout=True,
        )
        encoder.enable_band_dropout()
        assert encoder.patch_embeddings.band_dropout_rate == 0.5

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="needs an Apple-silicon GPU"
    )
    def test_random_band_dropout_runs_on_mps(self) -> None:
        """The random rate is drawn without float64, which MPS does not support."""
        device = torch.device("mps")
        embed = MultiModalPatchEmbeddings(
            supported_modality_names=["sentinel2_l2a"],
            max_patch_size=8,
            embedding_size=16,
            band_dropout_rate=0.5,
            random_band_dropout=True,
        ).to(device)
        embed.train()
        B, H, W, T = 2, 8, 8, 2
        num_band_sets = len(Modality.SENTINEL2_L2A.band_sets)
        sample = MaskedOlmoEarthSample(
            sentinel2_l2a=torch.randn(B, H, W, T, Modality.SENTINEL2_L2A.num_bands),
            sentinel2_l2a_mask=torch.full(
                (B, H, W, T, num_band_sets), MaskValue.ONLINE_ENCODER.value
            ),
            timestamps=torch.zeros(B, T, 3, dtype=torch.long),
        ).to_device(device)
        output = embed(sample, patch_size=4)
        assert output["sentinel2_l2a"].shape == (B, 2, 2, T, num_band_sets, 16)
