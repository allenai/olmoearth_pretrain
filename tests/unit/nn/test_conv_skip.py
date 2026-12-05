"""Tests for the conv skip path and pixel reconstruction head (``nn/conv_skip.py``).

* shapes of the conv features and of the per-cell reads;
* no leakage: changing the raw values of any input the online encoder does not see
  (masked or missing tokens) changes neither the conv features nor the decoder output,
  while changing a visible input does;
* the train module's forward with pixel targets, the conv skip path and the pixel
  reconstruction loss gives finite losses and gradients into the conv stem.
"""

from unittest.mock import patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.transform import TransformConfig
from olmoearth_pretrain.nn.conv_skip import (
    ConvSkip,
    ConvSkipConfig,
    gather_conv_features,
)
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.nn.pixel_targets import (
    offsets_to_query_shift,
    sample_pixel_offsets,
)
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import (
    MaskedOlmoEarthSample,
    MaskingConfig,
    MaskValue,
)
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig

B, H, W, T = 2, 16, 16, 3
PATCH_SIZE = 4
CONV_DIM = 8
SPATIAL_TIME = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
MODALITIES = SPATIAL_TIME + [Modality.WORLDCOVER.name]

TOKENIZATION = TokenizationConfig(
    overrides={
        "sentinel2_l2a": ModalityTokenization(
            band_groups=[list(Modality.SENTINEL2_L2A.band_order)]
        ),
        "landsat": ModalityTokenization(
            band_groups=[list(Modality.LANDSAT.band_order)]
        ),
    }
)


def _num_bandsets(name: str) -> int:
    return TOKENIZATION.get_num_bandsets(name)


def _make_sample(seed: int = 1234) -> MaskedOlmoEarthSample:
    """Random per-token masks (visible / decoded / missing), repeated to pixels."""
    gen = torch.Generator().manual_seed(seed)
    h_p, w_p = H // PATCH_SIZE, W // PATCH_SIZE
    fields: dict[str, torch.Tensor] = {}
    for name in SPATIAL_TIME:
        spec = Modality.get(name)
        nbs = _num_bandsets(name)
        token_mask = torch.randint(0, 3, (B, h_p, w_p, T, nbs), generator=gen)
        # 0 -> ONLINE_ENCODER, 1 -> DECODER, 2 -> MISSING
        token_mask = torch.tensor(
            [
                MaskValue.ONLINE_ENCODER.value,
                MaskValue.DECODER.value,
                MaskValue.MISSING.value,
            ]
        )[token_mask]
        mask = token_mask.repeat_interleave(PATCH_SIZE, 1).repeat_interleave(
            PATCH_SIZE, 2
        )
        fields[name] = torch.randn(B, H, W, T, spec.num_bands, generator=gen)
        fields[f"{name}_mask"] = mask
    nbs = _num_bandsets(Modality.WORLDCOVER.name)
    fields["worldcover"] = torch.rand(B, H, W, 1, 1, generator=gen)
    fields["worldcover_mask"] = torch.full(
        (B, H, W, 1, nbs), MaskValue.DECODER.value, dtype=torch.long
    )
    fields["timestamps"] = torch.tensor(
        [[[1, 0, 2020], [1, 3, 2020], [1, 6, 2020]]], dtype=torch.long
    ).expand(B, -1, -1)
    return MaskedOlmoEarthSample(**fields)


def _model_config(pixel_recon: bool = False) -> LatentMIMConfig:
    """Small v1.3-shaped model (AttentionPooler, 2D-RoPE decoder) with a conv skip."""
    encoder_config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=32,
        num_heads=2,
        depth=2,
        mlp_ratio=2.0,
        max_patch_size=PATCH_SIZE,
        min_patch_size=PATCH_SIZE,
        max_sequence_length=12,
        drop_path=0.0,
        position_encoding="rope",
        tokenization_config=TOKENIZATION,
        attention_pooler_config=AttentionPoolerConfig(pooler_dim=16, pooler_depth=1),
        conv_skip_config=ConvSkipConfig(
            modalities=SPATIAL_TIME, hidden_dim=8, out_dim=CONV_DIM
        ),
    )
    decoder_config = PredictorConfig(
        supported_modality_names=MODALITIES,
        encoder_embedding_size=32,
        decoder_embedding_size=16,
        num_heads=2,
        depth=1,
        mlp_ratio=2.0,
        max_sequence_length=12,
        drop_path=0.0,
        position_encoding="rope",
        tokenization_config=TOKENIZATION,
        use_attention_pooler=True,
        pooler_dim=16,
        conv_skip_dim=CONV_DIM,
    )
    return LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        projection_only_target=True,
        pixel_recon_modalities=SPATIAL_TIME if pixel_recon else None,
    )


def _build_model(pixel_recon: bool = False) -> LatentMIM:
    torch.manual_seed(0)
    model = _model_config(pixel_recon).build()
    # The decoder's conv projection is zero-initialized; randomize it so the
    # leakage test exercises the conv path end to end.
    torch.nn.init.normal_(model.decoder.conv_skip_proj.weight, std=0.5)
    model.eval()
    return model


def _perturb(sample: MaskedOlmoEarthSample, visible: bool) -> MaskedOlmoEarthSample:
    """Add noise to every pixel that is (in)visible to the online encoder."""
    updates = {}
    for name in SPATIAL_TIME:
        data = getattr(sample, name)
        mask = getattr(sample, f"{name}_mask")
        ch2bs = torch.zeros(data.shape[-1], dtype=torch.long)
        for bs_idx, idxs in enumerate(TOKENIZATION.get_bandset_indices(name)):
            ch2bs[idxs] = bs_idx
        ch_mask = mask[..., ch2bs]
        sel = ch_mask == MaskValue.ONLINE_ENCODER.value
        if not visible:
            sel = ~sel
        updates[name] = data + 7.0 * sel.to(data.dtype) * torch.randn_like(data)
    return sample._replace(**updates)


def _forward(model: LatentMIM, sample: MaskedOlmoEarthSample, offsets: torch.Tensor):
    with torch.no_grad():
        return model.forward(
            sample,
            PATCH_SIZE,
            query_pixel_shift=offsets_to_query_shift(offsets, PATCH_SIZE),
            pixel_offsets=offsets,
        )


def test_conv_skip_shapes() -> None:
    """Mean is [B, H, W, C]; reads are per token cell."""
    model = _build_model()
    sample = _make_sample()
    assert model.encoder.conv_skip is not None
    feats = model.encoder.conv_skip(sample, visible_only=True)
    assert feats["mean"].shape == (B, H, W, CONV_DIM)
    assert feats["count"].shape == (B, H, W)
    offsets = sample_pixel_offsets(
        B, (H // PATCH_SIZE, W // PATCH_SIZE), PATCH_SIZE, torch.device("cpu")
    )
    mean_q = gather_conv_features(feats, PATCH_SIZE, offsets)
    assert mean_q.shape == (B, H // PATCH_SIZE, W // PATCH_SIZE, CONV_DIM)
    r = 1 * PATCH_SIZE + int(offsets[0, 1, 2, 0])
    c = 2 * PATCH_SIZE + int(offsets[0, 1, 2, 1])
    torch.testing.assert_close(mean_q[0, 1, 2], feats["mean"][0, r, c])


def test_temporal_summary_matches_reference() -> None:
    """Masked mean/std over time equal a direct computation on the visible values."""
    torch.manual_seed(0)
    data = torch.randn(2, 3, 3, 5, 4)
    vis = torch.rand(2, 3, 3, 5, 4) > 0.4
    out = ConvSkip.temporal_summary(data, vis)
    assert out.shape == (2, 3, 3, 9)
    for idx in [(0, 0, 0, 1), (1, 2, 1, 3), (0, 1, 2, 0)]:
        b, i, j, ch = idx
        vals = data[b, i, j, :, ch][vis[b, i, j, :, ch]]
        exp_mean = vals.mean() if len(vals) else torch.tensor(0.0)
        exp_std = vals.std(unbiased=False) if len(vals) > 1 else torch.tensor(0.0)
        torch.testing.assert_close(out[b, i, j, ch], exp_mean)
        torch.testing.assert_close(out[b, i, j, 4 + ch], exp_std, atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("pixel_recon", [False, True])
def test_no_leakage_from_invisible_inputs(pixel_recon: bool) -> None:
    """Invisible (masked/missing) inputs change nothing the decoder or loss inputs see."""
    model = _build_model(pixel_recon)
    sample = _make_sample()
    offsets = sample_pixel_offsets(
        B, (H // PATCH_SIZE, W // PATCH_SIZE), PATCH_SIZE, torch.device("cpu")
    )
    base = _forward(model, sample, offsets)
    hidden = _forward(model, _perturb(sample, visible=False), offsets)
    shown = _forward(model, _perturb(sample, visible=True), offsets)

    feats_base = model.encoder.conv_skip(sample, visible_only=True)
    feats_hidden = model.encoder.conv_skip(
        _perturb(sample, visible=False), visible_only=True
    )
    for key in ("mean", "count"):
        torch.testing.assert_close(feats_hidden[key], feats_base[key])

    decoded_base, decoded_hidden, decoded_shown = base[1], hidden[1], shown[1]
    for name in MODALITIES:
        torch.testing.assert_close(
            getattr(decoded_hidden, name), getattr(decoded_base, name)
        )
    assert any(
        not torch.allclose(getattr(decoded_shown, n), getattr(decoded_base, n))
        for n in MODALITIES
    )
    if pixel_recon:
        recon_base, recon_hidden = base[3], hidden[3]
        for name in SPATIAL_TIME:
            torch.testing.assert_close(
                getattr(recon_hidden, name), getattr(recon_base, name)
            )


def test_conv_query_reaches_only_decoded_tokens() -> None:
    """With zero-init projections the decoder output equals the no-conv-skip output."""
    torch.manual_seed(0)
    model = _model_config().build()
    model.eval()
    sample = _make_sample()
    offsets = sample_pixel_offsets(
        B, (H // PATCH_SIZE, W // PATCH_SIZE), PATCH_SIZE, torch.device("cpu")
    )
    with_conv = _forward(model, sample, offsets)[1]
    conv_skip = model.encoder.conv_skip
    model.encoder.conv_skip = None
    without = _forward(model, sample, offsets)[1]
    model.encoder.conv_skip = conv_skip
    for name in MODALITIES:
        torch.testing.assert_close(getattr(with_conv, name), getattr(without, name))


@pytest.mark.parametrize("pixel_recon", [False, True])
def test_train_module_forward(pixel_recon: bool) -> None:
    """Finite loss, gradients into the conv stem, MAE metric logged with the head."""
    torch.manual_seed(0)
    model: LatentMIM = _model_config(pixel_recon).build()
    torch.nn.init.normal_(model.decoder.conv_skip_proj.weight, std=0.1)
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4),
        rank_microbatch_size=B,
        loss_config=LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
                "same_target_threshold": 0.999,
            }
        ),
        mae_loss_config=(
            LossConfig(
                loss_config={
                    "type": "mae",
                    "loss_function": "SmoothL1Loss",
                    "beta": 0.1,
                    "weight": 1.0,
                    "tokenization_config": TOKENIZATION.as_dict(),
                }
            )
            if pixel_recon
            else None
        ),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={modality: 0 for modality in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        pixel_targets=True,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    sample = _make_sample()
    loss, _latent, decoded, _target, metrics = train_module.model_forward(
        sample, PATCH_SIZE, train_module.token_exit_cfg
    )
    assert torch.isfinite(loss)
    assert ("mae_loss" in (metrics or {})) == pixel_recon
    if pixel_recon:
        assert torch.isfinite(metrics["mae_loss"])
    loss.backward()
    stem_grads = [
        p.grad for p in model.encoder.conv_skip.parameters() if p.grad is not None
    ]
    assert stem_grads and all(torch.isfinite(g).all() for g in stem_grads)
    assert any(g.abs().sum() > 0 for g in stem_grads)
