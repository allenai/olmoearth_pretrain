"""Tests for arm H (``scripts/official/ft_efficient/ps8_mae.py``): a v1.3-shaped model plus the v1 MAE reconstructor.

* shapes: every decoder-masked S2/S1/Landsat token is reconstructed to its full patch
  of band values (pixel resolution);
* the latent decoder is untouched: its output is the same with or without the
  reconstructor;
* no leakage: changing the raw values of inputs the online encoder does not see
  (masked or missing tokens) changes neither the latent decoder output nor the
  reconstruction, while changing a visible input does;
* the MAE loss only scores decoder-masked pixels;
* the train module's forward gives finite losses and gradients into the
  reconstructor and the encoder.
"""

from unittest.mock import patch

import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.transform import TransformConfig
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
    ReconstructorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.loss import LossConfig, MAELoss
from olmoearth_pretrain.train.masking import (
    MaskedOlmoEarthSample,
    MaskingConfig,
    MaskValue,
)
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig

B, H, W, T = 2, 16, 16, 3
PATCH_SIZE = 4
SPATIAL_TIME = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
MODALITIES = SPATIAL_TIME + [Modality.WORLDCOVER.name]

TOKENIZATION = TokenizationConfig(
    overrides={
        "landsat": ModalityTokenization(
            band_groups=[list(Modality.LANDSAT.band_order)]
        ),
    }
)


def _make_sample(seed: int = 1234) -> MaskedOlmoEarthSample:
    """Random per-token masks (visible / decoded / missing), repeated to pixels."""
    gen = torch.Generator().manual_seed(seed)
    h_p, w_p = H // PATCH_SIZE, W // PATCH_SIZE
    values = torch.tensor(
        [
            MaskValue.ONLINE_ENCODER.value,
            MaskValue.DECODER.value,
            MaskValue.MISSING.value,
        ]
    )
    fields: dict[str, torch.Tensor] = {}
    for name in SPATIAL_TIME:
        nbs = TOKENIZATION.get_num_bandsets(name)
        token_mask = values[torch.randint(0, 3, (B, h_p, w_p, T, nbs), generator=gen)]
        fields[name] = torch.randn(
            B, H, W, T, Modality.get(name).num_bands, generator=gen
        )
        fields[f"{name}_mask"] = token_mask.repeat_interleave(
            PATCH_SIZE, 1
        ).repeat_interleave(PATCH_SIZE, 2)
    nbs = TOKENIZATION.get_num_bandsets(Modality.WORLDCOVER.name)
    fields["worldcover"] = torch.rand(B, H, W, 1, 1, generator=gen)
    fields["worldcover_mask"] = torch.full(
        (B, H, W, 1, nbs), MaskValue.DECODER.value, dtype=torch.long
    )
    fields["timestamps"] = torch.tensor(
        [[[1, 0, 2020], [1, 3, 2020], [1, 6, 2020]]], dtype=torch.long
    ).expand(B, -1, -1)
    return MaskedOlmoEarthSample(**fields)


def _model_config(reconstructor: bool = True) -> LatentMIMConfig:
    """Small v1.3-shaped model (AttentionPooler, 2D-RoPE decoder) + v1 reconstructor."""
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
    )
    reconstructor_config = None
    if reconstructor:
        recon_decoder = PredictorConfig(
            supported_modality_names=SPATIAL_TIME,
            encoder_embedding_size=32,
            decoder_embedding_size=32,
            num_heads=2,
            depth=1,
            mlp_ratio=2.0,
            max_sequence_length=12,
            drop_path=0.0,
            position_encoding="rope_3d_mixed",
            rope_mixed_base=10000.0,
            tokenization_config=TOKENIZATION,
        )
        reconstructor_config = ReconstructorConfig(
            decoder_config=recon_decoder,
            supported_modality_names=SPATIAL_TIME,
            max_patch_size=PATCH_SIZE,
            tokenization_config=TOKENIZATION,
        )
    return LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        projection_only_target=True,
        reconstructor_config=reconstructor_config,
    )


def _build_model() -> LatentMIM:
    torch.manual_seed(0)
    model = _model_config().build()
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
        sel = mask[..., ch2bs] == MaskValue.ONLINE_ENCODER.value
        if not visible:
            sel = ~sel
        updates[name] = data + 7.0 * sel.to(data.dtype) * torch.randn_like(data)
    return sample._replace(**updates)


def _forward(model: LatentMIM, sample: MaskedOlmoEarthSample):
    with torch.no_grad():
        return model.forward(sample, PATCH_SIZE)


def test_reconstruction_shapes() -> None:
    """Full-patch, pixel-resolution reconstruction of every band of S2/S1/Landsat."""
    model = _build_model()
    reconstructed = _forward(model, _make_sample())[3]
    assert reconstructed is not None
    assert set(reconstructed.modalities) == set(SPATIAL_TIME)
    for name in SPATIAL_TIME:
        pred = getattr(reconstructed, name)
        assert pred.shape == (B, H, W, T, Modality.get(name).num_bands)
        assert torch.isfinite(pred).all()


def test_latent_decoder_untouched() -> None:
    """The reconstructor is a side branch: the latent decoder output does not change."""
    model = _build_model()
    sample = _make_sample()
    with_recon = _forward(model, sample)[1]
    reconstructor = model.reconstructor
    model.reconstructor = None
    without = _forward(model, sample)[1]
    model.reconstructor = reconstructor
    for name in MODALITIES:
        torch.testing.assert_close(getattr(with_recon, name), getattr(without, name))


def test_no_leakage_from_invisible_inputs() -> None:
    """Invisible (masked/missing) inputs change neither decoder nor reconstruction."""
    model = _build_model()
    sample = _make_sample()
    base = _forward(model, sample)
    hidden = _forward(model, _perturb(sample, visible=False))
    shown = _forward(model, _perturb(sample, visible=True))
    for name in MODALITIES:
        torch.testing.assert_close(getattr(hidden[1], name), getattr(base[1], name))
    for name in SPATIAL_TIME:
        torch.testing.assert_close(getattr(hidden[3], name), getattr(base[3], name))
    assert any(
        not torch.allclose(getattr(shown[3], n), getattr(base[3], n))
        for n in SPATIAL_TIME
    )


def test_mae_loss_scores_only_decoder_pixels() -> None:
    """Changing predictions outside decoder-masked pixels leaves the loss unchanged."""
    model = _build_model()
    sample = _make_sample()
    reconstructed = _forward(model, sample)[3]
    loss_fn = MAELoss(
        loss_function="SmoothL1Loss",
        beta=0.1,
        only_decode=True,
        tokenization_config=TOKENIZATION,
    )
    base = loss_fn.compute(reconstructed, sample)
    off = {}
    on = {}
    for name in SPATIAL_TIME:
        pred = getattr(reconstructed, name)
        mask = getattr(sample, f"{name}_mask")
        ch2bs = torch.zeros(pred.shape[-1], dtype=torch.long)
        for bs_idx, idxs in enumerate(TOKENIZATION.get_bandset_indices(name)):
            ch2bs[idxs] = bs_idx
        decode = (mask[..., ch2bs] == MaskValue.DECODER.value).to(pred.dtype)
        noise = 5.0 * torch.randn_like(pred)
        off[name] = pred + noise * (1 - decode)
        on[name] = pred + noise * decode
    loss_off = loss_fn.compute(reconstructed._replace(**off), sample)
    loss_on = loss_fn.compute(reconstructed._replace(**on), sample)
    torch.testing.assert_close(loss_off, base)
    assert not torch.allclose(loss_on, base)


def test_train_module_forward() -> None:
    """Finite loss, MAE metric logged, gradients into reconstructor and encoder."""
    torch.manual_seed(0)
    model: LatentMIM = _model_config().build()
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
        mae_loss_config=LossConfig(
            loss_config={
                "type": "mae",
                "loss_function": "SmoothL1Loss",
                "beta": 0.1,
                "weight": 1.0,
                "only_decode": True,
                "tokenization_config": TOKENIZATION.as_dict(),
            }
        ),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={modality: 0 for modality in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    loss, _latent, _decoded, _target, metrics = train_module.model_forward(
        _make_sample(), PATCH_SIZE, train_module.token_exit_cfg
    )
    assert torch.isfinite(loss)
    assert metrics is not None and torch.isfinite(metrics["mae_loss"])
    assert metrics["mae_loss"] > 0
    loss.backward()
    assert model.reconstructor is not None
    for module in (model.reconstructor, model.encoder):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)
