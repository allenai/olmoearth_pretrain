"""A v1.3-shaped model with the fixed-input highres modalities as encoded inputs.

Attention-pooler register bottleneck, 2D-RoPE decoder, projection-only target, a
supervision head on a decode-only map and the location-token student, on a batch
masked by ``random_time_with_decode``: highres holds token_pixels (32) pixels per
token at every patch size and is present at one timestep, missing in one sample and
NIR-less in another. Loss and gradients are finite and highres is decoded on the
S2 token grid.
"""

from unittest.mock import patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.transform import TransformConfig
from olmoearth_pretrain.datatypes import OlmoEarthSample
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.nn.location_token_distillation_head import (
    LocationTokenDistillationHeadConfig,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionHeadConfig,
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig, MaskValue
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

S2 = Modality.SENTINEL2_L2A.name
S1 = Modality.SENTINEL1.name
HR = Modality.HIGHRES.name
HR_NIR = Modality.HIGHRES_NIR.name
SRTM = Modality.SRTM.name
TP = Modality.HIGHRES.token_pixels
B, H, T = 4, 8, 3
TOKENIZATION = TokenizationConfig(
    overrides={
        S2: ModalityTokenization(band_groups=[Modality.SENTINEL2_L2A.band_order]),
    }
)


def _batch(patch_size: int) -> OlmoEarthSample:
    """S2 + S1 + highres + highres_nir + srtm, already normalized.

    highres is at t=1 only; sample 2 has no highres at all and sample 3 no NIR.
    """
    assert TP is not None
    g = torch.Generator().manual_seed(7)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    size = H // patch_size * TP
    hr = torch.full((B, size, size, T, 3), float(MISSING_VALUE))
    hr[:, :, :, 1] = rand(B, size, size, 3)
    hr[2] = MISSING_VALUE
    nir = hr[..., :1].clone()
    nir[3] = MISSING_VALUE
    return OlmoEarthSample(
        sentinel2_l2a=rand(B, H, H, T, Modality.SENTINEL2_L2A.num_bands),
        sentinel1=rand(B, H, H, T, Modality.SENTINEL1.num_bands),
        highres=hr,
        highres_nir=nir,
        srtm=rand(B, H, H, 1, Modality.SRTM.num_bands),
        timestamps=torch.tensor(
            [[[1, 0, 2025], [15, 4, 2025], [1, 9, 2025]]], dtype=torch.long
        ).expand(B, -1, -1),
    )


def _model(encoded: list[str]) -> LatentMIM:
    encoder_config = EncoderConfig(
        supported_modality_names=encoded,
        embedding_size=32,
        num_heads=2,
        depth=2,
        mlp_ratio=2.0,
        max_patch_size=8,
        min_patch_size=1,
        max_sequence_length=12,
        drop_path=0.0,
        position_encoding="rope",
        tokenization_config=TOKENIZATION,
        patch_embed_hidden_sizes=[8],
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=16,
            pooler_depth=1,
            per_depth_read_proj=True,
            attn_dim=32,
            student_dims=[16, 8],
            student_output_norm=True,
        ),
    )
    decoder_config = PredictorConfig(
        supported_modality_names=encoded,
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
    return LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        projection_only_target=True,
        supervision_head_config=SupervisionHeadConfig(
            modality_configs={
                SRTM: SupervisionModalityConfig(
                    task_type=SupervisionTaskType.REGRESSION,
                    num_output_channels=Modality.SRTM.num_bands,
                    regression_loss_type="l1",
                )
            }
        ),
        location_token_distillation_head_config=LocationTokenDistillationHeadConfig(
            back_projection_hidden=8
        ),
    ).build()


def _train_module(model: LatentMIM) -> LatentMIMTrainModule:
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
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={modality: 0 for modality in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        return config.build(model, device=torch.device("cpu"))


@pytest.mark.parametrize("patch_size", [1, 2, 4, 8])
def test_v13_shaped_forward_with_highres(patch_size: int) -> None:
    """Finite loss/gradients; highres decoded on the S2 grid; absent highres missing."""
    torch.manual_seed(patch_size)
    encoded = [S2, S1, HR, HR_NIR, SRTM]
    masking = MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode",
            "encode_ratio": 0.5,
            "decode_ratio": 0.5,
            "random_ratio": 0.5,
            "only_decode_modalities": [SRTM],
        },
        tokenization_config=TOKENIZATION,
    ).build()
    masked = masking.apply_mask(_batch(patch_size), patch_size)
    assert masked.highres_mask is not None and masked.highres_nir_mask is not None
    missing = MaskValue.MISSING.value
    assert (masked.highres_mask[2] == missing).all()
    assert (masked.highres_nir_mask[3] == missing).all()
    assert (masked.highres_mask[:, :, :, 0] == missing).all()
    assert not (masked.highres_mask[0, :, :, 1] == missing).any()

    model = _model(encoded)
    train_module = _train_module(model)
    loss, _latent, decoded, target_output, _metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert torch.isfinite(loss)
    for name in (HR, HR_NIR):
        for out in (decoded, target_output):
            tokens = getattr(out, name)
            assert tokens is not None and torch.isfinite(tokens).all(), name
        assert getattr(decoded, name).shape[1:3] == (H // patch_size, H // patch_size)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(g).all() for g in grads.values())
    assert any("per_modality_embeddings.highres." in n for n in grads)
    assert any("per_modality_embeddings.highres_nir." in n for n in grads)
