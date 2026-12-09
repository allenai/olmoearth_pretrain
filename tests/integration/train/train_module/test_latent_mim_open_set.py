"""Integration test: a LatentMIM train step with the per-pixel open-set head (run O)."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
from olmoearth_pretrain.nn.open_set_pixel_head import OpenSetPixelHeadConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig

MODALITIES = [Modality.SENTINEL2_L2A.name]


class _Trainer:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.global_step = 0
        self.max_steps = 10

    def record_metric(self, name, value, reduce_type=None, namespace=None) -> None:
        self.metrics[name] = value


def _model_config(tmp_path: Path) -> LatentMIMConfig:
    mapping = {
        "open_set": {
            "num_classes": 4,
            "classes": [
                {"global_id": i, "name": n}
                for i, n in enumerate(["Wheat", "Other", "Building", "Road"])
            ],
            "training_datasets": [{"global_ids": [0, 1]}, {"global_ids": [2, 3]}],
        },
        "open_set_regression": {"datasets": [{"value_range": [0.0, 1.0]}]},
    }
    (tmp_path / "class_mapping.json").write_text(json.dumps(mapping))
    common = dict(
        supported_modality_names=MODALITIES,
        num_heads=2,
        depth=1,
        mlp_ratio=1.0,
        max_sequence_length=12,
        drop_path=0.0,
        spatial_pos_encoding="rope",
    )
    return LatentMIMConfig(
        encoder_config=EncoderConfig(
            embedding_size=16,
            max_patch_size=8,
            min_patch_size=1,
            attention_pooler_config=AttentionPoolerConfig(
                pooler_dim=16, pooler_depth=1
            ),
            **common,
        ),
        decoder_config=PredictorConfig(
            encoder_embedding_size=16,
            decoder_embedding_size=16,
            use_attention_pooler=True,
            pooler_dim=16,
            **common,
        ),
        projection_only_target=True,
        open_set_head_config=OpenSetPixelHeadConfig(
            pixel_embedding_dim=8,
            max_pixels_per_sample=16,
            class_mapping_path=str(tmp_path / "class_mapping.json"),
        ),
    )


def _batch(b: int = 4, hw: int = 8, t: int = 2) -> MaskedOlmoEarthSample:
    s2 = torch.randn(b, hw, hw, t, 12)
    mask = torch.full((b, hw, hw, t, 3), MaskValue.ONLINE_ENCODER.value)
    mask[:, : hw // 2] = MaskValue.DECODER.value
    labels = torch.randint(0, 4, (b, hw, hw, 1, 1)).float()
    labels[0] = 65535  # sample 0 unlabeled
    reg = torch.zeros(b, hw, hw, 1, 2)
    reg[1, ..., 0, 0] = 1
    reg[1, ..., 0, 1] = 30000
    days = torch.randint(1, 25, (b, t, 1))
    months = torch.randint(0, 12, (b, t, 1))
    years = torch.full((b, t, 1), 2021)
    return MaskedOlmoEarthSample(
        timestamps=torch.cat([days, months, years], -1),
        sentinel2_l2a=s2,
        sentinel2_l2a_mask=mask,
        open_set=labels,
        open_set_mask=torch.full_like(labels, MaskValue.DECODER.value),
        open_set_regression=reg,
        open_set_regression_mask=torch.full_like(reg[..., :1], MaskValue.DECODER.value),
    )


def test_train_step_with_open_set_head(tmp_path: Path, set_random_seeds: None) -> None:
    """The open-set loss enters the total loss and reaches the location-token pooler."""
    model = _model_config(tmp_path).build()
    assert model.open_set_head is not None
    train_module = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=4,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in MODALITIES},
        pixel_targets=True,
        ema_decay=(1.0, 1.0),
    ).build(model, device="cpu")
    batch = _batch()

    loss, _, _, _, metrics = train_module.model_forward(
        batch, 2, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics["open_set/ce_samples"] == 3
    assert metrics["open_set/mse_samples"] == 1
    assert metrics["open_set/loss"] > 0
    model.zero_grad()
    open_set_loss = model.open_set_head(
        model.encoder(batch, patch_size=2, location_query_patch_size=2)[
            "location_tokens"
        ],
        batch,
    )[0]
    open_set_loss.backward()
    assert model.encoder.attention_pooler.learned_query.grad is not None
    assert model.open_set_head.pixel_proj.weight.grad.abs().sum() > 0

    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        trainer = _Trainer()
        train_module.on_attach = MagicMock(return_value=None)  # type: ignore
        train_module._attach_trainer(trainer)
        train_module.train_batch((2, batch, 1))
    assert any("+open_set" in k for k in trainer.metrics)
    assert "open_set/ce" in trainer.metrics and "open_set/mse" in trainer.metrics
