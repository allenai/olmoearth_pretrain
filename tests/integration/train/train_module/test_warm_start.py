"""Integration tests for warm-starting a model from another pretraining checkpoint."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.collate import collate_single_masked_batched
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.data.transform import TransformConfig
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)
from olmoearth_pretrain.train.warm_start import warm_start_from_state_dict

torch.set_default_device("cpu")

MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.WORLDCOVER.name,
    Modality.LATLON.name,
]
POOLER = "encoder.attention_pooler."


def _model_config(pooler_depth: int) -> LatentMIMConfig:
    """A small v1.3-shaped LatentMIM with the given AttentionPooler depth."""
    encoder_config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=32,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.0,
        max_sequence_length=12,
        position_encoding="rope_3d_mixed",
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=32,
            pooler_depth=pooler_depth,
            attn_dim=32,
            per_depth_read_proj=True,
            student_dims=[8],
        ),
    )
    predictor_config = PredictorConfig(
        supported_modality_names=MODALITIES,
        encoder_embedding_size=32,
        decoder_embedding_size=32,
        depth=2,
        mlp_ratio=1.0,
        num_heads=2,
        max_sequence_length=12,
        position_encoding="rope",
        use_attention_pooler=True,
        pooler_dim=32,
    )
    return LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=predictor_config,
        projection_only_target=True,
    )


def _randomize(model: LatentMIM, seed: int) -> LatentMIM:
    """Random weights everywhere, so no tensor is at its init value (norms, biases)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.1)
    return model


@pytest.fixture
def source() -> LatentMIM:
    """The source model: pooler depth 1 (a single shared input norm)."""
    return _randomize(_model_config(1).build(), seed=1)


@pytest.fixture
def source_dir(tmp_path: Path, source: LatentMIM) -> Path:
    """The source as a checkpoint directory (config.json + weights.pth)."""
    out = tmp_path / "source"
    out.mkdir()
    config = {"model": _model_config(1).as_config_dict()}
    (out / "config.json").write_text(json.dumps(config))
    torch.save(source.state_dict(), out / "weights.pth")
    return out


def _check_copied(model: LatentMIM, source: LatentMIM) -> None:
    src = source.state_dict()
    dst = model.state_dict()
    for key, value in src.items():
        key = key.replace(f"{POOLER}input_norm.", f"{POOLER}input_norms.0.")
        assert torch.equal(dst[key], value), key


def test_deeper_pooler_report(source: LatentMIM) -> None:
    """Everything of the source is copied; the extra pooler layers are the identity."""
    model = _randomize(_model_config(3).build(), seed=2)
    report = warm_start_from_state_dict(model, source.state_dict())
    assert report.shape_mismatch == []
    assert report.unused_source == []
    assert len(report.copied) == len(source.state_dict())
    _check_copied(model, source)
    # Not in the source: layers 1 and 2 of the pooler (blocks, norms, K/V projections).
    assert report.not_in_source
    for key in report.not_in_source:
        assert key.startswith(POOLER), key
        assert key.split(".")[3] in ("1", "2"), key
    dst = model.state_dict()
    assert report.zeroed
    for key in report.zeroed:
        assert key.split(".")[3] in ("1", "2"), key
        assert not dst[key].any(), key
    # The rest of the extra layers keeps its (here random) initialisation.
    untouched = set(report.not_in_source) - set(report.zeroed)
    assert all(dst[key].any() for key in untouched)


def test_deeper_pooler_computes_the_source(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    source: LatentMIM,
) -> None:
    """The warm-started model's patch and location tokens equal the source's."""
    model = _randomize(_model_config(3).build(), seed=2)
    warm_start_from_state_dict(model, source.state_dict())
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    patch_size, batch = collate_single_masked_batched(
        samples_without_missing_modalities,
        transform=None,
        masking_strategy=masking_strategy,
    )[:2]
    model.eval()
    source.eval()
    with torch.no_grad():
        for query_patch_size in (None, 1):
            ours = model.encoder(
                batch, patch_size, location_query_patch_size=query_patch_size
            )
            theirs = source.encoder(
                batch, patch_size, location_query_patch_size=query_patch_size
            )
            assert torch.allclose(
                ours["location_tokens"], theirs["location_tokens"], atol=1e-6
            )
            assert torch.allclose(
                ours["student_location_tokens"],
                theirs["student_location_tokens"],
                atol=1e-6,
            )
            for name in ("sentinel2_l2a", "sentinel1"):
                assert torch.equal(
                    getattr(ours["tokens_and_masks"], name),
                    getattr(theirs["tokens_and_masks"], name),
                )


def test_same_architecture_is_a_plain_copy(source: LatentMIM) -> None:
    """With the same architecture nothing is renamed, zeroed or left out."""
    model = _randomize(_model_config(1).build(), seed=2)
    report = warm_start_from_state_dict(model, source.state_dict())
    assert report.not_in_source == [] and report.zeroed == []
    for key, value in source.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


def test_train_module_init_checkpoint(source: LatentMIM, source_dir: Path) -> None:
    """``init_checkpoint`` warm-starts the model the optimizer is built on."""
    model = _model_config(3).build()
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=3,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        init_checkpoint=str(source_dir),
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    report = train_module.warm_start_report
    assert report is not None and report.shape_mismatch == []
    assert train_module.model is model
    _check_copied(model, source)
