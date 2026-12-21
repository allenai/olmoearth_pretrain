"""Integration tests for the frozen-teacher token-feature distillation."""

import copy
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.collate import collate_single_masked_batched
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.data.transform import TransformConfig
from olmoearth_pretrain.datatypes import MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.nn.utils import unpack_encoder_output
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.token_feature_distill import (
    first_samples,
    token_feature_distill_loss,
)
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)

from .helper import check_loss_is_a_reasonable_value

torch.set_default_device("cpu")

MODALITIES = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.WORLDCOVER.name,
    Modality.LATLON.name,
]
DISTILL_MODALITIES = [Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name]
TEACHER_DIM = 32
STUDENT_DIM = 16


def _model_config(
    embedding_size: int, feature_distill_dim: int | None = None
) -> LatentMIMConfig:
    """A small v1.3-shaped LatentMIM whose encoder is ``embedding_size`` wide."""
    encoder_config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=embedding_size,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.0,
        max_sequence_length=12,
        position_encoding="rope_3d_mixed",
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=32,
            pooler_depth=1,
            attn_dim=embedding_size,
            per_depth_read_proj=True,
        ),
    )
    predictor_config = PredictorConfig(
        supported_modality_names=MODALITIES,
        encoder_embedding_size=embedding_size,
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
        feature_distill_dim=feature_distill_dim,
    )


@pytest.fixture
def teacher_dir(tmp_path: Path) -> Path:
    """A teacher checkpoint (config.json + weights.pth) as the loader reads it."""
    torch.manual_seed(123)
    config = _model_config(TEACHER_DIM)
    teacher = config.build()
    out = tmp_path / "teacher"
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"model": config.as_config_dict()}))
    torch.save(teacher.state_dict(), out / "weights.pth")
    return out


@pytest.fixture
def model(set_random_seeds: None) -> LatentMIM:
    """The narrow student with the projector."""
    return _model_config(STUDENT_DIM, TEACHER_DIM).build()


@pytest.fixture
def train_module_config(teacher_dir: Path) -> LatentMIMTrainModuleConfig:
    """Train module config with the token-feature distillation on."""
    return LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=3,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        feature_distill_teacher_checkpoint=str(teacher_dir),
        feature_distill_loss_weight=1.0,
        feature_distill_modalities=DISTILL_MODALITIES,
    )


class MockTrainer:
    """Mock trainer recording metrics."""

    def __init__(self) -> None:
        """Initialize the mock trainer."""
        self._metrics: dict[str, float] = {}
        self.global_step = 0
        self.max_steps = 100

    def record_metric(
        self, name: str, value: float, reduce_type: str, namespace: str | None = None
    ) -> None:
        """Record a metric."""
        self._metrics[name] = value


def _build(
    config: LatentMIMTrainModuleConfig, model: LatentMIM
) -> tuple[LatentMIMTrainModule, MockTrainer]:
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    trainer = MockTrainer()
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(trainer)
    return train_module, trainer


def _batch(samples: list[tuple[int, OlmoEarthSample]]) -> tuple:
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    patch_size, batch = collate_single_masked_batched(
        samples, transform=None, masking_strategy=masking_strategy
    )[:2]
    return patch_size, batch


def test_teacher_is_frozen_and_outside_the_model(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig, teacher_dir: Path
) -> None:
    """The teacher loads the checkpoint weights, requires no grad, is not a submodule."""
    train_module, _ = _build(train_module_config, model)
    teacher = train_module.feature_distill_teacher
    assert teacher is not None and not teacher.training
    assert all(not p.requires_grad for p in teacher.parameters())
    ids = {id(p) for p in model.parameters()}
    assert not any(id(p) in ids for p in teacher.parameters())
    saved = torch.load(teacher_dir / "weights.pth")
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, saved[f"encoder.{k}"]), k
    assert "+feature_distill" in train_module.total_loss_name
    projector = model.feature_distill_projector
    assert isinstance(projector, torch.nn.Linear)
    assert (projector.in_features, projector.out_features) == (STUDENT_DIM, TEACHER_DIM)


def test_needs_projector_of_teacher_width(
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """No projector, or one of the wrong width, is a config error."""
    with pytest.raises(ValueError, match="feature_distill_projector"):
        _build(copy.deepcopy(train_module_config), _model_config(STUDENT_DIM).build())
    with pytest.raises(ValueError, match="wide"):
        _build(train_module_config, _model_config(STUDENT_DIM, 24).build())


def test_teacher_tokens_match_a_direct_teacher_forward(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The teacher sees the unmasked distilled modalities at the batch's patch size."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    config = copy.deepcopy(train_module_config)
    config.feature_distill_cost_budget = 1.0  # one sample
    train_module, _ = _build(config, model)
    tokens = train_module.feature_distill_teacher_forward(batch, patch_size)
    assert tokens is not None
    assert sorted(tokens.modalities) == sorted(DISTILL_MODALITIES)
    teacher = train_module.feature_distill_teacher
    assert teacher is not None
    one = first_samples(batch.unmask(), DISTILL_MODALITIES, 1)
    assert one.worldcover is None and one.timestamps.shape[0] == 1
    assert (one.sentinel2_l2a_mask != MaskValue.DECODER.value).all()
    with torch.no_grad():
        ref, _, _ = unpack_encoder_output(teacher(one, patch_size=patch_size))
    for name in DISTILL_MODALITIES:
        got = getattr(tokens, name)
        assert got.shape[0] == 1 and got.shape[-1] == TEACHER_DIM
        assert torch.allclose(got, getattr(ref, name), atol=1e-5)


def test_loss_uses_visible_positions_only(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The loss is the smooth-L1 at the student-visible tokens of the first n samples."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, _ = _build(train_module_config, model)
    teacher_tokens = train_module.feature_distill_teacher_forward(batch, patch_size)
    assert teacher_tokens is not None
    latent, _, _ = unpack_encoder_output(model.encoder(batch, patch_size=patch_size))
    projector = model.feature_distill_projector
    assert projector is not None
    loss, cosine, count = token_feature_distill_loss(latent, teacher_tokens, projector)
    students, teachers = [], []
    for name in DISTILL_MODALITIES:
        keep = getattr(latent, f"{name}_mask") == MaskValue.ONLINE_ENCODER.value
        students.append(getattr(latent, name)[keep])
        teachers.append(getattr(teacher_tokens, name)[keep])
    s, t = torch.cat(students), torch.cat(teachers)
    assert count == s.shape[0] > 0
    expected = torch.nn.functional.smooth_l1_loss(
        projector(s), torch.nn.functional.layer_norm(t, (TEACHER_DIM,))
    )
    assert torch.allclose(loss, expected, atol=1e-6)
    assert -1 <= cosine <= 1
    # Tokens at the student's masked positions do not matter.
    changed = {}
    for name in DISTILL_MODALITIES:
        keep = getattr(latent, f"{name}_mask") == MaskValue.ONLINE_ENCODER.value
        value = getattr(teacher_tokens, name).clone()
        value[~keep] += 100.0
        changed[name] = value
    loss2, _, _ = token_feature_distill_loss(
        latent, teacher_tokens._replace(**changed), projector
    )
    assert torch.equal(loss, loss2)


def test_loss_wiring(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Total = loss without distillation + weight * feature distill loss."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    results = {}
    for weight in (0.0, 1.0, 0.5):
        config = copy.deepcopy(train_module_config)
        config.feature_distill_loss_weight = weight
        train_module, _ = _build(config, copy.deepcopy(model))
        torch.manual_seed(0)
        loss, _, _, _, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        results[weight] = (loss.detach(), extra)
    base = results[0.0][0]
    for weight in (1.0, 0.5):
        loss, extra = results[weight]
        fd = extra["feature_distill_loss"]
        check_loss_is_a_reasonable_value(fd)
        assert fd > 0
        assert torch.allclose(loss, base + weight * fd, atol=1e-6)
        assert extra["feature_distill_samples"] == batch.batch_size
        assert -1 <= extra["feature_distill_cosine"] <= 1


def test_cost_budget_limits_the_samples(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """A small budget distills the first sample only."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    config = copy.deepcopy(train_module_config)
    config.feature_distill_cost_budget = 1.0
    train_module, _ = _build(config, model)
    _, _, _, _, extra = train_module.model_forward(
        batch, patch_size, train_module.token_exit_cfg
    )
    assert extra["feature_distill_samples"] == 1


def test_train_batch_grads(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The distillation trains the encoder and projector; the teacher gets no gradient."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, trainer = _build(train_module_config, model)
    teacher = train_module.feature_distill_teacher
    assert teacher is not None
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    train_module.train_batch((patch_size, batch))
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )
    assert trainer._metrics["feature_distill_loss"] > 0
    assert all(p.grad is None for p in teacher.parameters())
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, before[k]), k
    w = model.feature_distill_projector.weight
    assert w.grad is not None and w.grad.abs().sum() > 0


def test_distill_loss_alone_reaches_the_encoder(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The feature loss alone gives the encoder blocks gradients."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, _ = _build(train_module_config, model)
    teacher_tokens = train_module.feature_distill_teacher_forward(batch, patch_size)
    latent, _, _ = unpack_encoder_output(model.encoder(batch, patch_size=patch_size))
    loss, _, _ = token_feature_distill_loss(
        latent, teacher_tokens, model.feature_distill_projector
    )
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.blocks.parameters()
    )


@pytest.fixture
def fp32_matmul_highest():  # type: ignore[no-untyped-def]
    """Exact fp32 matmuls (importing the train callbacks sets "medium" process-wide)."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def test_chunked_forward_matches_full_batch(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,
    fp32_matmul_highest: None,
) -> None:
    """Chunked (``max_forward_location_queries``) = unchunked with the feature loss."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    assert batch.batch_size == 3
    off_grid = {
        m: None
        for name in batch.modalities
        if Modality.get(name).is_spatial
        and Modality.get(name).image_tile_size_factor != 1
        for m in (name, batch.get_masked_modality_name(name))
    }
    batch = batch._replace(**off_grid)
    results = []
    for limit in (None, 1):
        config = copy.deepcopy(train_module_config)
        config.max_forward_location_queries = limit
        torch.manual_seed(0)
        train_module, _ = _build(
            config, _model_config(STUDENT_DIM, TEACHER_DIM).build()
        )
        assert train_module.num_forward_chunks(batch, patch_size, None) == (
            1 if limit is None else 3
        )
        torch.manual_seed(1)
        loss = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )[0]
        loss.backward()
        results.append(
            (
                loss.detach(),
                {
                    n: p.grad.clone()
                    for n, p in train_module.model.named_parameters()
                    if p.grad is not None
                },
            )
        )
    (loss_full, grads_full), (loss_chunked, grads_chunked) = results
    torch.testing.assert_close(loss_chunked, loss_full, rtol=1e-5, atol=1e-6)
    assert grads_chunked.keys() == grads_full.keys()
    assert "feature_distill_projector.weight" in grads_full
    for name, g in grads_full.items():
        err = (grads_chunked[name] - g).norm() / g.norm().clamp(min=1e-12)
        assert err < 1e-4, f"{name}: relative gradient error {err:.2e}"


def test_checkpoint_round_trip_has_no_teacher(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig, tmp_path: Path
) -> None:
    """The model state has the projector but no teacher, and round-trips through DCP."""
    _build(train_module_config, model)
    model_state = model.state_dict()
    assert not any("teacher" in k for k in model_state)
    plain = set(_model_config(STUDENT_DIM).build().state_dict())
    assert set(model_state) - plain == {
        "feature_distill_projector.weight",
        "feature_distill_projector.bias",
    }
    dcp.save(model_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh = _model_config(STUDENT_DIM, TEACHER_DIM).build()
    fresh_state = fresh.state_dict()
    dcp.load(fresh_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh.load_state_dict(fresh_state)
    for k, v in model_state.items():
        assert torch.equal(fresh.state_dict()[k], v), k


def test_off_by_default() -> None:
    """Without a teacher checkpoint (and no projector), nothing changes."""
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=3,
        token_exit_cfg={m: 0 for m in Modality.names()},
        transform_config=TransformConfig(transform_type="no_transform"),
    )
    model = _model_config(STUDENT_DIM).build()
    assert model.feature_distill_projector is None
    train_module, _ = _build(config, model)
    assert train_module.feature_distill_teacher is None
    assert "feature_distill" not in train_module.total_loss_name
