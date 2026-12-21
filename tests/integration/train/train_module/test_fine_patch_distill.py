"""Integration tests for the frozen fine-patch teacher distillation."""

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
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.fine_patch_distill import (
    crop_pixel_window,
    fine_patch_distill_loss,
    num_distill_samples,
)
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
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
WINDOW = 4


def _model_config() -> LatentMIMConfig:
    """A small v1.3-shaped LatentMIM (RoPE + AttentionPooler + student)."""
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
            pooler_depth=2,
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


@pytest.fixture
def teacher_dir(tmp_path: Path) -> Path:
    """A teacher checkpoint (config.json + weights.pth) as the loader reads it."""
    torch.manual_seed(123)
    config = _model_config()
    teacher = config.build()
    out = tmp_path / "teacher"
    out.mkdir()
    (out / "config.json").write_text(json.dumps({"model": config.as_config_dict()}))
    torch.save(teacher.state_dict(), out / "weights.pth")
    return out


@pytest.fixture
def model(set_random_seeds: None) -> LatentMIM:
    """The student."""
    return _model_config().build()


@pytest.fixture
def train_module_config(teacher_dir: Path) -> LatentMIMTrainModuleConfig:
    """Train module config with the fine-patch distillation on."""
    return LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=3,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        distill_teacher_checkpoint=str(teacher_dir),
        distill_teacher_patch_size=2,
        distill_window_px=WINDOW,
        distill_teacher_cost_budget=1e9,
        distill_loss_weight=1.0,
        distill_modalities=DISTILL_MODALITIES,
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
    teacher = train_module.distill_teacher
    assert teacher is not None and not teacher.training
    assert all(not p.requires_grad for p in teacher.parameters())
    ids = {id(p) for p in model.parameters()}
    assert not any(id(p) in ids for p in teacher.parameters())
    saved = torch.load(teacher_dir / "weights.pth")
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, saved[f"encoder.{k}"]), k
    assert "+fine_patch_distill" in train_module.total_loss_name


def test_crop_pixel_window(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
) -> None:
    """Per-sample crops of the distilled modalities; the rest dropped."""
    _, batch = _batch(samples_without_missing_modalities)
    rows0 = torch.tensor([0, 3])
    cols0 = torch.tensor([4, 1])
    crop = crop_pixel_window(batch, DISTILL_MODALITIES, rows0, cols0, WINDOW)
    assert sorted(crop.modalities) == sorted(DISTILL_MODALITIES)
    assert crop.timestamps.shape[0] == 2
    for b in range(2):
        r, c = int(rows0[b]), int(cols0[b])
        for field in ("sentinel2_l2a", "sentinel2_l2a_mask", "sentinel1"):
            assert torch.equal(
                getattr(crop, field)[b],
                getattr(batch, field)[b, r : r + WINDOW, c : c + WINDOW],
            )


def test_num_distill_samples() -> None:
    """The budget sets n, at least 1 and at most the batch."""
    assert num_distill_samples(64, 4608, 4608 * 2 * 10) == 10
    assert num_distill_samples(64, 9216, 1.0) == 1
    assert num_distill_samples(4, 16, 1e9) == 4
    assert num_distill_samples(4, 0, 1e9) == 0


def test_forward_at_pixels_matches_full_grid_when_window_is_the_sample(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
) -> None:
    """A window covering the whole sample = the full per-pixel location-token grid."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    side = batch.sentinel2_l2a.shape[1]
    model.eval()
    n = 2
    zeros = torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        out = model.encoder(
            batch,
            patch_size=patch_size,
            location_query_patch_size=1,
            pixel_window=(zeros, zeros, side),
        )
    assert torch.allclose(
        out["window_location_tokens"], out["location_tokens"][:n], atol=1e-5
    )


def test_pooler_forward_unchanged_without_window(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
) -> None:
    """The stock forward (arm A path) is bit-identical with and without a window."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    model.eval()
    with torch.no_grad():
        plain = model.encoder(batch, patch_size=patch_size)
        rows0 = torch.tensor([1])
        windowed = model.encoder(
            batch, patch_size=patch_size, pixel_window=(rows0, rows0, WINDOW)
        )
    assert "window_location_tokens" not in plain
    assert windowed["window_location_tokens"].shape == (1, WINDOW, WINDOW, 32)
    for key in ("location_tokens", "student_location_tokens"):
        assert torch.equal(plain[key], windowed[key]), key


def test_loss_wiring(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Total = loss without distillation + weight * distill loss, on the teacher's tokens."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    results = {}
    for weight in (0.0, 1.0, 0.5):
        config = copy.deepcopy(train_module_config)
        config.distill_loss_weight = weight
        train_module, _ = _build(config, copy.deepcopy(model))
        torch.manual_seed(0)
        loss, _, _, _, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        results[weight] = (loss.detach(), extra)
    base = results[0.0][0]
    for weight in (1.0, 0.5):
        loss, extra = results[weight]
        fp = extra["fine_patch_distill_loss"]
        check_loss_is_a_reasonable_value(fp)
        assert fp > 0
        assert torch.allclose(loss, base + weight * fp, atol=1e-6)
        assert extra["fine_patch_distill_samples"] == batch.batch_size
        assert -1 <= extra["fine_patch_distill_cosine"] <= 1


def test_teacher_tokens_match_a_direct_teacher_forward(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The teacher sees the unmasked crop at its patch size, per-pixel queries."""
    _, batch = _batch(samples_without_missing_modalities)
    train_module, _ = _build(train_module_config, model)
    rows0, cols0 = torch.tensor([2, 0]), torch.tensor([1, 4])
    tokens = train_module.distill_teacher_forward(batch, (rows0, cols0, WINDOW))
    assert tokens.shape == (2, WINDOW, WINDOW, 32)
    teacher = train_module.distill_teacher
    assert teacher is not None
    for b in range(2):
        r, c = int(rows0[b]), int(cols0[b])
        one = MaskedOlmoEarthSample(
            sentinel2_l2a=batch.sentinel2_l2a[
                b : b + 1, r : r + WINDOW, c : c + WINDOW
            ],
            sentinel2_l2a_mask=torch.zeros_like(
                batch.sentinel2_l2a_mask[b : b + 1, r : r + WINDOW, c : c + WINDOW]
            ),
            sentinel1=batch.sentinel1[b : b + 1, r : r + WINDOW, c : c + WINDOW],
            sentinel1_mask=torch.zeros_like(
                batch.sentinel1_mask[b : b + 1, r : r + WINDOW, c : c + WINDOW]
            ),
            timestamps=batch.timestamps[b : b + 1],
        )
        with torch.no_grad():
            ref = teacher(one, patch_size=2, location_query_patch_size=1)
        assert torch.allclose(tokens[b], ref["location_tokens"][0], atol=1e-5)


def test_train_batch_grads(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The distillation trains the student pooler; the teacher gets no gradient."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, trainer = _build(train_module_config, model)
    teacher = train_module.distill_teacher
    assert teacher is not None
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    train_module.train_batch((patch_size, batch))
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )
    assert all(p.grad is None for p in teacher.parameters())
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, before[k]), k
    q = model.encoder.attention_pooler.learned_query
    assert q.grad is not None and q.grad.abs().sum() > 0


@pytest.fixture
def fp32_matmul_highest():  # type: ignore[no-untyped-def]
    """Exact fp32 matmuls (importing the train callbacks sets "medium" process-wide)."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("num_window_samples", [1, 3])
def test_chunked_forward_matches_full_batch(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,
    fp32_matmul_highest: None,
    num_window_samples: int,
) -> None:
    """Chunked (``max_forward_location_queries``) = unchunked, window in some chunks.

    With one window sample the later chunks have none (an empty window output).
    """
    patch_size, batch = _batch(samples_without_missing_modalities)
    assert batch.batch_size == 3
    # The chunk-count rule needs every spatial modality on the base pixel grid.
    off_grid = {
        m: None
        for name in batch.modalities
        if Modality.get(name).is_spatial
        and Modality.get(name).image_tile_size_factor != 1
        for m in (name, batch.get_masked_modality_name(name))
    }
    batch = batch._replace(**off_grid)
    window = (
        torch.arange(num_window_samples) % 2,
        torch.zeros(num_window_samples, dtype=torch.long),
        WINDOW,
    )
    results = []
    for limit in (None, 1):
        config = copy.deepcopy(train_module_config)
        config.max_forward_location_queries = limit
        torch.manual_seed(0)
        train_module, _ = _build(config, _model_config().build())
        train_module._draw_distill_window = MagicMock(return_value=window)  # type: ignore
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
    # The contrastive loss is exact; the gradients differ by fp32 summation order.
    torch.testing.assert_close(loss_chunked, loss_full, rtol=1e-5, atol=1e-6)
    assert grads_chunked.keys() == grads_full.keys()
    assert "encoder.attention_pooler.learned_query" in grads_full
    for name, g in grads_full.items():
        err = (grads_chunked[name] - g).norm() / g.norm().clamp(min=1e-12)
        assert err < 1e-4, f"{name}: relative gradient error {err:.2e}"


def test_distill_loss_reaches_encoder_and_pooler(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The distill loss alone gives the encoder and pooler gradients."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, _ = _build(train_module_config, model)
    rows0 = torch.tensor([0])
    out = model.encoder(batch, patch_size=patch_size, pixel_window=(rows0, rows0, 4))
    teacher_tokens = train_module.distill_teacher_forward(batch, (rows0, rows0, 4))
    loss, _ = fine_patch_distill_loss(out["window_location_tokens"], teacher_tokens)
    loss.backward()
    assert model.encoder.attention_pooler.learned_query.grad is not None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.blocks.parameters()
    )


def test_checkpoint_round_trip_has_no_teacher(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig, tmp_path: Path
) -> None:
    """The model state has no teacher keys and round-trips through DCP."""
    _build(train_module_config, model)
    model_state = model.state_dict()
    assert not any("teacher" in k for k in model_state)
    assert set(model_state) == set(_model_config().build().state_dict())
    dcp.save(model_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh = _model_config().build()
    fresh_state = fresh.state_dict()
    dcp.load(fresh_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh.load_state_dict(fresh_state)
    for k, v in model_state.items():
        assert torch.equal(fresh.state_dict()[k], v), k


def test_off_by_default(model: LatentMIM) -> None:
    """Without a teacher checkpoint, nothing changes (arm A)."""
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=3,
        token_exit_cfg={m: 0 for m in Modality.names()},
        transform_config=TransformConfig(transform_type="no_transform"),
    )
    train_module, _ = _build(config, model)
    assert train_module.distill_teacher is None
    assert "fine_patch_distill" not in train_module.total_loss_name


def test_gram_loss_wiring(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Total = loss without the Gram term + weight * Gram loss; off by default."""
    from olmoearth_pretrain.train.fine_patch_distill import gram_distill_loss

    patch_size, batch = _batch(samples_without_missing_modalities)
    results = {}
    for weight in (0.0, 2.0):
        config = copy.deepcopy(train_module_config)
        config.distill_gram_loss_weight = weight
        train_module, _ = _build(config, copy.deepcopy(model))
        torch.manual_seed(0)
        loss, _, _, _, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        results[weight] = (loss.detach(), extra)
    assert "fine_patch_gram_loss" not in results[0.0][1]
    gram = results[2.0][1]["fine_patch_gram_loss"]
    check_loss_is_a_reasonable_value(gram)
    assert gram > 0
    assert torch.allclose(results[2.0][0], results[0.0][0] + 2.0 * gram, atol=1e-6)

    # Scale-, rotation- and (centered) shift-invariant; zero for identical structure.
    tokens = torch.randn(2, 4, 4, 16)
    rotation = torch.linalg.qr(torch.randn(16, 16))[0]
    assert gram_distill_loss(3.0 * tokens @ rotation, tokens) < 1e-10
    assert gram_distill_loss(tokens + 5.0 * torch.randn(16), tokens) < 1e-10
    assert gram_distill_loss(tokens + 5.0 * torch.randn(16), tokens, center=False) > 1e-3
    student = torch.randn(2, 4, 4, 16, requires_grad=True)
    gram_distill_loss(student, tokens).backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    # A nearly constant student still gets a gradient from the centered loss, while
    # the uncentered loss is flat there.
    grads = {}
    for center in (True, False):
        student = (torch.ones(2, 4, 4, 16) + 1e-4 * torch.randn(2, 4, 4, 16)).requires_grad_()
        gram_distill_loss(student, tokens, center=center).backward()
        grads[center] = student.grad.abs().sum()
    assert grads[True] > 100 * grads[False]
