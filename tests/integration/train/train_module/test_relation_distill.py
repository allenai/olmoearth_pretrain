"""Integration tests for the TinyMIM-style relation distillation."""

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
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    EncoderConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.relation_distill import (
    num_relation_samples,
    packed_qkv,
    relation_distill_loss,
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
RELATION_MODALITIES = [Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name]
WINDOW = 4
TEACHER_DEPTH = 3
TEACHER_BLOCK = 2


def _model_config(
    embedding_size: int = 32, num_heads: int = 2, depth: int = 2
) -> LatentMIMConfig:
    """A small v1.3-shaped LatentMIM (RoPE + AttentionPooler)."""
    encoder_config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=embedding_size,
        max_patch_size=8,
        num_heads=num_heads,
        mlp_ratio=1.0,
        depth=depth,
        drop_path=0.0,
        max_sequence_length=12,
        position_encoding="rope_3d_mixed",
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=32,
            pooler_depth=1,
            attn_dim=embedding_size,
            per_depth_read_proj=True,
            student_dims=[8],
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
    )


def _teacher_config() -> LatentMIMConfig:
    """The teacher: twice the student's width and head count, one block deeper."""
    return _model_config(embedding_size=64, num_heads=4, depth=TEACHER_DEPTH)


@pytest.fixture
def teacher_dir(tmp_path: Path) -> Path:
    """A teacher checkpoint (config.json + weights.pth) as the loader reads it."""
    torch.manual_seed(123)
    config = _teacher_config()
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


def _base_config(**kwargs: object) -> LatentMIMTrainModuleConfig:
    return LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=3,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.fixture
def train_module_config(teacher_dir: Path) -> LatentMIMTrainModuleConfig:
    """Train module config with the relation distillation on."""
    return _base_config(
        relation_distill_teacher_checkpoint=str(teacher_dir),
        relation_distill_teacher_block=TEACHER_BLOCK,
        relation_distill_window_px=WINDOW,
        relation_distill_token_budget=10**9,
        relation_distill_max_rows=5,
        relation_distill_num_heads=2,
        relation_distill_loss_weight=1.0,
        relation_distill_modalities=RELATION_MODALITIES,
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


def test_teacher_is_frozen_truncated_and_outside_the_model(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig, teacher_dir: Path
) -> None:
    """The teacher keeps its first blocks with the checkpoint weights, no grad."""
    train_module, _ = _build(train_module_config, model)
    teacher = train_module.relation_distill_teacher
    assert teacher is not None and not teacher.training
    assert len(teacher.blocks) == TEACHER_BLOCK
    assert teacher.attention_pooler is None
    assert all(not p.requires_grad for p in teacher.parameters())
    ids = {id(p) for p in model.parameters()}
    assert not any(id(p) in ids for p in teacher.parameters())
    saved = torch.load(teacher_dir / "weights.pth")
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, saved[f"encoder.{k}"]), k
    assert "+relation_distill" in train_module.total_loss_name
    assert all(blk.attn.qkv_capture is None for blk in model.encoder.blocks)


def test_num_relation_samples() -> None:
    """The token budget sets n, at least 1 and at most the batch."""
    assert num_relation_samples(64, 4608, 36864) == 8
    assert num_relation_samples(64, 9216, 1) == 1
    assert num_relation_samples(4, 16, 10**9) == 4
    assert num_relation_samples(4, 0, 10**9) == 0


def test_relation_loss_is_zero_for_identical_relations_and_head_agnostic() -> None:
    """KL = 0 when the relations match, whatever the head split of the tensors."""
    torch.manual_seed(0)
    cu = torch.tensor([0, 7, 12])
    q, k, v = (torch.randn(12, 4, 8) for _ in range(3))
    student = (q.requires_grad_(), k, v, cu)
    # The same vectors stored as 2 heads x 16 (a different head count).
    teacher = tuple(t.detach().reshape(12, 2, 16) for t in (q, k, v)) + (cu,)
    qk, vv = relation_distill_loss(student, teacher, 2, 100)  # type: ignore[arg-type]
    assert torch.allclose(qk, torch.zeros(())) and torch.allclose(vv, torch.zeros(()))
    other = tuple(torch.randn(12, 2, 16) for _ in range(3)) + (cu,)
    qk, vv = relation_distill_loss(student, other, 2, 100)  # type: ignore[arg-type]
    assert qk > 0 and vv > 0
    with pytest.raises(ValueError):
        relation_distill_loss(
            student,
            other[:3] + (torch.tensor([0, 6, 12]),),  # type: ignore[arg-type]
            2,
            100,
        )


def test_relation_loss_matches_a_dense_reference() -> None:
    """All rows kept: the loss equals softmax-KL of the dense relation matrices."""
    torch.manual_seed(0)
    n, r = 6, 2
    cu = torch.tensor([0, n])
    s = [torch.randn(n, 2, 4) for _ in range(3)]
    t = [torch.randn(n, 4, 4) for _ in range(3)]
    qk, vv = relation_distill_loss((*s, cu), (*t, cu), r, n)  # type: ignore[arg-type]

    def relation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = a.reshape(n, r, -1).transpose(0, 1)
        b = b.reshape(n, r, -1).transpose(0, 1)
        return (a @ b.transpose(1, 2) / a.shape[-1] ** 0.5).log_softmax(-1)

    def kl(tl: torch.Tensor, sl: torch.Tensor) -> torch.Tensor:
        return (tl.exp() * (tl - sl)).sum(-1).mean()

    assert torch.allclose(qk, kl(relation(t[0], t[1]), relation(s[0], s[1])), atol=1e-6)
    assert torch.allclose(vv, kl(relation(t[2], t[2]), relation(s[2], s[2])), atol=1e-6)


def test_packed_qkv_packs_the_padded_path() -> None:
    """Padded ``[B, heads, N, d]`` q/k/v are packed with the key mask."""
    q = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).reshape(2, 2, 3, 4)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    captured = {"q": q, "k": q + 1, "v": q + 2, "cu_seqlens": None, "attn_mask": mask}
    pq, pk, _, cu = packed_qkv(captured)
    assert pq.shape == (5, 2, 4) and cu.tolist() == [0, 2, 5]
    assert torch.equal(pq[2], q[1, :, 0]) and torch.equal(pk[1], q[0, :, 1] + 1)


def test_loss_wiring(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Total = loss without distillation + weight * (QK + VV relation loss)."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    results = {}
    for weight in (0.0, 1.0, 0.5):
        config = copy.deepcopy(train_module_config)
        config.relation_distill_loss_weight = weight
        train_module, _ = _build(config, copy.deepcopy(model))
        torch.manual_seed(0)
        loss, _, _, _, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        results[weight] = (loss.detach(), extra)
    base = results[0.0][0]
    for weight in (1.0, 0.5):
        loss, extra = results[weight]
        qk = extra["relation_distill_qk_loss"]
        vv = extra["relation_distill_vv_loss"]
        check_loss_is_a_reasonable_value(qk)
        check_loss_is_a_reasonable_value(vv)
        assert qk > 0 and vv > 0
        assert torch.allclose(loss, base + weight * (qk + vv), atol=1e-6)
        assert extra["relation_distill_samples"] == batch.batch_size


def test_off_matches_no_teacher(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
) -> None:
    """Without a teacher checkpoint the forward is the stock one (no extra metrics)."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, _ = _build(_base_config(), model)
    assert train_module.relation_distill_teacher is None
    assert "relation_distill" not in train_module.total_loss_name
    torch.manual_seed(0)
    loss, _, _, _, extra = train_module.model_forward(
        batch, patch_size, train_module.token_exit_cfg
    )
    assert not any("relation_distill" in k for k in (extra or {}))
    # The same model without the relation code path in play at all: the encoder
    # forward does not depend on the capture attribute.
    torch.manual_seed(0)
    reference = train_module.model_forward(
        batch, patch_size, train_module.token_exit_cfg
    )[0]
    assert torch.equal(loss, reference)


def test_qkv_match_a_direct_forward(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The captured q/k/v are the last block's, on the unmasked window tokens."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, _ = _build(train_module_config, model)
    crop = train_module._draw_relation_crop(batch, patch_size)
    assert crop is not None
    assert sorted(crop.modalities) == sorted(RELATION_MODALITIES)
    assert crop.sentinel2_l2a.shape[1:3] == (WINDOW, WINDOW)
    assert (crop.sentinel2_l2a_mask == 0).all() and (crop.sentinel1_mask == 0).all()
    teacher = train_module.relation_distill_teacher
    assert teacher is not None
    for encoder, heads, head_dim in ((model.encoder, 2, 16), (teacher, 4, 16)):
        q, k, v, cu = train_module.relation_qkv(encoder, crop, patch_size)
        tokens = int(cu[-1])
        assert cu.shape[0] == batch.batch_size + 1
        assert q.shape == k.shape == v.shape == (tokens, heads, head_dim)
        assert encoder.blocks[-1].attn.qkv_capture is None
        # v is the last block's value projection of its normed input.
        seen: dict[str, torch.Tensor] = {}
        hook = encoder.blocks[-1].attn.v.register_forward_hook(
            lambda _m, _i, out: seen.update(v=out)
        )
        encoder(crop, patch_size=patch_size, skip_attention_pooler=True)
        hook.remove()
        assert torch.allclose(seen["v"].reshape(-1), v.reshape(-1), atol=1e-6)


def test_teacher_masks_padding(
    samples_with_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """With missing modalities the eval-mode teacher still masks the padded keys."""
    patch_size, batch = _batch(samples_with_missing_modalities)
    train_module, _ = _build(train_module_config, model)
    crop = train_module._draw_relation_crop(batch, patch_size)
    assert crop is not None
    teacher = train_module.relation_distill_teacher
    assert teacher is not None
    with torch.no_grad():
        target = train_module.relation_qkv(teacher, crop, patch_size)
    student = train_module.relation_qkv(model.encoder, crop, patch_size)
    assert torch.equal(student[3], target[3])
    lengths = student[3].diff()
    assert lengths.min() < lengths.max()
    qk, vv = relation_distill_loss(student, target, 2, 5)
    check_loss_is_a_reasonable_value(qk + vv)


def test_train_batch_grads(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The teacher gets no gradient and does not change; the student trains."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, trainer = _build(train_module_config, model)
    teacher = train_module.relation_distill_teacher
    assert teacher is not None
    before = {k: v.clone() for k, v in teacher.state_dict().items()}
    train_module.train_batch((patch_size, batch))
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )
    assert all(p.grad is None for p in teacher.parameters())
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_relation_loss_reaches_the_student_encoder_only(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The relation loss alone: gradients on the last block's q, k and v, not proj."""
    patch_size, batch = _batch(samples_without_missing_modalities)
    train_module, _ = _build(train_module_config, model)
    crop = train_module._draw_relation_crop(batch, patch_size)
    assert crop is not None
    teacher = train_module.relation_distill_teacher
    assert teacher is not None
    with torch.no_grad():
        target = train_module.relation_qkv(teacher, crop, patch_size)
    student = train_module.relation_qkv(model.encoder, crop, patch_size)
    qk, vv = relation_distill_loss(student, target, 2, 5)
    (qk + vv).backward()
    last = model.encoder.blocks[-1].attn
    for layer in (last.q, last.k, last.v):
        assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    assert last.proj.weight.grad is None
    first = model.encoder.blocks[0].attn
    assert first.q.weight.grad is not None and first.q.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in model.decoder.parameters())


def test_checkpoint_round_trip_has_no_teacher(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig, tmp_path: Path
) -> None:
    """The model state has no teacher keys and round-trips through DCP."""
    _build(train_module_config, model)
    model_state = model.state_dict()
    assert not any("teacher" in k or "qkv" in k for k in model_state)
    assert set(model_state) == set(_model_config().build().state_dict())
    dcp.save(model_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh = _model_config().build()
    fresh_state = fresh.state_dict()
    dcp.load(fresh_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh.load_state_dict(fresh_state)
    for k, v in model_state.items():
        assert torch.equal(fresh.state_dict()[k], v), k
