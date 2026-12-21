"""Integration tests for the CAPI clustered latent targets (nn/capi.py)."""

import copy
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.nn.capi import CAPIHead, sinkhorn_knopp
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

from .test_latent_mim_ema_target import (
    EMA_MODALITIES,
    _batch,
    _build,
    _model_config,
)
from .test_latent_mim_ema_target import (
    train_module_config as _ema_train_module_config,  # noqa: F401
)

torch.set_default_device("cpu")

K = 32


def check_loss_is_a_reasonable_value(loss: torch.Tensor) -> None:
    """Finite and of the order of log(K) (cross-entropies at temperature 0.12)."""
    assert torch.isfinite(loss).all()
    assert 0 < loss < 20


def _capi_config() -> LatentMIMConfig:
    config = _model_config(ema=True, aux_head=False)
    config.capi_num_prototypes = K
    return config


@pytest.fixture
def model(set_random_seeds: None) -> LatentMIM:
    """A small LatentMIM with CAPI heads."""
    return _capi_config().build()


@pytest.fixture
def train_module_config(
    _ema_train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
) -> LatentMIMTrainModuleConfig:
    """Train module config for the CAPI model."""
    return _ema_train_module_config


def test_sinkhorn_is_balanced() -> None:
    """Rows sum to 1; after enough iterations every prototype gets mass N / K."""
    torch.manual_seed(0)
    logits = torch.randn(256, 16) * 3
    # One prototype dominates the raw assignment.
    logits[:, 0] += 5
    q = sinkhorn_knopp(logits, num_iters=3)
    assert torch.allclose(q.sum(dim=1), torch.ones(256), atol=1e-5)
    raw = torch.softmax(logits, dim=1).sum(dim=0)
    balanced = q.sum(dim=0)
    assert raw.max() / raw.min() > 10
    assert balanced.max() / balanced.min() < 1.5
    q50 = sinkhorn_knopp(logits, num_iters=50)
    assert torch.allclose(q50.sum(dim=0), torch.full((16,), 16.0), rtol=1e-3)
    assert q.dtype == torch.float32 and not q.requires_grad
    # bf16 logits are balanced in float32.
    assert sinkhorn_knopp(logits.bfloat16()).dtype == torch.float32


def test_head_gradients() -> None:
    """Teacher tokens get no grad; each loss trains only its own head."""
    torch.manual_seed(0)
    head = CAPIHead(teacher_dim=8, student_dim=12, num_prototypes=K)
    teacher = torch.randn(64, 8, requires_grad=True)
    student = torch.randn(64, 12, requires_grad=True)
    s_loss, c_loss, stats = head(teacher, student)
    assert 0 < stats["proto_usage_entropy"] <= 1
    assert 0 < stats["protos_hit_frac"] <= 1
    s_loss.backward(retain_graph=True)
    assert teacher.grad is None
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert head.prototypes.grad is None and head.prototype_bias.grad is None
    assert head.student_weight_v.grad.abs().sum() > 0
    head.zero_grad()
    student.grad = None
    c_loss.backward()
    assert teacher.grad is None and student.grad is None
    assert head.prototypes.grad.abs().sum() > 0
    assert head.student_weight_v.grad is None
    # Loss values: sums of N cross-entropies, of the order of N * log(K) at init.
    assert 1.0 < s_loss.item() / 64 < 10.0


def test_off_by_default() -> None:
    """Without capi_num_prototypes the model has no CAPI parameters."""
    plain = _model_config().build()
    assert plain.capi_head is None
    assert not any(k.startswith("capi_head") for k in plain.state_dict())
    assert LatentMIMConfig.__dataclass_fields__["capi_num_prototypes"].default is None


def test_config_validation() -> None:
    """CAPI needs the EMA encoder and no aux head."""
    config = _model_config(ema=False, aux_head=False)
    config.capi_num_prototypes = K
    with pytest.raises(ValueError, match="requires ema_target_encoder"):
        config.build()
    config = _model_config(ema=True, aux_head=True)
    config.capi_num_prototypes = K
    with pytest.raises(ValueError, match="aux_output_head must be off"):
        config.build()


def test_encoder_identical_to_non_capi(set_random_seeds: None) -> None:
    """The encoder (what FT loads) has the same keys/shapes as without CAPI."""
    plain = _model_config().build()
    capi = _capi_config().build()
    plain_enc = {k: v.shape for k, v in plain.encoder.state_dict().items()}
    capi_enc = {k: v.shape for k, v in capi.encoder.state_dict().items()}
    assert plain_enc == capi_enc
    extra = set(capi.state_dict()) - set(plain.state_dict())
    assert extra and all(k.startswith("capi_head.") for k in extra)
    missing = set(plain.state_dict()) - set(capi.state_dict())
    assert all(k.startswith("decoder.to_aux_output_embed") for k in missing)


def test_pixel_targets_rejected(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig
) -> None:
    """Pixel targets belong to the projection target, which CAPI replaces."""
    train_module_config.pixel_targets = True
    with pytest.raises(ValueError, match="pixel_targets"):
        _build(train_module_config, model)


def test_loss_wiring(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Loss = w_s * student CE + w_c * clustering CE; the projection target is unused."""
    patch_size, batch = _batch(samples_without_missing_modalities)[:2]
    for w_s, w_c in ((1.0, 1.0), (0.5, 2.0)):
        config = copy.deepcopy(train_module_config)
        config.capi_loss_weight = w_s
        config.capi_clustering_loss_weight = w_c
        m = copy.deepcopy(model)

        def _fail(*args: object, **kwargs: object) -> None:
            raise AssertionError("the frozen projection target must not run")

        m.target_encoder.forward = _fail  # type: ignore
        train_module, _ = _build(config, m)
        assert train_module.total_loss_name.startswith("capi")
        assert "ema_target" not in train_module.total_loss_name
        torch.manual_seed(0)
        loss, _, _, target, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        s, c = extra["capi/student_loss"], extra["capi/clustering_loss"]
        check_loss_is_a_reasonable_value(s)
        check_loss_is_a_reasonable_value(c)
        assert torch.allclose(loss.detach(), w_s * s + w_c * c)
        assert "projection_target_loss" not in extra
        assert "ema_target_loss" not in extra
        assert sorted(target.modalities) == sorted(EMA_MODALITIES)
        assert extra["capi/tokens"] > 0
        assert 0 <= extra["capi/proto_usage_entropy"] <= 1


def test_token_cap(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """At most capi_max_tokens_per_modality tokens per modality are scored."""
    patch_size, batch = _batch(samples_without_missing_modalities)[:2]
    train_module_config.capi_max_tokens_per_modality = 2
    train_module, _ = _build(train_module_config, model)
    _, _, _, _, extra = train_module.model_forward(
        batch, patch_size, train_module.token_exit_cfg
    )
    assert extra["capi/tokens"] == 2 * len(EMA_MODALITIES)


def test_train_batch_grads(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """No grad to the EMA teacher; encoder, decoder and both heads get gradients."""
    batch = _batch(samples_without_missing_modalities)
    train_module, trainer = _build(train_module_config, model)
    train_module.train_batch(batch)
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )
    assert trainer._metrics["train/ema_target_decay"] == pytest.approx(0.999)
    assert model.ema_target_encoder is not None
    assert all(p.grad is None for p in model.ema_target_encoder.parameters())
    assert all(not p.requires_grad for p in model.ema_target_encoder.parameters())
    head = model.capi_head
    assert head is not None
    for p in head.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert model.decoder.to_output_embed.weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.blocks.parameters()
    )
    # Every trainable parameter is used (DDP find_unused_parameters would not be
    # needed for the CAPI pieces).
    unused = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is None and not n.startswith("target_encoder")
    ]
    assert not [n for n in unused if "capi" in n or "to_output_embed" in n], unused


def test_checkpoint_round_trip(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig, tmp_path: Path
) -> None:
    """The CAPI heads and the EMA encoder are saved and restored (DCP)."""
    train_module, _ = _build(train_module_config, model)
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(torch.randn_like(p))
    train_module.update_ema_target_encoder()
    state = model.state_dict()
    capi_keys = sorted(k for k in state if k.startswith("capi_head."))
    assert capi_keys == [
        "capi_head.prototype_bias",
        "capi_head.prototypes",
        "capi_head.student_weight_g",
        "capi_head.student_weight_v",
    ]
    assert "decoder.to_aux_output_embed.weight" not in state
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt"))
    torch.manual_seed(123)
    fresh = _capi_config().build()
    assert not torch.equal(fresh.capi_head.prototypes, model.capi_head.prototypes)
    fresh_state = fresh.state_dict()
    dcp.load(fresh_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh.load_state_dict(fresh_state)
    for k, v in model.state_dict().items():
        assert torch.equal(fresh.state_dict()[k], v), k
