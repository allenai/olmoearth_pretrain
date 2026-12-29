"""Integration tests: many-dataset recipe S2 (favyen/20261224-md-train).

The unmasked supervised view, the student open-set head (detached / coupled), the view
weights / start step and ``init_weights_path`` continuation.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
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
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
    restrict_modalities,
    unmasked_encoder_tokens,
)
from olmoearth_pretrain.train.train_module.train_module import load_init_weights

MODALITIES = [Modality.SENTINEL2_L2A.name]


class _Trainer:
    def __init__(self, step: int = 0) -> None:
        self.metrics: dict[str, float] = {}
        self.global_step = step
        self.max_steps = 10

    def record_metric(self, name, value, reduce_type=None, namespace=None) -> None:
        self.metrics[name] = value


def _head_config(tmp_path: Path) -> OpenSetPixelHeadConfig:
    mapping = {
        "open_set": {
            "num_classes": 4,
            "classes": [
                {"global_id": i, "slug": s, "name": n}
                for i, (s, n) in enumerate(
                    [("a", "Wheat"), ("a", "Maize"), ("b", "Building"), ("b", "Road")]
                )
            ],
            "training_datasets": [
                {"name": "a", "global_ids": [0, 1]},
                {"name": "b", "global_ids": [2, 3]},
            ],
        },
        "open_set_regression": {"datasets": [{"slug": "r", "value_range": [0.0, 1.0]}]},
    }
    (tmp_path / "class_mapping.json").write_text(json.dumps(mapping))
    (tmp_path / "counts.json").write_text(json.dumps({"a": 30, "b": 10, "r": 5}))
    return OpenSetPixelHeadConfig(
        pixel_embedding_dim=8,
        max_pixels_per_sample=16,
        loss_weight=1.0,
        class_mapping_path=str(tmp_path / "class_mapping.json"),
        softmax_scope="dataset",
        dataset_balance="dataset_temperature",
        dataset_counts_path=str(tmp_path / "counts.json"),
    )


def _model_config(tmp_path: Path, student_head: bool = True) -> LatentMIMConfig:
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
                pooler_dim=16,
                pooler_depth=1,
                student_dims=[8, 4],
                student_output_norm=True,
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
        open_set_head_config=_head_config(tmp_path),
        open_set_student_head_config=_head_config(tmp_path) if student_head else None,
        open_set_student_dim=4,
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


def _train_module(model, **kwargs):
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=4,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in MODALITIES},
        pixel_targets=True,
        ema_decay=(1.0, 1.0),
        open_set_unmasked_modalities=list(MODALITIES),
        **kwargs,
    )
    return config.build(model, device="cpu")


def _attach(tm, step: int = 0) -> _Trainer:
    trainer = _Trainer(step)
    tm.on_attach = MagicMock(return_value=None)  # type: ignore
    tm._attach_trainer(trainer)
    return trainer


def _encoder_grad(model) -> float:
    return float(
        sum(
            p.grad.abs().sum()
            for n, p in model.encoder.named_parameters()
            if p.grad is not None and "student" not in n
        )
    )


@pytest.mark.parametrize("masked_weight", [0.0, 0.5])
def test_unmasked_view_metrics_and_loss(
    tmp_path: Path, set_random_seeds: None, masked_weight: float
) -> None:
    """The unmasked view logs its own head + student metrics; masked weight 0 = no head."""
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        tm = _train_module(
            _model_config(tmp_path).build(),
            open_set_masked_weight=masked_weight,
            open_set_unmasked_weight=1.0,
        )
        trainer = _attach(tm)
        tm.train_batch((2, _batch(), 1))
    m = trainer.metrics
    for prefix in ("open_set_unmasked", "open_set_unmasked_student"):
        assert f"{prefix}/ce" in m and f"{prefix}/acc" in m, prefix
    assert ("open_set/ce" in m) == (masked_weight > 0)
    assert ("open_set_student/ce" in m) == (masked_weight > 0)
    assert any("+open_set_unmasked" in k for k in m)


def test_unmasked_view_sees_all_tokens(tmp_path: Path, set_random_seeds: None) -> None:
    """The unmasked loss equals the heads on an encoder pass of ``batch.unmask()``."""
    model = _model_config(tmp_path).build()
    tm = _train_module(model, open_set_masked_weight=0.0, open_set_unmasked_weight=2.0)
    model.eval()  # no dropout; the heads' pixel draws are seeded below
    batch = _batch()
    torch.manual_seed(1)
    loss, metrics = tm.unmasked_open_set_forward(batch, 2, 1)
    unmasked = batch.unmask()
    out = model.encoder(
        restrict_modalities(unmasked, MODALITIES),
        patch_size=2,
        location_query_patch_size=1,
    )
    torch.manual_seed(1)
    l1, _ = model.open_set_head(out["location_tokens"], unmasked)
    l2, _ = model.open_set_student_head(
        out["student_location_tokens"][..., :4], unmasked
    )
    torch.testing.assert_close(loss, 2.0 * (l1 + l2))
    # The masked batch hides half the rows: its location tokens differ.
    masked_tokens = model.encoder(batch, patch_size=2, location_query_patch_size=1)
    assert not torch.allclose(masked_tokens["location_tokens"], out["location_tokens"])
    assert float(metrics["open_set_unmasked/chunks"]) == 1


def test_unmasked_view_chunked_matches_unchunked(
    tmp_path: Path, set_random_seeds: None
) -> None:
    """Chunking the unmasked forward leaves the loss and the encoder gradient unchanged."""
    model = _model_config(tmp_path).build()
    model.eval()
    batch = _batch()
    results = []
    for chunk_tokens in (None, 16):
        tm = _train_module(
            model,
            open_set_masked_weight=0.0,
            open_set_unmasked_weight=1.0,
            max_forward_unmasked_spatial_tokens=chunk_tokens,
        )
        model.zero_grad()
        torch.manual_seed(3)
        loss, metrics = tm.unmasked_open_set_forward(batch, 2, 1)
        loss.backward()
        grad = model.encoder.blocks[0].attn.q.weight.grad.clone()
        results.append(
            (loss.detach(), grad, float(metrics["open_set_unmasked/chunks"]))
        )
    assert results[0][2] == 1 and results[1][2] == 4
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1], rtol=1e-4, atol=1e-6)


def test_unmasked_view_token_chunk_rule(tmp_path: Path, set_random_seeds: None) -> None:
    """The encoder-token rule chunks by non-missing tokens and logs the token count."""
    model = _model_config(tmp_path).build()
    model.eval()
    batch = _batch()
    tokens = unmasked_encoder_tokens(
        restrict_modalities(batch.unmask(), MODALITIES), patch_size=2
    )
    assert tokens > 0
    tm = _train_module(
        model,
        open_set_masked_weight=0.0,
        open_set_unmasked_weight=1.0,
        max_forward_unmasked_tokens=-(-tokens // 2),
    )
    _, metrics = tm.unmasked_open_set_forward(batch, 2, 1)
    assert float(metrics["open_set_unmasked/chunks"]) == 2
    assert float(metrics["open_set_unmasked/tokens"]) == tokens


@pytest.mark.parametrize("coupled", [False, True])
def test_student_head_coupling(
    tmp_path: Path, set_random_seeds: None, coupled: bool
) -> None:
    """Detached: the student head trains the student only. Coupled: it reaches the encoder."""
    model = _model_config(tmp_path).build()
    model.eval()
    tm = _train_module(
        model,
        open_set_masked_weight=0.0,
        open_set_unmasked_weight=1.0,
        open_set_student_coupled=coupled,
    )
    batch = _batch()
    out = model.encoder(
        restrict_modalities(batch.unmask(), MODALITIES),
        patch_size=2,
        location_query_patch_size=1,
    )
    model.zero_grad()
    _, s_metrics = tm.open_set_losses(
        out["location_tokens"], out["student_location_tokens"], batch.unmask(), 1.0, "x"
    )
    # Isolate the student head: recompute only its loss and backprop it.
    student_tokens = (
        model.encoder.attention_pooler.student(out["location_tokens"])
        if coupled
        else out["student_location_tokens"]
    )
    s_loss, _ = model.open_set_student_head(student_tokens[..., :4], batch.unmask())
    s_loss.backward()
    assert "x_student/ce_sum" in s_metrics
    assert model.encoder.attention_pooler.student[0].weight.grad.abs().sum() > 0
    assert (_encoder_grad(model) > 0) == coupled


def test_unmasked_start_step(tmp_path: Path, set_random_seeds: None) -> None:
    """Before ``open_set_unmasked_start_step`` only the masked view is supervised."""
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        tm = _train_module(
            _model_config(tmp_path).build(),
            open_set_masked_weight=0.5,
            open_set_unmasked_weight=1.0,
            open_set_unmasked_start_step=5,
        )
        trainer = _attach(tm, step=4)
        assert not tm.open_set_unmasked_active()
        tm.train_batch((2, _batch(), 1))
        assert "open_set/ce" in trainer.metrics
        assert "open_set_unmasked/ce" not in trainer.metrics
        trainer.global_step = 5
        assert tm.open_set_unmasked_active()


def test_init_weights_continuation(tmp_path: Path, set_random_seeds: None) -> None:
    """A model with new heads loads an older checkpoint; the new heads stay fresh."""
    (tmp_path / "o").mkdir()
    old_cfg = _model_config(tmp_path / "o", student_head=False)
    old_cfg.open_set_head_config = None
    old = old_cfg.build()
    path = tmp_path / "weights.pth"
    torch.save(old.state_dict(), path)
    new = _model_config(tmp_path).build()
    with pytest.raises(RuntimeError, match="missing keys"):
        load_init_weights(new, str(path))
    missing = load_init_weights(
        new, str(path), allow_missing=("open_set_head.", "open_set_student_head.")
    )
    assert missing and all(k.startswith("open_set") for k in missing)
    for k, v in old.state_dict().items():
        torch.testing.assert_close(new.state_dict()[k], v)
    # A resized student is a shape mismatch unless ignored.
    sd = old.state_dict()
    sd["encoder.attention_pooler.student.0.weight"] = torch.zeros(3, 16)
    torch.save(sd, path)
    with pytest.raises(RuntimeError, match="shape mismatches"):
        load_init_weights(new, str(path), allow_missing=("open_set",))
    load_init_weights(
        new,
        str(path),
        allow_missing=("open_set", "encoder.attention_pooler.student."),
        ignore=("encoder.attention_pooler.student.",),
    )
    # Through the train module config.
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        torch.save(old.state_dict(), path)
        tm = _train_module(
            _model_config(tmp_path).build(),
            init_weights_path=str(path),
            init_weights_allow_missing=["open_set_head.", "open_set_student_head."],
        )
    torch.testing.assert_close(
        tm.model.encoder.blocks[0].attn.q.weight,
        old.encoder.blocks[0].attn.q.weight,
    )


def _save_teacher(model_config: LatentMIMConfig, model, path: Path) -> str:
    """A checkpoint dir (config.json + weights.pth) as the converter writes it."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model": model_config.as_config_dict()})
    )
    torch.save(model.state_dict(), path / "weights.pth")
    return str(path)


def test_feature_distill(tmp_path: Path, set_random_seeds: None) -> None:
    """R13: 1 - cos to a frozen teacher on the unmasked view; zero at the teacher's weights."""
    cfg = _model_config(tmp_path)
    model = cfg.build()
    teacher_dir = _save_teacher(cfg, model, tmp_path / "teacher")
    tm = _train_module(
        model, open_set_masked_weight=1.0, feature_distill_checkpoint=teacher_dir,
        feature_distill_weight=3.0,
    )
    teacher = tm.feature_distill_teacher
    assert teacher is not None and not teacher.training
    assert all(not p.requires_grad for p in teacher.parameters())
    # The teacher is not part of the model (never trained or checkpointed).
    model_params = {id(p) for p in model.parameters()}
    assert not any(id(p) in model_params for p in teacher.parameters())
    assert tm.unmasked_view_active() and not tm.open_set_unmasked_active()
    model.eval()  # same weights, no dropout: student == teacher
    batch = _batch()
    loss, metrics = tm.unmasked_open_set_forward(batch, 2, 1)
    assert float(loss) == pytest.approx(0.0, abs=1e-5)
    assert float(metrics["feature_distill/cos"]) == pytest.approx(1.0, abs=1e-5)
    assert "open_set_unmasked/ce" not in metrics
    # Move the student away: the loss is 3 x mean(1 - cos) and reaches the encoder.
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(0.05 * torch.randn_like(p))
    model.zero_grad()
    loss, metrics = tm.unmasked_open_set_forward(batch, 2, 1)
    x = restrict_modalities(batch.unmask(), MODALITIES)
    s = model.encoder(x, patch_size=2, location_query_patch_size=1)["location_tokens"]
    t = teacher(x, patch_size=2, location_query_patch_size=1)["location_tokens"]
    want = (1 - torch.nn.functional.cosine_similarity(s, t, dim=-1)).mean()
    torch.testing.assert_close(loss, 3.0 * want)
    torch.testing.assert_close(metrics["feature_distill/loss"], want.detach())
    loss.backward()
    assert _encoder_grad(model) > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_feature_distill_chunked_and_train_batch(
    tmp_path: Path, set_random_seeds: None
) -> None:
    """Chunked == unchunked; train_batch logs the distill metrics next to the head's."""
    cfg = _model_config(tmp_path)
    model = cfg.build()
    teacher_dir = _save_teacher(cfg, model, tmp_path / "teacher")
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(0.05 * torch.randn_like(p))
    model.eval()
    batch = _batch()
    results = []
    for chunk_tokens in (None, 16):
        tm = _train_module(
            model,
            feature_distill_checkpoint=teacher_dir,
            max_forward_unmasked_spatial_tokens=chunk_tokens,
        )
        model.zero_grad()
        loss, metrics = tm.unmasked_open_set_forward(batch, 2, 1)
        loss.backward()
        grad = model.encoder.blocks[0].attn.q.weight.grad.clone()
        results.append((loss.detach(), grad, float(metrics["feature_distill/chunks"])))
    assert results[0][2] == 1 and results[1][2] == 4
    torch.testing.assert_close(results[0][0], results[1][0])
    torch.testing.assert_close(results[0][1], results[1][1], rtol=1e-4, atol=1e-6)
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        tm = _train_module(
            _model_config(tmp_path).build(),
            open_set_masked_weight=1.0,
            feature_distill_checkpoint=teacher_dir,
        )
        trainer = _attach(tm)
        tm.train_batch((2, _batch(), 1))
    m = trainer.metrics
    assert "feature_distill/loss" in m and "feature_distill/cos" in m
    assert "open_set/ce" in m and "open_set_unmasked/ce" not in m
    assert any("+feature_distill" in k for k in m)


def test_head_projector(tmp_path: Path, set_random_seeds: None) -> None:
    """R15: the MLP projector is opt-in; off = the same state dict as before."""
    plain = _head_config(tmp_path).build(embedding_dim=16, max_patch_size=8)
    assert plain.projector is None
    assert not any(k.startswith("projector") for k in plain.state_dict())
    cfg = _head_config(tmp_path)
    cfg.projector_hidden_dim = 32
    head = cfg.build(embedding_dim=16, max_patch_size=8)
    assert head.projector is not None
    assert head.projector[0].weight.shape == (32, 16)
    assert head.projector[2].weight.shape == (16, 32)
    assert set(head.state_dict()) - set(plain.state_dict()) == {
        "projector.0.weight",
        "projector.0.bias",
        "projector.2.weight",
        "projector.2.bias",
    }
    tokens = torch.randn(4, 4, 4, 16, requires_grad=True)
    loss, metrics = head(tokens, _batch().unmask())
    loss.backward()
    assert head.projector[0].weight.grad.abs().sum() > 0
    assert tokens.grad is not None and tokens.grad.abs().sum() > 0
    assert "open_set/ce_sum" in metrics
