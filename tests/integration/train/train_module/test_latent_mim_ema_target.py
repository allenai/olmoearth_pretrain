"""Integration tests for the mixed (frozen projection + EMA encoder) latent target."""

import copy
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
from olmoearth_pretrain.nn.flexi_vit import EncoderConfig, PredictorConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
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
# WorldCover plays the decode-only map: left out of the EMA target.
EMA_MODALITIES = [Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name]


def _model_config(ema: bool = True, aux_head: bool = True) -> LatentMIMConfig:
    encoder_config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=16,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.0,
        max_sequence_length=12,
    )
    predictor_config = PredictorConfig(
        supported_modality_names=MODALITIES,
        encoder_embedding_size=16,
        decoder_embedding_size=16,
        depth=2,
        mlp_ratio=1.0,
        num_heads=2,
        max_sequence_length=12,
        aux_output_head=aux_head,
    )
    return LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=predictor_config,
        projection_only_target=True,
        ema_target_encoder=ema,
    )


@pytest.fixture
def model(set_random_seeds: None) -> LatentMIM:
    """A small LatentMIM with the frozen projection AND an EMA target encoder."""
    return _model_config().build()


@pytest.fixture
def train_module_config() -> LatentMIMTrainModuleConfig:
    """Train module config with the EMA-target loss."""
    return LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=3,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        ema_target_decay=(0.999, 1.0),
        ema_target_loss_weight=1.0,
        ema_target_modalities=EMA_MODALITIES,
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


def _batch(samples: list[tuple[int, OlmoEarthSample]]) -> tuple[int, ...]:
    masking_strategy = MaskingConfig(strategy_config={"type": "random"}).build()
    return collate_single_masked_batched(
        samples, transform=None, masking_strategy=masking_strategy
    )


def test_config_requires_aux_head_with_ema_target() -> None:
    """The EMA target and the decoder aux head come together."""
    with pytest.raises(ValueError, match="aux_output_head"):
        _model_config(ema=True, aux_head=False).build()
    with pytest.raises(ValueError, match="aux_output_head"):
        _model_config(ema=False, aux_head=True).build()


def test_train_module_requires_ema_modalities(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig
) -> None:
    """A model with an EMA target needs ema_target_modalities."""
    train_module_config.ema_target_modalities = None
    with pytest.raises(ValueError, match="ema_target_modalities"):
        _build(train_module_config, model)


def test_ema_target_is_a_frozen_full_encoder_copy(model: LatentMIM) -> None:
    """The EMA encoder starts equal to the encoder and never requires grad."""
    assert model.ema_target_encoder is not None
    assert len(model.ema_target_encoder.blocks) == len(model.encoder.blocks)
    for p, tp in zip(
        model.encoder.parameters(), model.ema_target_encoder.parameters(), strict=True
    ):
        assert torch.equal(p, tp)
        assert not tp.requires_grad
    # The v1.3 projection target is still there.
    assert type(model.target_encoder).__name__ == "FrozenTargetProjection"


def test_both_loss_terms_present_and_summed(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Total latent loss = projection-target loss + weight * EMA-target loss."""
    patch_size, batch = _batch(samples_without_missing_modalities)[:2]
    for weight in (1.0, 0.5):
        config = copy.deepcopy(train_module_config)
        config.ema_target_loss_weight = weight
        train_module, _ = _build(config, copy.deepcopy(model))
        torch.manual_seed(0)
        loss, _, _, _, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        proj, ema = extra["projection_target_loss"], extra["ema_target_loss"]
        check_loss_is_a_reasonable_value(proj)
        check_loss_is_a_reasonable_value(ema)
        assert ema > 0
        assert torch.allclose(loss.detach(), proj + weight * ema)
        assert "_aux_decoded" not in extra


def test_train_batch_grads(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """No gradient reaches the EMA encoder; the encoder and aux head get gradients."""
    batch = _batch(samples_without_missing_modalities)
    train_module, trainer = _build(train_module_config, model)
    train_module.train_batch(batch)
    assert "+ema_target" in train_module.total_loss_name
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )
    assert trainer._metrics["train/ema_target_decay"] == pytest.approx(0.999)
    assert model.ema_target_encoder is not None
    assert all(p.grad is None for p in model.ema_target_encoder.parameters())
    aux = model.decoder.to_aux_output_embed
    assert aux is not None and aux.weight.grad is not None
    assert aux.weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.blocks.parameters()
    )


def test_ema_update(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig
) -> None:
    """Ema <- d * ema + (1 - d) * online, with d ramped linearly over training."""
    train_module, trainer = _build(train_module_config, model)
    assert model.ema_target_encoder is not None
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(torch.randn_like(p))
    for step, decay in ((0, 0.999), (50, 0.9995)):
        trainer.global_step = step
        before = [tp.clone() for tp in model.ema_target_encoder.parameters()]
        train_module.update_ema_target_encoder()
        for p, tp, old in zip(
            model.encoder.parameters(),
            model.ema_target_encoder.parameters(),
            before,
            strict=True,
        ):
            assert torch.allclose(tp, decay * old + (1 - decay) * p, atol=1e-6)
        assert trainer._metrics["train/ema_target_decay"] == pytest.approx(decay)
    # The frozen projection target is never touched.
    for p in model.target_encoder.parameters():
        assert not p.requires_grad


def test_ema_target_modalities_full_depth(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The EMA target covers only the selected modalities, at full depth."""
    patch_size, batch = _batch(samples_without_missing_modalities)[:2]
    train_module, _ = _build(train_module_config, model)
    model.eval()
    target = train_module.ema_target_forward(batch, patch_size)
    assert sorted(target.modalities) == sorted(EMA_MODALITIES)
    # Not the depth-0 projection: the blocks ran.
    shallow = model.target_encoder(batch.unmask(), patch_size=patch_size)
    s2 = Modality.SENTINEL2_L2A.name
    assert not torch.allclose(
        getattr(target, s2), getattr(shallow["tokens_and_masks"], s2)
    )
    # Equal to the EMA encoder's own full forward on the unmasked selected modalities.
    drop = {Modality.WORLDCOVER.name: None, "worldcover_mask": None}
    drop.update({Modality.LATLON.name: None, "latlon_mask": None})
    ref = model.ema_target_encoder(
        batch.unmask()._replace(**drop), patch_size=patch_size
    )["tokens_and_masks"]
    assert torch.allclose(getattr(target, s2), getattr(ref, s2), atol=1e-5)
    # The left-out map never influences the EMA target.
    changed: MaskedOlmoEarthSample = batch._replace(
        worldcover=torch.randn_like(batch.worldcover)
    )
    target2 = train_module.ema_target_forward(changed, patch_size)
    assert torch.equal(getattr(target, s2), getattr(target2, s2))


def test_checkpoint_round_trip(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig, tmp_path: Path
) -> None:
    """The EMA encoder is saved and restored with the model (DCP)."""
    train_module, _ = _build(train_module_config, model)
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(torch.randn_like(p))
    train_module.update_ema_target_encoder()
    state = model.state_dict()
    ema_keys = [k for k in state if k.startswith("ema_target_encoder.")]
    assert ema_keys and "decoder.to_aux_output_embed.weight" in state
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt"))

    fresh = _model_config().build()
    assert not torch.equal(
        fresh.state_dict()[ema_keys[0]], state[ema_keys[0]]
    ) or not torch.equal(fresh.state_dict()[ema_keys[-1]], state[ema_keys[-1]])
    fresh_state = fresh.state_dict()
    dcp.load(fresh_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh.load_state_dict(fresh_state)
    for k, v in model.state_dict().items():
        assert torch.equal(fresh.state_dict()[k], v), k
    # EMA encoder differs from the online encoder after the update, and both restored.
    assert fresh.ema_target_encoder is not None
    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            fresh.encoder.parameters(), fresh.ema_target_encoder.parameters()
        )
    )


def test_decoder_without_aux_head_unchanged(set_random_seeds: None) -> None:
    """Adding the aux head leaves the main predictions and other params unchanged."""
    torch.manual_seed(0)
    plain = _model_config(ema=False, aux_head=False).build()
    torch.manual_seed(0)
    mixed = _model_config().build()
    plain_state = plain.state_dict()
    for k, v in plain_state.items():
        assert torch.equal(mixed.state_dict()[k], v), k
    assert plain.decoder.to_aux_output_embed is None


def test_cast_once_matches_autocast_with_ema_target(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Cast-once (the production setting) gives the plain-autocast loss and grads.

    The EMA encoder is updated in place before the cast copies refresh, so it must
    see its updated weights; run two steps with an online-weight change in between.
    """
    from olmo_core.config import DType

    batch = _batch(samples_without_missing_modalities)
    results = []
    for cast_once in (False, True):
        config = copy.deepcopy(train_module_config)
        config.autocast_precision = DType.bfloat16
        config.cast_linear_weights_once = cast_once
        m = copy.deepcopy(model)
        train_module, trainer = _build(config, m)
        assert (train_module.weight_caster is not None) == cast_once
        torch.manual_seed(0)
        train_module.train_batch(batch)
        with torch.no_grad():
            for p in m.encoder.parameters():
                if p.grad is not None:
                    p.sub_(0.1 * p.grad.sign())
                    p.grad = None
        for p in m.parameters():
            p.grad = None
        trainer.global_step = 1
        torch.manual_seed(1)
        train_module.train_batch(batch)
        grads = {
            n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None
        }
        results.append(
            (trainer._metrics[f"train/{train_module.total_loss_name}"], grads)
        )
    (loss_ref, grads_ref), (loss_test, grads_test) = results
    assert torch.equal(loss_ref, loss_test)
    assert grads_ref.keys() == grads_test.keys()
    mismatched = [n for n in grads_ref if not torch.equal(grads_ref[n], grads_test[n])]
    assert not mismatched, mismatched


def _pooler_model_config() -> LatentMIMConfig:
    """The mixed-target model with an AttentionPooler + student (as in v1.3)."""
    from olmoearth_pretrain.nn.flexi_vit import AttentionPoolerConfig

    config = _model_config()
    enc, dec = config.encoder_config, config.decoder_config
    enc.embedding_size = dec.encoder_embedding_size = dec.decoder_embedding_size = 32
    enc.position_encoding = "rope_3d_mixed"
    dec.position_encoding = "rope"
    enc.attention_pooler_config = AttentionPoolerConfig(
        pooler_dim=32, pooler_depth=1, attn_dim=32, student_dims=[8]
    )
    dec.use_attention_pooler = True
    dec.pooler_dim = 32
    return config


def test_skip_attention_pooler_gives_identical_tokens(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """Skipping the pooler leaves the full-depth target tokens bit-identical."""
    model = _pooler_model_config().build()
    model.eval()
    assert model.ema_target_encoder is not None
    assert model.ema_target_encoder.attention_pooler is not None
    patch_size, batch = _batch(samples_without_missing_modalities)[:2]
    depth = len(model.ema_target_encoder.blocks)
    drop = {"worldcover": None, "worldcover_mask": None}
    drop.update({"latlon": None, "latlon_mask": None})
    ema_input = batch.unmask()._replace(**drop)
    exits = {m: depth for m in EMA_MODALITIES}
    with torch.no_grad():
        full = model.ema_target_encoder(
            ema_input, patch_size=patch_size, token_exit_cfg=exits
        )
        skipped = model.ema_target_encoder(
            ema_input,
            patch_size=patch_size,
            token_exit_cfg=exits,
            skip_attention_pooler=True,
        )
    assert "location_tokens" in full and "location_tokens" not in skipped
    for m in EMA_MODALITIES:
        assert torch.equal(
            getattr(full["tokens_and_masks"], m),
            getattr(skipped["tokens_and_masks"], m),
        )
        mask = full["tokens_and_masks"].get_masked_modality_name(m)
        assert torch.equal(
            getattr(full["tokens_and_masks"], mask),
            getattr(skipped["tokens_and_masks"], mask),
        )


def test_ema_target_pass_skips_pooler_and_trains(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
) -> None:
    """With an AttentionPooler, the EMA target pass never runs the EMA pooler."""
    model = _pooler_model_config().build()
    assert model.ema_target_encoder is not None
    calls = []
    model.ema_target_encoder.attention_pooler.register_forward_hook(
        lambda *a: calls.append(1)
    )
    online_calls = []
    model.encoder.attention_pooler.register_forward_hook(
        lambda *a: online_calls.append(1)
    )
    train_module, trainer = _build(train_module_config, model)
    train_module.train_batch(_batch(samples_without_missing_modalities))
    assert not calls
    assert online_calls
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )


def test_tmerge_encoder_keeps_unmerged_ema_target(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,
    set_random_seeds: None,
    tmp_path: Path,
) -> None:
    """With temporal merging the EMA copy does not merge: full token set, full depth."""
    from olmoearth_pretrain.nn.tmerge import TmergeConfig

    def config() -> LatentMIMConfig:
        c = _model_config()
        c.encoder_config.tmerge_config = TmergeConfig(
            merge_after_block=0, train_fraction_range=[0.4, 0.6], eval_fraction=0.5
        )
        return c

    model = config().build()
    assert model.encoder.tmerge is not None
    assert model.ema_target_encoder is not None
    assert model.ema_target_encoder.tmerge is None
    # Same parameters (temporal merging has none), so the EMA update pairs them up.
    for p, tp in zip(
        model.encoder.parameters(), model.ema_target_encoder.parameters(), strict=True
    ):
        assert torch.equal(p, tp)

    # The target equals a plain (no tmerge) encoder's full-depth output.
    plain = _model_config().build()
    assert plain.ema_target_encoder is not None
    plain.ema_target_encoder.load_state_dict(model.ema_target_encoder.state_dict())
    batch = _batch(samples_without_missing_modalities)
    patch_size, masked = batch[:2]
    plain_module, _ = _build(copy.deepcopy(train_module_config), plain)
    train_module, trainer = _build(train_module_config, model)
    target = train_module.ema_target_forward(masked, patch_size)
    ref = plain_module.ema_target_forward(masked, patch_size)
    for m in EMA_MODALITIES:
        assert torch.equal(getattr(target, m), getattr(ref, m))

    # A train step runs: gradients reach the merging encoder, none the EMA copy.
    train_module.train_batch(batch)
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )
    assert "+ema_target" in train_module.total_loss_name
    assert all(p.grad is None for p in model.ema_target_encoder.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.blocks.parameters()
    )
    train_module.update_ema_target_encoder()

    # Checkpoint keys are those of the model without merging, and round-trip.
    state = model.state_dict()
    assert state.keys() == plain.state_dict().keys()
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh = config().build()
    fresh_state = fresh.state_dict()
    dcp.load(fresh_state, checkpoint_id=str(tmp_path / "ckpt"))
    fresh.load_state_dict(fresh_state)
    for k, v in state.items():
        assert torch.equal(fresh.state_dict()[k], v), k
