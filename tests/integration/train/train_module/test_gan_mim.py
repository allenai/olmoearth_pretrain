"""Integration tests for the GAN (L1 + adversarial) masked pixel train module."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.collate import collate_single_masked_batched
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.data.transform import TransformConfig
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.encodings import PositionEncoding
from olmoearth_pretrain.nn.flexi_vit import (
    EncoderConfig,
    PerceiverConfig,
    PredictorConfig,
)
from olmoearth_pretrain.nn.gan import PixelHeadConfig, composite_sample
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import MaskingConfig
from olmoearth_pretrain.train.train_module.gan_mim import (
    GANMIMTrainModule,
    GANMIMTrainModuleConfig,
)

torch.set_default_device("cpu")

PIXEL_MODALITIES = [Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name]
DIM = 16


class MockTrainer:
    """Minimal trainer stand-in."""

    def __init__(self, global_step: int = 0) -> None:
        """Init."""
        self._metrics: dict[str, float] = {}
        self.global_step = global_step
        self.max_steps = 100

    def record_metric(self, name, value, reduce_type=None, namespace=None) -> None:  # noqa: D102
        self._metrics[name] = value


def _model(adversarial: bool) -> LatentMIM:
    encoder = EncoderConfig(
        supported_modality_names=PIXEL_MODALITIES,
        embedding_size=DIM,
        max_patch_size=8,
        num_heads=2,
        mlp_ratio=1.0,
        depth=2,
        drop_path=0.0,
        max_sequence_length=12,
        position_encoding=PositionEncoding.AXIAL_2D_ROPE.value,
        perceiver_config=PerceiverConfig(register_dim=DIM, latent_depth=1),
    )
    decoder = PredictorConfig(
        supported_modality_names=PIXEL_MODALITIES,
        encoder_embedding_size=DIM,
        decoder_embedding_size=DIM,
        depth=2,
        mlp_ratio=1.0,
        num_heads=2,
        max_sequence_length=12,
        use_perceiver=True,
        register_dim=DIM,
        query_self_attn=True,
        position_encoding=PositionEncoding.AXIAL_2D_ROPE.value,
    )
    config = LatentMIMConfig(
        encoder_config=encoder,
        decoder_config=decoder,
        projection_only_target=True,
        pixel_head_config=PixelHeadConfig(
            modality_names=PIXEL_MODALITIES, embedding_size=DIM, max_patch_size=8
        ),
        discriminator_config=(
            replace(
                decoder,
                depth=1,
                query_self_attn=False,
                keep_input_tokens=True,
                output_embedding_size=1,
            )
            if adversarial
            else None
        ),
    )
    return config.build()


def _train_module(model: LatentMIM, adversarial: bool) -> GANMIMTrainModule:
    config = GANMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4, weight_decay=0.0),
        rank_microbatch_size=2,
        loss_config=LossConfig(loss_config={"type": "patch_discrimination"}),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={m: 0 for m in Modality.names()},
        ema_decay=(1.0, 1.0),
        max_grad_norm=1.0,
        transform_config=TransformConfig(transform_type="no_transform"),
        pixel_modalities=PIXEL_MODALITIES,
        adversarial=adversarial,
        adv_warmup_start_step=10,
        adv_warmup_end_step=20,
    )
    return config.build(model, device=torch.device("cpu"))


def _attach(train_module: GANMIMTrainModule, global_step: int) -> MockTrainer:
    trainer = MockTrainer(global_step)
    train_module.on_attach = MagicMock(return_value=None)  # type: ignore
    train_module._attach_trainer(trainer)
    return trainer


def _batch(
    samples: list[tuple[int, OlmoEarthSample]],
) -> tuple[int, MaskedOlmoEarthSample]:
    masking = MaskingConfig(strategy_config={"type": "random"}).build()
    return collate_single_masked_batched(
        samples, transform=None, masking_strategy=masking
    )


@pytest.mark.parametrize("global_step", [0, 15, 50])
def test_gan_train_batch(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
    global_step: int,
) -> None:
    """A train step runs before, during and after the adversarial warmup."""
    model = _model(adversarial=True)
    batch = _batch(samples_without_missing_modalities)
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = _train_module(model, adversarial=True)
        trainer = _attach(train_module, global_step)
        train_module.train_batch(batch)
    loss = trainer._metrics["train/l1+adv+disc"]
    assert torch.isfinite(torch.as_tensor(loss))
    assert "gan/d_loss" in trainer._metrics
    assert "gan/d_acc_real" in trainer._metrics
    if global_step >= 10:
        assert "gan/g_adv" in trainer._metrics
        assert float(trainer._metrics["gan/adaptive_weight"]) > 0
    else:
        assert "gan/g_adv" not in trainer._metrics
    # Every trainable parameter got a gradient (D and generator alike).
    for name, p in model.named_parameters():
        if name == "discriminator.mask_token":
            continue  # unused: the discriminator keeps its input tokens
        if p.requires_grad and name.startswith(("discriminator.", "pixel_head.")):
            assert p.grad is not None, name


def test_l1_only_train_batch(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """The L1-only baseline trains without a discriminator."""
    model = _model(adversarial=False)
    batch = _batch(samples_without_missing_modalities)
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = _train_module(model, adversarial=False)
        trainer = _attach(train_module, 0)
        train_module.train_batch(batch)
    loss = float(trainer._metrics["train/l1"])
    assert 0 < loss < 10


def _forward_parts(
    samples: list[tuple[int, OlmoEarthSample]],
) -> tuple[LatentMIM, GANMIMTrainModule, MaskedOlmoEarthSample, int, dict, object]:
    model = _model(adversarial=True)
    patch_size, batch = _batch(samples)
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = _train_module(model, adversarial=True)
        _attach(train_module, 50)
    model.train()
    out = model(batch, patch_size)
    decoded, student_outputs = out[1], out[6]
    pixels = model.pixel_head(decoded, patch_size)
    return model, train_module, batch, patch_size, student_outputs, pixels


def test_generator_adversarial_gradient_skips_discriminator(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """The frozen pass sends gradient to the generator only."""
    model, tm, batch, patch_size, so, pixels = _forward_parts(
        samples_without_missing_modalities
    )
    tok_cfg = model.encoder.patch_embeddings.tokenization_config
    logits, mask = tm._disc_logits(
        composite_sample(batch, pixels, PIXEL_MODALITIES, tok_cfg),
        patch_size,
        so["register_grid"].detach(),
        so["register_positions"],
        frozen=True,
    )
    assert mask.any()
    torch.nn.functional.softplus(-logits[mask]).mean().backward()
    for name, p in model.discriminator.named_parameters():
        assert p.grad is None, name
    # Gradient reaches the generator: pixel head and decoder.
    assert any(p.grad is not None for p in model.pixel_head.parameters())
    assert model.decoder.to_output_embed.weight.grad is not None


def test_frozen_pass_has_no_parameter_path(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """With detached pixels and registers, the frozen pass touches no parameter."""
    model, tm, batch, patch_size, so, pixels = _forward_parts(
        samples_without_missing_modalities
    )
    tok_cfg = model.encoder.patch_embeddings.tokenization_config
    detached = type(pixels)(**{k: v.detach() for k, v in pixels.as_dict().items()})
    logits, _ = tm._disc_logits(
        composite_sample(batch, detached, PIXEL_MODALITIES, tok_cfg),
        patch_size,
        so["register_grid"].detach(),
        so["register_positions"],
        frozen=True,
    )
    assert not logits.requires_grad


def test_discriminator_loss_trains_encoder(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """The discriminator loss reaches D and, through the registers, the encoder."""
    model, tm, batch, patch_size, so, pixels = _forward_parts(
        samples_without_missing_modalities
    )
    logits, mask = tm._disc_logits(
        batch, patch_size, so["register_grid"], so["register_positions"], frozen=False
    )
    torch.nn.functional.softplus(-logits[mask]).mean().backward()
    missing = [
        n
        for n, p in model.discriminator.named_parameters()
        if p.requires_grad and p.grad is None and n != "mask_token"
    ]
    assert not missing, missing
    assert model.encoder.perceiver is not None
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.blocks.parameters()
    )
    # The generator's decoder is not on this path.
    assert model.decoder.to_output_embed.weight.grad is None


def test_detached_discriminator_loss_trains_only_discriminator(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """disc_trains_encoder=False: the D loss reaches D but not the encoder."""
    model, tm, batch, patch_size, so, pixels = _forward_parts(
        samples_without_missing_modalities
    )
    logits, mask = tm._disc_logits(
        batch,
        patch_size,
        so["register_grid"].detach(),
        so["register_positions"],
        frozen=False,
        frozen_embeddings=True,
    )
    torch.nn.functional.softplus(-logits[mask]).mean().backward()
    missing = [
        n
        for n, p in model.discriminator.named_parameters()
        if p.requires_grad and p.grad is None and n != "mask_token"
    ]
    assert not missing, missing
    for name, p in model.encoder.named_parameters():
        assert p.grad is None, name
    assert model.decoder.to_output_embed.weight.grad is None


def test_composite_sample_replaces_only_decoder_pixels(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """Real pixels stay wherever the token is not DECODER."""
    model, _, batch, patch_size, _, pixels = _forward_parts(
        samples_without_missing_modalities
    )
    tok_cfg = model.encoder.patch_embeddings.tokenization_config
    comp = composite_sample(batch, pixels, PIXEL_MODALITIES, tok_cfg)
    for name in PIXEL_MODALITIES:
        mask = getattr(batch, MaskedOlmoEarthSample.get_masked_modality_name(name))
        real = getattr(batch, name)
        new = getattr(comp, name)
        gen = getattr(pixels, name)
        assert new.shape == real.shape
        offset = 0
        covered = set()
        for set_idx, idxs in enumerate(tok_cfg.get_bandset_indices(name)):
            dec = (mask[..., set_idx] == MaskValue.DECODER.value).unsqueeze(-1)
            idx = torch.tensor(idxs)
            gen_set = gen[..., offset : offset + len(idxs)]
            offset += len(idxs)
            covered.update(idxs)
            assert torch.equal(
                torch.where(dec, gen_set.to(real.dtype), real[..., idx]),
                new[..., idx],
            )
        for c in range(real.shape[-1]):
            if c not in covered:  # channels outside the band sets stay real
                assert torch.equal(real[..., c], new[..., c])


def test_self_attn_decoder_handles_empty_samples(set_random_seeds: None) -> None:
    """A sample with nothing to decode gives finite outputs with query self-attn."""
    model = _model(adversarial=True)
    model.eval()
    b, h, w, t = 2, 4, 4, 3
    reg = torch.randn(b, 2, 2, DIM)
    reg_pos = torch.zeros(b, 4, 2)
    tokens = torch.randn(b, h, w, t, 3, DIM)
    mask = torch.full((b, h, w, t, 3), MaskValue.ONLINE_ENCODER.value)
    mask[0, :2] = MaskValue.DECODER.value  # sample 1 has no DECODER tokens
    from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks

    x = TokensAndMasks(sentinel2_l2a=tokens, sentinel2_l2a_mask=mask)
    timestamps = torch.tensor([[[15, m, 2024] for m in range(1, t + 1)]] * b)
    out = model.decoder(
        x, timestamps, patch_size=1, registers=reg, register_positions=reg_pos
    )
    assert torch.isfinite(out.sentinel2_l2a).all()
