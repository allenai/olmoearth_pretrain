"""Round 5 W384featX: token-feature distillation at an intermediate encoder block."""

import copy

import pytest
import torch
from torch import nn

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.nn.latent_mim import BLOCK_TOKENS_KEY, LatentMIM
from olmoearth_pretrain.nn.utils import unpack_encoder_output
from olmoearth_pretrain.train.token_feature_distill import token_feature_distill_loss
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig

from . import test_token_feature_distill as feat
from .test_token_feature_distill import (  # noqa: F401  (fixtures)
    fp32_matmul_highest,
    teacher_dir,
    train_module_config,
)

torch.set_default_device("cpu")

DEPTH = 1  # of the 2 blocks of the test encoders


def _block_model(depths: list[int] | None = None) -> LatentMIM:
    config = feat._model_config(feat.STUDENT_DIM, feat.TEACHER_DIM)
    config.feature_distill_block_depths = [DEPTH] if depths is None else depths
    return config.build()


def _truncated(encoder: nn.Module, depth: int) -> nn.Module:
    """The encoder cut after ``depth`` blocks, without the final norm."""
    cut = copy.deepcopy(encoder)
    cut.blocks = cut.blocks[:depth]
    cut.norm = nn.Identity()
    cut.capture_block_depths = ()
    return cut


def test_capture_equals_truncated_encoder(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
    fp32_matmul_highest: None,  # noqa: F811
) -> None:
    """The captured block output is the encoder cut there (masked tokens removed and restored)."""
    model = _block_model()
    encoder = model.encoder
    assert encoder.capture_block_depths == (DEPTH,)
    # the target copy does not capture
    assert getattr(model.target_encoder, "capture_block_depths", ()) == ()
    patch_size, batch = feat._batch(samples_without_missing_modalities)
    out = encoder(batch, patch_size=patch_size)
    captured = out["block_tokens"][str(DEPTH)]
    expected, _, _ = unpack_encoder_output(
        _truncated(encoder, DEPTH)(batch, patch_size=patch_size)
    )
    for name in expected.modalities:
        torch.testing.assert_close(getattr(captured, name), getattr(expected, name))
        mask_name = batch.get_masked_modality_name(name)
        assert torch.equal(getattr(captured, mask_name), getattr(expected, mask_name))
    # nothing leaks into the next forward once capture is off
    encoder.capture_block_depths = ()
    assert "block_tokens" not in encoder(batch, patch_size=patch_size)


def test_forward_hands_block_tokens_to_the_train_module(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    set_random_seeds: None,
) -> None:
    """LatentMIM.forward puts the captured tokens in extra_metrics, not the decoder."""
    model = _block_model()
    patch_size, batch = feat._batch(samples_without_missing_modalities)
    extra = model(batch, patch_size)[4]
    assert set(extra[BLOCK_TOKENS_KEY]) == {str(DEPTH)}


def test_block_loss_wiring_and_teacher_capture(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
    set_random_seeds: None,
) -> None:
    """Total = loss without distillation + w * final loss + w_b * block loss."""
    patch_size, batch = feat._batch(samples_without_missing_modalities)
    model = _block_model()
    results = {}
    for weight, block_weight in ((0.0, 0.0), (3.0, 3.0), (1.0, 0.5)):
        config = copy.deepcopy(train_module_config)
        config.feature_distill_loss_weight = weight
        config.feature_distill_block_loss_weight = block_weight
        train_module, _ = feat._build(config, copy.deepcopy(model))
        assert train_module.feature_distill_teacher.capture_block_depths == (DEPTH,)
        torch.manual_seed(0)
        loss, _, _, _, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        assert BLOCK_TOKENS_KEY not in extra
        results[(weight, block_weight)] = (loss.detach(), extra)
    base = results[(0.0, 0.0)][0]
    for (weight, block_weight), (loss, extra) in results.items():
        fd = extra["feature_distill_loss"]
        fb = extra[f"feature_distill_b{DEPTH}_loss"]
        assert torch.isfinite(fb) and fb > 0
        assert -1 <= extra[f"feature_distill_b{DEPTH}_cosine"] <= 1
        torch.testing.assert_close(loss, base + weight * fd + block_weight * fb)


def test_block_weight_defaults_to_the_final_weight(
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
    set_random_seeds: None,
) -> None:
    """feature_distill_block_loss_weight=None uses feature_distill_loss_weight."""
    config = copy.deepcopy(train_module_config)
    config.feature_distill_loss_weight = 2.5
    train_module, _ = feat._build(config, _block_model())
    assert train_module.feature_distill_block_loss_weight == 2.5


def test_block_loss_alone_reaches_early_blocks_and_its_projector(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
    set_random_seeds: None,
) -> None:
    """The block-1 loss trains block 0 and its own projector only (not block 1 or the final one)."""
    model = _block_model()
    patch_size, batch = feat._batch(samples_without_missing_modalities)
    train_module, _ = feat._build(train_module_config, model)
    _, teacher_blocks = train_module.feature_distill_teacher_outputs(batch, patch_size)
    assert teacher_blocks is not None
    out = model.encoder(batch, patch_size=patch_size)
    key = str(DEPTH)
    loss, _, n = token_feature_distill_loss(
        out["block_tokens"][key],
        teacher_blocks[key],
        model.feature_distill_block_projectors[key],
    )
    assert n > 0
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
    hit = {n for n, g in zip(params, grads) if g is not None and g.abs().sum() > 0}
    assert any(n.startswith("encoder.blocks.0.") for n in hit)
    assert not any(n.startswith("encoder.blocks.1.") for n in hit)
    assert f"feature_distill_block_projectors.{key}.1.weight" in hit
    assert not any(n.startswith("feature_distill_projector") for n in hit)


def test_chunked_forward_matches_full_batch_with_block_loss(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
    fp32_matmul_highest: None,  # noqa: F811
) -> None:
    """Chunked = unchunked with the block loss (its tokens ride through the chunking)."""
    patch_size, batch = feat._batch(samples_without_missing_modalities)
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
        config.feature_distill_block_loss_weight = 3.0
        torch.manual_seed(0)
        train_module, _ = feat._build(config, _block_model())
        assert train_module.num_forward_chunks(batch, patch_size, None) == (
            1 if limit is None else 3
        )
        torch.manual_seed(1)
        loss, _, _, _, extra = train_module.model_forward(
            batch, patch_size, train_module.token_exit_cfg
        )
        loss.backward()
        results.append(
            (
                loss.detach(),
                extra[f"feature_distill_b{DEPTH}_loss"],
                {
                    n: p.grad.clone()
                    for n, p in train_module.model.named_parameters()
                    if p.grad is not None
                },
            )
        )
    (loss_full, fb_full, grads_full), (loss_chunked, fb_chunked, grads_chunked) = (
        results
    )
    torch.testing.assert_close(loss_chunked, loss_full, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(fb_chunked, fb_full, rtol=1e-5, atol=1e-6)
    assert grads_chunked.keys() == grads_full.keys()
    assert f"feature_distill_block_projectors.{DEPTH}.1.weight" in grads_full
    for name, g in grads_full.items():
        err = (grads_chunked[name] - g).norm() / g.norm().clamp(min=1e-12)
        assert err < 1e-4, f"{name}: relative gradient error {err:.2e}"


def test_state_dict_extra_keys_and_validation() -> None:
    """Only the projectors are extra in the state; bad depths are rejected."""
    plain = set(feat._model_config(feat.STUDENT_DIM).build().state_dict())
    extra = set(_block_model().state_dict()) - plain
    assert extra == {
        "feature_distill_projector.weight",
        "feature_distill_projector.bias",
        f"feature_distill_block_projectors.{DEPTH}.1.weight",
        f"feature_distill_block_projectors.{DEPTH}.1.bias",
    }
    with pytest.raises(ValueError):
        _block_model([3])
    config = feat._model_config(feat.STUDENT_DIM)
    config.feature_distill_block_depths = [1]
    with pytest.raises(ValueError):
        config.build()


def test_block_projectors_need_a_teacher(
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
) -> None:
    """Block projectors without a teacher checkpoint are a configuration error."""
    config = copy.deepcopy(train_module_config)
    config.feature_distill_teacher_checkpoint = None
    with pytest.raises(ValueError):
        feat._build(config, _block_model())
