"""Integration tests for the cross-scale EMA target (finer-patch EMA teacher)."""

import copy

import pytest
import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import TokensAndMasks
from olmoearth_pretrain.nn.latent_mim import LatentMIM, LatentMIMConfig
from olmoearth_pretrain.train.cross_scale_target import (
    aux_to_fine_grid,
    first_samples,
    num_cross_scale_samples,
)
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

from .helper import check_loss_is_a_reasonable_value
from .test_latent_mim_ema_target import (
    EMA_MODALITIES,
    _batch,
    _build,
    _model_config,
)
from .test_latent_mim_ema_target import (
    train_module_config as _ema_train_module_config,  # noqa: F401  (fixture)
)

torch.set_default_device("cpu")

S2 = Modality.SENTINEL2_L2A.name
# The fixture samples are 8 x 8 px: a 2 x 2 student grid, a 4 x 4 teacher grid.
STUDENT_PS = 4
TEACHER_PS = 2


def _cross_scale_model_config() -> LatentMIMConfig:
    config = _model_config()
    config.decoder_config.aux_output_factor = 4
    return config


@pytest.fixture
def model(set_random_seeds: None) -> LatentMIM:
    """A small LatentMIM whose aux head predicts 2 x 2 teacher tokens per cell."""
    return _cross_scale_model_config().build()


@pytest.fixture
def train_module_config(
    _ema_train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
) -> LatentMIMTrainModuleConfig:
    """Train module config with the EMA teacher at half the student's patch size."""
    config = copy.deepcopy(_ema_train_module_config)
    config.ema_target_patch_size = TEACHER_PS
    return config


def test_aux_to_fine_grid_layout() -> None:
    """Sub-token (a, b) of cell (i, j) lands at fine position (2i + a, 2j + b)."""
    b, h, w, t, s, d, r = 3, 2, 3, 2, 1, 5, 2
    aux = torch.randn(b, h, w, t, s, r * r * d)
    mask = torch.randint(0, 3, (b, h, w, t, s))
    fine = aux_to_fine_grid(
        TokensAndMasks(**{S2: aux, f"{S2}_mask": mask}), [S2], ratio=r, n=2
    )
    tokens, fine_mask = getattr(fine, S2), getattr(fine, f"{S2}_mask")
    assert tokens.shape == (2, h * r, w * r, t, s, d)
    assert fine_mask.shape == (2, h * r, w * r, t, s)
    for i in range(h):
        for j in range(w):
            for a in range(r):
                for c in range(r):
                    k = a * r + c
                    assert torch.equal(
                        tokens[:, i * r + a, j * r + c],
                        aux[:2, i, j, :, :, k * d : (k + 1) * d],
                    )
                    assert torch.equal(
                        fine_mask[:, i * r + a, j * r + c], mask[:2, i, j]
                    )


def test_config_validation(
    model: LatentMIM, train_module_config: LatentMIMTrainModuleConfig
) -> None:
    """The aux factor and the teacher patch size come together."""
    config = _model_config()
    config.decoder_config.aux_output_head = False
    config.decoder_config.aux_output_factor = 4
    config.ema_target_encoder = False
    with pytest.raises(ValueError, match="aux_output_factor"):
        config.build()
    # Factor 4 without a teacher patch size.
    no_ps = copy.deepcopy(train_module_config)
    no_ps.ema_target_patch_size = None
    with pytest.raises(ValueError, match="ema_target_patch_size"):
        _build(no_ps, model)
    # A teacher patch size with a plain (factor 1) aux head.
    with pytest.raises(ValueError, match="aux_output_factor"):
        _build(train_module_config, _model_config().build())
    aux = model.decoder.to_aux_output_embed
    assert aux is not None
    assert aux.out_features == 4 * model.decoder.to_output_embed.out_features


def test_cross_scale_loss_terms(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Total latent loss = projection-target loss + weight * cross-scale loss."""
    batch = _batch(samples_without_missing_modalities)[1]
    for weight in (1.0, 0.5):
        config = copy.deepcopy(train_module_config)
        config.ema_target_loss_weight = weight
        train_module, _ = _build(config, copy.deepcopy(model))
        assert train_module.ema_target_plan(batch, STUDENT_PS) == (
            TEACHER_PS,
            2,
            batch.batch_size,
        )
        loss, _, _, _, extra = train_module.model_forward(
            batch, STUDENT_PS, train_module.token_exit_cfg
        )
        proj, ema = extra["projection_target_loss"], extra["ema_target_loss"]
        check_loss_is_a_reasonable_value(proj)
        check_loss_is_a_reasonable_value(ema)
        assert ema > 0
        assert torch.allclose(loss.detach(), proj + weight * ema)


def test_teacher_runs_at_the_finer_patch_size(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """The target is the EMA encoder's own full forward at the teacher patch size."""
    batch = _batch(samples_without_missing_modalities)[1]
    train_module, _ = _build(train_module_config, model)
    model.eval()
    assert model.ema_target_encoder is not None
    target = train_module.ema_target_forward(first_samples(batch, 2), TEACHER_PS)
    assert sorted(target.modalities) == sorted(EMA_MODALITIES)
    student_grid = batch.sentinel2_l2a.shape[1] // STUDENT_PS
    assert getattr(target, S2).shape[:3] == (2, 2 * student_grid, 2 * student_grid)
    drop = {Modality.WORLDCOVER.name: None, "worldcover_mask": None}
    drop.update({Modality.LATLON.name: None, "latlon_mask": None})
    ref = model.ema_target_encoder(
        batch.unmask()._replace(**drop), patch_size=TEACHER_PS
    )["tokens_and_masks"]
    assert torch.allclose(getattr(target, S2), getattr(ref, S2)[:2], atol=1e-5)


def test_cost_budget_limits_the_teacher_samples(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """With a budget the loss covers the first n samples only."""
    batch = _batch(samples_without_missing_modalities)[1]
    assert batch.batch_size >= 2
    assert num_cross_scale_samples(batch, EMA_MODALITIES, TEACHER_PS, None) == (
        batch.batch_size
    )
    config = copy.deepcopy(train_module_config)
    config.ema_target_cost_budget = 1.0  # below one sample's cost -> n = 1
    train_module, _ = _build(config, model)
    model.eval()
    assert train_module.ema_target_plan(batch, STUDENT_PS) == (TEACHER_PS, 2, 1)
    _, _, _, _, extra = train_module.model_forward(
        batch, STUDENT_PS, train_module.token_exit_cfg
    )
    # Changing every sample but the first leaves the cross-scale loss unchanged.
    changed = {}
    for name in EMA_MODALITIES:
        value = getattr(batch, name).clone()
        value[1:] = torch.randn_like(value[1:])
        changed[name] = value
    _, _, _, _, extra2 = train_module.model_forward(
        batch._replace(**changed), STUDENT_PS, train_module.token_exit_cfg
    )
    assert torch.allclose(extra["ema_target_loss"], extra2["ema_target_loss"])
    assert not torch.allclose(
        extra["projection_target_loss"], extra2["projection_target_loss"]
    )


def test_no_ema_loss_at_other_patch_sizes(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """A microbatch at the teacher's own patch size has no EMA-target loss."""
    batch = _batch(samples_without_missing_modalities)[1]
    train_module, _ = _build(train_module_config, model)
    assert train_module.ema_target_plan(batch, TEACHER_PS) is None
    loss, _, _, _, extra = train_module.model_forward(
        batch, TEACHER_PS, train_module.token_exit_cfg
    )
    check_loss_is_a_reasonable_value(loss)
    assert not extra or "ema_target_loss" not in extra
    loss.backward()
    aux = model.decoder.to_aux_output_embed
    # The aux head stays in the graph (DDP), with a zero gradient.
    assert aux is not None and aux.weight.grad is not None
    assert aux.weight.grad.abs().sum() == 0


def test_train_batch_grads(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """No gradient reaches the EMA encoder; the encoder and aux head get gradients."""
    _, batch = _batch(samples_without_missing_modalities)[:2]
    train_module, trainer = _build(train_module_config, model)
    train_module.train_batch((STUDENT_PS, batch))
    check_loss_is_a_reasonable_value(
        trainer._metrics[f"train/{train_module.total_loss_name}"]
    )
    assert model.ema_target_encoder is not None
    assert all(p.grad is None for p in model.ema_target_encoder.parameters())
    aux = model.decoder.to_aux_output_embed
    assert aux is not None and aux.weight.grad is not None
    # Every one of the 4 sub-token predictions is trained.
    dim = aux.out_features // 4
    for k in range(4):
        assert aux.weight.grad[k * dim : (k + 1) * dim].abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.encoder.blocks.parameters()
    )


def test_perfect_predictions_score_best(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,
    train_module_config: LatentMIMTrainModuleConfig,
) -> None:
    """Aux predictions equal to the teacher tokens (cell-major) beat shuffled ones."""
    batch = _batch(samples_without_missing_modalities)[1]
    train_module, _ = _build(train_module_config, model)
    model.eval()
    target = train_module.ema_target_forward(batch, TEACHER_PS)
    fields: dict[str, torch.Tensor] = {}
    shuffled: dict[str, torch.Tensor] = {}
    for name in EMA_MODALITIES:
        tokens = getattr(target, name)  # [B, 2H, 2W, T, S, D]
        b, h2, w2, t, s, d = tokens.shape
        cells = tokens.reshape(b, h2 // 2, 2, w2 // 2, 2, t, s, d)
        cells = cells.permute(0, 1, 3, 5, 6, 2, 4, 7).reshape(
            b, h2 // 2, w2 // 2, t, s, 4 * d
        )
        mask = torch.full((b, h2 // 2, w2 // 2, t, s), MaskValue.DECODER.value)
        mask_name = MaskedOlmoEarthSample.get_masked_modality_name(name)
        fields[name], fields[mask_name] = cells, mask
        # The sub-tokens of each cell in reversed order: a wrong layout.
        shuffled[name] = cells.reshape(*cells.shape[:-1], 4, d).flip(-2).flatten(-2)
        shuffled[mask_name] = mask
    select = train_module._select_modalities_fp32
    good = train_module.loss_fn(
        aux_to_fine_grid(TokensAndMasks(**fields), EMA_MODALITIES, 2, b),
        select(target, EMA_MODALITIES),
    )
    bad = train_module.loss_fn(
        aux_to_fine_grid(TokensAndMasks(**shuffled), EMA_MODALITIES, 2, b),
        select(target, EMA_MODALITIES),
    )
    assert good < bad
