"""Token-feature distillation from a teacher at a finer patch size (round 5 XscaleFeat).

The teacher runs at ``feature_distill_teacher_patch_size`` and its ``r x r`` tokens per
student cell are average-pooled onto the student's grid; also checks that it runs
together with the cross-scale EMA target (both features slice the batch).
"""

import copy
from pathlib import Path

import pytest
import torch

from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.datatypes import MaskValue, TokensAndMasks
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.utils import unpack_encoder_output
from olmoearth_pretrain.train.token_feature_distill import (
    first_samples,
    pool_to_coarse_grid,
)
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModuleConfig,
)

from . import test_latent_mim_ema_target as ema_tests
from .test_latent_mim_ema_target import (
    train_module_config as _ema_train_module_config,  # noqa: F401  (fixture)
)
from .helper import check_loss_is_a_reasonable_value
from .test_token_feature_distill import (  # noqa: F401  (fixtures)
    DISTILL_MODALITIES,
    TEACHER_DIM,
    _batch,
    _build,
    _model_config,
    model,
    teacher_dir,
    train_module_config,
)

torch.set_default_device("cpu")

# The fixture samples are 8 x 8 px: a 2 x 2 student grid, a 4 x 4 teacher grid.
STUDENT_PS = 4
TEACHER_PS = 2
VISIBLE = MaskValue.ONLINE_ENCODER.value


def test_pool_to_coarse_grid_means_and_masks() -> None:
    """Each pooled token is its block's mean; visible only if the whole block is."""
    name = "sentinel2_l2a"
    b, h, w, t, s, d, r = 2, 2, 3, 2, 1, 5, 2
    fine = torch.randn(b, h * r, w * r, t, s, d)
    mask = torch.full((b, h * r, w * r, t, s), VISIBLE, dtype=torch.int64)
    mask[1, 3, 4, 0, 0] = MaskValue.MISSING.value  # in cell (1, 2) of sample 1
    pooled = pool_to_coarse_grid(
        TokensAndMasks(**{name: fine, f"{name}_mask": mask}), r
    )
    tokens, pooled_mask = getattr(pooled, name), getattr(pooled, f"{name}_mask")
    assert tokens.shape == (b, h, w, t, s, d)
    assert pooled_mask.shape == (b, h, w, t, s) and pooled_mask.dtype == mask.dtype
    for i in range(h):
        for j in range(w):
            block = fine[:, i * r : (i + 1) * r, j * r : (j + 1) * r]
            assert torch.allclose(tokens[:, i, j], block.mean(dim=(1, 2)), atol=1e-6)
    expected = torch.full_like(pooled_mask, VISIBLE)
    expected[1, 1, 2, 0, 0] = MaskValue.MISSING.value
    assert torch.equal(pooled_mask, expected)
    with pytest.raises(ValueError, match="divisible"):
        pool_to_coarse_grid(TokensAndMasks(**{name: fine, f"{name}_mask": mask}), 4)


def test_finer_teacher_is_pooled_onto_the_student_grid(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,  # noqa: F811
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
) -> None:
    """Teacher tokens = pool(teacher at the finer patch size), on the student's grid."""
    batch = _batch(samples_without_missing_modalities)[1]
    config = copy.deepcopy(train_module_config)
    config.feature_distill_teacher_patch_size = TEACHER_PS
    train_module, _ = _build(config, model)
    tokens = train_module.feature_distill_teacher_forward(batch, STUDENT_PS)
    assert tokens is not None
    teacher = train_module.feature_distill_teacher
    assert teacher is not None
    unmasked = first_samples(batch.unmask(), DISTILL_MODALITIES, batch.batch_size)
    with torch.no_grad():
        fine, _, _ = unpack_encoder_output(teacher(unmasked, patch_size=TEACHER_PS))
    ref = pool_to_coarse_grid(fine, STUDENT_PS // TEACHER_PS)
    latent, _, _ = unpack_encoder_output(model.encoder(batch, patch_size=STUDENT_PS))
    for name in DISTILL_MODALITIES:
        got = getattr(tokens, name)
        assert got.shape[:-1] == getattr(latent, name).shape[:-1]
        assert got.shape[-1] == TEACHER_DIM
        assert torch.allclose(got, getattr(ref, name), atol=1e-5)
        assert (getattr(tokens, f"{name}_mask") == VISIBLE).all()
    # The finer teacher is not the same as the teacher at the student's patch size.
    same, _, _ = unpack_encoder_output(teacher(unmasked, patch_size=STUDENT_PS))
    assert not torch.allclose(
        getattr(tokens, DISTILL_MODALITIES[0]), getattr(same, DISTILL_MODALITIES[0])
    )


def test_finer_teacher_trains_the_projector(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,  # noqa: F811
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
) -> None:
    """The pooled-teacher loss is finite and back-propagates into the projector."""
    batch = _batch(samples_without_missing_modalities)[1]
    config = copy.deepcopy(train_module_config)
    config.feature_distill_teacher_patch_size = TEACHER_PS
    train_module, _ = _build(config, model)
    loss, _, _, _, extra = train_module.model_forward(
        batch, STUDENT_PS, train_module.token_exit_cfg
    )
    check_loss_is_a_reasonable_value(extra["feature_distill_loss"])
    assert extra["feature_distill_samples"] == batch.batch_size
    loss.backward()
    projector = model.feature_distill_projector
    assert projector is not None and projector.weight.grad is not None
    assert projector.weight.grad.abs().sum() > 0
    teacher = train_module.feature_distill_teacher
    assert teacher is not None
    assert all(p.grad is None for p in teacher.parameters())


def test_microbatch_skipped_unless_teacher_patch_size_divides_the_students(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    model: LatentMIM,  # noqa: F811
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
) -> None:
    """No distillation loss when the teacher's patch size does not divide the batch's.

    E.g. the trainer's dry-run batch at patch size 1; a patch size < 1 is an error.
    """
    batch = _batch(samples_without_missing_modalities)[1]
    config = copy.deepcopy(train_module_config)
    config.feature_distill_teacher_patch_size = TEACHER_PS
    train_module, _ = _build(copy.deepcopy(config), model)
    assert train_module.feature_distill_teacher_forward(batch, 3) is None
    assert train_module.feature_distill_teacher_forward(batch, 1) is None
    loss, _, _, _, extra = train_module.model_forward(
        batch, 1, train_module.token_exit_cfg
    )
    check_loss_is_a_reasonable_value(loss)
    assert "feature_distill_loss" not in (extra or {})
    config.feature_distill_teacher_patch_size = 0
    with pytest.raises(ValueError, match=">= 1"):
        _build(config, model)


def test_together_with_the_cross_scale_ema_target(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    teacher_dir: Path,  # noqa: F811
    _ema_train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
) -> None:
    """XscaleFeat: cross-scale EMA target and pooled feature distillation in one step."""
    torch.manual_seed(0)
    model_config = ema_tests._model_config()
    model_config.decoder_config.aux_output_factor = 4
    model_config.feature_distill_dim = TEACHER_DIM
    xmodel = model_config.build()
    config = copy.deepcopy(_ema_train_module_config)
    config.ema_target_patch_size = TEACHER_PS
    config.feature_distill_teacher_checkpoint = str(teacher_dir)
    config.feature_distill_modalities = DISTILL_MODALITIES
    config.feature_distill_teacher_patch_size = TEACHER_PS
    batch = _batch(samples_without_missing_modalities)[1]
    for weight in (0.0, 1.0):
        config.feature_distill_loss_weight = weight
        train_module, _ = ema_tests._build(
            copy.deepcopy(config), copy.deepcopy(xmodel)
        )
        torch.manual_seed(1)
        loss, _, _, _, extra = train_module.model_forward(
            batch, STUDENT_PS, train_module.token_exit_cfg
        )
        check_loss_is_a_reasonable_value(extra["ema_target_loss"])
        check_loss_is_a_reasonable_value(extra["feature_distill_loss"])
        assert extra["ema_target_loss"] > 0 and extra["feature_distill_loss"] > 0
        if weight == 0.0:
            base = loss.detach()
        else:
            assert torch.allclose(
                loss.detach(), base + extra["feature_distill_loss"], atol=1e-5
            )
