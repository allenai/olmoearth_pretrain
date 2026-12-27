"""Round 5 run SplusFeat: the sandwich encoder with the token-feature distillation."""

import copy

import torch

from olmoearth_pretrain.data.dataset import OlmoEarthSample
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.utils import unpack_encoder_output
from olmoearth_pretrain.train.token_feature_distill import token_feature_distill_loss
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig

from . import test_token_feature_distill as feat
from .test_r4_sandwich import _sandwich
from .test_token_feature_distill import (  # noqa: F401  (fixtures)
    teacher_dir,
    train_module_config,
)

torch.set_default_device("cpu")


def test_feature_distill_trains_sandwich_student(
    samples_without_missing_modalities: list[tuple[int, OlmoEarthSample]],
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
    set_random_seeds: None,
) -> None:
    """The sandwich student's fine tokens line up with the plain teacher's; the loss trains it."""
    model: LatentMIM = _sandwich(
        feat._model_config(feat.STUDENT_DIM, feat.TEACHER_DIM), None
    ).build()
    assert model.encoder.sandwich is not None
    patch_size, batch = feat._batch(samples_without_missing_modalities)
    train_module, _ = feat._build(train_module_config, model)
    assert train_module.feature_distill_teacher.sandwich is None
    # student and teacher tokens share the fine grid, modality by modality
    teacher_tokens = train_module.feature_distill_teacher_forward(batch, patch_size)
    latent, _, _ = unpack_encoder_output(model.encoder(batch, patch_size=patch_size))
    for m in feat.DISTILL_MODALITIES:
        t = getattr(teacher_tokens, m)
        s = getattr(latent, m)
        assert t.shape[:-1] == s.shape[:-1][: t.dim() - 1], (m, t.shape, s.shape)
    # the whole train-module step with the loss wired in
    torch.manual_seed(0)
    _, _, _, _, extra = train_module.model_forward(
        batch, patch_size, train_module.token_exit_cfg
    )
    assert torch.isfinite(extra["feature_distill_loss"])
    assert extra["feature_distill_loss"] > 0
    # the distillation loss alone reaches the sandwich blocks and the projector
    loss, _, _ = token_feature_distill_loss(
        latent, teacher_tokens, model.feature_distill_projector
    )
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    grads = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
    hit = [n for n, g in zip(params, grads) if g is not None and g.abs().sum() > 0]
    assert any("sandwich" in n for n in hit), hit
    assert any(n.startswith("encoder.blocks.1.") for n in hit), hit
    assert any(n.startswith("feature_distill_projector") for n in hit), hit


def test_feature_distill_off_leaves_sandwich_model_unchanged(
    train_module_config: LatentMIMTrainModuleConfig,  # noqa: F811
    set_random_seeds: None,
) -> None:
    """Without feature_distill_dim the sandwich model has no projector parameters."""
    config = _sandwich(feat._model_config(feat.STUDENT_DIM), None)
    model = config.build()
    assert not any("feature_distill" in n for n, _ in model.named_parameters())
    with_proj = copy.deepcopy(config)
    with_proj.feature_distill_dim = feat.TEACHER_DIM
    extra = set(with_proj.build().state_dict()) - set(model.state_dict())
    assert extra == {"feature_distill_projector.weight", "feature_distill_projector.bias"}
