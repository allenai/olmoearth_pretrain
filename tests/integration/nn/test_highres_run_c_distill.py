"""hr_c_distill: run C's highres recipe + distillation of a frozen image teacher.

* a train step of a small v1.3-shaped model with pixel targets and the two cosine
  terms (a small randomly initialized DINOv3 teacher) at every patch size, highres
  missing in some samples;
* the teacher sees the batch's own pixels in its input normalization, and only the
  cropped window when the grid is larger than it;
* the hr_c_distill script's own model and train module (ViT-Base) on CPU.
"""

from unittest.mock import patch

import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.data.normalize import Normalizer, Strategy
from olmoearth_pretrain.datatypes import MaskValue, OlmoEarthSample
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn.highres_distillation import HighresDistillationHeadConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from tests.integration.nn.test_highres_run_c import (
    ENCODED,
    HR,
    SRTM,
    TOKENIZATION,
    B,
    _batch,
    _run_c_masking,
    _script_module,
    _small_train_module,
)
from tests.integration.nn.test_naip_targets import _model_config

SMALL_TEACHER = dict(teacher_model_name="vit_small_patch16_dinov3", teacher_dim=384)


def _small_model(**head_kwargs: float) -> LatentMIM:
    config = _model_config(
        ENCODED,
        tokenization_config=TOKENIZATION,
        supervision={
            SRTM: SupervisionModalityConfig(
                task_type=SupervisionTaskType.REGRESSION,
                num_output_channels=Modality.SRTM.num_bands,
                regression_loss_type="l1",
            )
        },
        student_dims=[16, 8],
    )
    config.highres_distillation_head_config = HighresDistillationHeadConfig(
        **SMALL_TEACHER, **head_kwargs
    )
    return config.build()


def _masked(patch_size: int):
    """The first seeded mask with visible and predicted highres tokens."""
    for seed in range(40):
        torch.manual_seed(1000 * patch_size + seed)
        masked = (
            _run_c_masking()
            .build()
            .apply_mask(_batch(patch_size), patch_size, num_visible=2)
        )
        mask = getattr(masked, f"{HR}_mask")
        if (mask == MaskValue.DECODER.value).any() and (
            mask == MaskValue.ONLINE_ENCODER.value
        ).any():
            return masked
    raise AssertionError("no mask with visible and predicted highres tokens")


@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 5, 6, 7, 8])
def test_run_c_distill_step(patch_size: int) -> None:
    """Total = hr_c's loss + the weighted cosine terms; heads and model get gradients."""
    masked = _masked(patch_size)
    model = _small_model(encoder_weight=0.5, decoder_weight=0.25)
    head = model.highres_distillation_head
    assert head is not None and head.patches_per_token == 2
    assert head.encoder_head.out_features == 4 * 384
    assert head.decoder_head.out_features == 384
    train_module = _small_train_module(model)
    assert train_module.total_loss_name.endswith("+hr_distill")
    teacher = train_module.highres_teacher
    assert teacher is not None and not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    # The teacher is not part of the model.
    assert not any("teacher" in name for name in model.state_dict())
    assert not any("pixel_s" in name for name in model.state_dict())
    model.zero_grad()
    loss, _latent, _decoded, _target, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics is not None and torch.isfinite(loss)
    assert torch.isfinite(metrics["loss_terms/base"])
    enc, dec = (
        metrics["loss_terms/hr_distill_enc"],
        metrics["loss_terms/hr_distill_dec"],
    )
    # Untrained heads against a random teacher: cosine distance near 1.
    assert 0.5 < enc < 1.5 and 0.5 < dec < 1.5
    loss.backward()
    for layer in (head.encoder_head, head.decoder_head):
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and (grad != 0).any()
    assert all(p.grad is None for p in teacher.parameters())


def test_weights_scale_only_the_distillation_terms() -> None:
    """Same seed, weights (0, 0) / (1, 0) / (0, 1): totals differ by the raw terms."""
    patch_size = 4
    masked = _masked(patch_size)
    model = _small_model()
    head = model.highres_distillation_head
    assert head is not None
    train_module = _small_train_module(model)
    out = []
    for enc_w, dec_w in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
        head.encoder_weight, head.decoder_weight = enc_w, dec_w
        torch.manual_seed(1)  # the same pixel draw, timestep and window
        loss, *_rest, metrics = train_module.model_forward(
            masked, patch_size, train_module.token_exit_cfg
        )
        assert metrics is not None
        out.append((loss.detach(), metrics))
    (l0, _m0), (l1, m1), (l2, _m2) = out
    assert torch.allclose(l1 - l0, m1["loss_terms/hr_distill_enc"], atol=1e-4)
    assert torch.allclose(l2 - l0, m1["loss_terms/hr_distill_dec"], atol=1e-4)


class _RecordingTeacher(torch.nn.Module):
    """Returns per-patch mean color as features and keeps the image it was given."""

    num_prefix_tokens = 1

    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        self.image = image
        patches = torch.nn.functional.avg_pool2d(image, 16)  # [n, 3, h, w]
        tokens = patches.flatten(2).transpose(1, 2)
        return torch.cat([tokens[:, :1] * 0, tokens], dim=1)


@pytest.mark.parametrize("max_window_tokens", [10, 2])
def test_teacher_input(max_window_tokens: int) -> None:
    """The teacher gets (x / 255 - mean) / std of the chosen timestep's window."""
    patch_size = 2
    masked = _masked(patch_size)
    model = _small_model(max_window_tokens=max_window_tokens)
    head = model.highres_distillation_head
    assert head is not None
    out = model(masked, patch_size)
    latent, decoded = out[0], out[1]
    teacher = _RecordingTeacher()
    targets = head.teacher_targets(masked, latent, decoded, teacher)
    assert targets is not None
    i0, j0, wh, ww = targets.window
    grid = masked.highres.shape[1] // 32
    assert wh == ww == min(grid, max_window_tokens)
    # Sample 2 has no highres; the others have it at t=1 only.
    assert targets.samples.tolist() == [b for b in range(B) if b != 2]
    assert (targets.timesteps == 1).all()
    assert targets.features.shape == (B - 1, wh * 2, ww * 2, 3)
    lo, hi = Normalizer(Strategy.COMPUTED).min_max(Modality.HIGHRES)
    raw = masked.highres[
        targets.samples, i0 * 32 : (i0 + wh) * 32, j0 * 32 : (j0 + ww) * 32, 1
    ]
    assert (raw != MISSING_VALUE).all()
    raw = raw * torch.tensor(hi - lo, dtype=torch.float32) + torch.tensor(
        lo, dtype=torch.float32
    )
    expected = (raw / 255 - torch.tensor(head.config.teacher_mean)) / torch.tensor(
        head.config.teacher_std
    )
    assert torch.allclose(teacher.image, expected.permute(0, 3, 1, 2), atol=1e-4)
    # Patch (0, 0) of the feature map is the mean of the window's top-left 16 x 16.
    assert torch.allclose(
        targets.features[:, 0, 0], expected[:, :16, :16].mean(dim=(1, 2)), atol=1e-4
    )


def test_no_highres_gives_zero_terms_with_gradients() -> None:
    """A batch without highres: both terms are 0 and the heads still get (zero) grads."""
    patch_size = 4
    batch = _batch(patch_size)
    hr = torch.full_like(batch.highres, float(MISSING_VALUE))
    batch = OlmoEarthSample(**{**batch.as_dict(), HR: hr, "highres_nir": hr[..., :1]})
    torch.manual_seed(0)
    masked = _run_c_masking().build().apply_mask(batch, patch_size, num_visible=2)
    model = _small_model()
    head = model.highres_distillation_head
    assert head is not None
    train_module = _small_train_module(model)
    loss, *_rest, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg
    )
    assert metrics is not None
    assert metrics["loss_terms/hr_distill_enc"] == 0
    assert metrics["loss_terms/hr_distill_dec"] == 0
    loss.backward()
    assert head.encoder_head.weight.grad is not None
    assert (head.encoder_head.weight.grad == 0).all()


def test_hr_c_distill_script_model_forward() -> None:
    """The hr_c_distill script's ViT-Base model + run C train module: one CPU step."""
    patch_size = 2
    hr_c_distill = _script_module("hr_c_distill")
    hr_c = _script_module("hr_c")
    script = "scripts/official/v1_3/highres/hr_c_distill.py"
    common = hr_c_distill.build_common_components(
        script, SubCmd.dry_run, "t", "local", []
    )
    model_config = hr_c_distill.build_model_config(common)
    head_config = model_config.highres_distillation_head_config
    assert head_config.teacher_model_name == "vit_large_patch16_dinov3"
    assert head_config.teacher_checkpoint_path == hr_c_distill.TEACHER_CHECKPOINT
    # Everything but the head is hr_c's.
    model_config.highres_distillation_head_config = None
    assert model_config.as_config_dict() == (
        hr_c.build_model_config(common).as_config_dict()
    )
    tm_config = hr_c_distill.build_train_module_config(common)
    assert tm_config.as_config_dict() == (
        hr_c.build_train_module_config(common).as_config_dict()
    )
    # A small random teacher: no checkpoint read in tests.
    model_config.highres_distillation_head_config = HighresDistillationHeadConfig(
        **SMALL_TEACHER
    )
    model: LatentMIM = model_config.build()
    head = model.highres_distillation_head
    assert head is not None
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    masking = hr_c_distill.build_dataloader_config(common).masking_config.build()
    batch = _batch(patch_size)
    batch = OlmoEarthSample(
        **{k: v[:2] for k, v in batch.as_dict().items() if v is not None}
    )
    for seed in range(20):
        torch.manual_seed(seed)
        masked = masking.apply_mask(batch, patch_size, num_visible=2)
        mask = getattr(masked, f"{HR}_mask")
        if (mask == MaskValue.DECODER.value).any() and (
            mask == MaskValue.ONLINE_ENCODER.value
        ).any():
            break
    loss, _latent, _decoded, _target, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics is not None and torch.isfinite(loss)
    assert metrics["loss_terms/hr_distill_enc"] > 0
    assert metrics["loss_terms/hr_distill_dec"] > 0
    loss.backward()
    assert (head.encoder_head.weight.grad != 0).any()
    assert (head.decoder_head.weight.grad != 0).any()
