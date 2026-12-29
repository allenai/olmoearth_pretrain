"""hr_c_up2head16: 16 px highres tokens, teacher upsampled 2 x, 2 x 2 pixel-shuffle head.

* ``teacher_upsample = 2`` with 16 px tokens: k = 2 teacher patches per token side, the
  encoder head maps to 4 teacher features, a train step works at every patch size;
* the teacher sees the window upsampled 2 x and returns a map at 2 x the token grid;
* ``feature_map`` puts each token's 2 x 2 head outputs in place, in the same layout the
  encoder term is scored on;
* the hr_c_up2head16 script's own model, loader knobs and train module on CPU.
"""

from unittest.mock import patch

import pytest
import torch

from olmoearth_pretrain.datatypes import MaskValue, OlmoEarthSample
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn.highres_distillation import HighresDistillationHeadConfig
from tests.integration.nn.test_highres_run_c import (
    HR,
    TP,
    B,
    _batch,
    _script_module,
    _small_train_module,
)
from tests.integration.nn.test_highres_run_c_distill import (
    SMALL_TEACHER,
    _masked,
    _RecordingTeacher,
    _small_model,
)


def test_token_pixels_is_16() -> None:
    """This branch embeds every highres token from 16 x 16 pixels."""
    assert TP == 16


def test_teacher_upsample_validation() -> None:
    """16 px tokens on a 16 px teacher: any upsample >= 1 tiles whole patches; 0 does not."""
    HighresDistillationHeadConfig(teacher_upsample=1)
    HighresDistillationHeadConfig(teacher_upsample=2)
    with pytest.raises(ValueError):
        HighresDistillationHeadConfig(teacher_upsample=0)
    with pytest.raises(ValueError):
        HighresDistillationHeadConfig(teacher_upsample=2, teacher_patch_size=12)


@pytest.mark.parametrize("patch_size", [1, 2, 4, 8])
def test_up2_step(patch_size: int) -> None:
    """K = 2: the encoder head maps to 2 x 2 teacher features; finite loss and grads."""
    masked = _masked(patch_size)
    model = _small_model(teacher_upsample=2)
    head = model.highres_distillation_head
    assert head is not None
    assert head.teacher_upsample == 2 and head.patches_per_token == 2
    assert head.encoder_head.out_features == 4 * 384
    assert head.decoder_head.out_features == 384
    train_module = _small_train_module(model)
    model.zero_grad()
    loss, *_rest, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics is not None and torch.isfinite(loss)
    enc, dec = (
        metrics["loss_terms/hr_distill_enc"],
        metrics["loss_terms/hr_distill_dec"],
    )
    assert 0.5 < enc < 1.5 and 0.5 < dec < 1.5
    loss.backward()
    for layer in (head.encoder_head, head.decoder_head):
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and (grad != 0).any()


def test_up2_teacher_input_and_map() -> None:
    """The teacher sees the window at 2 x and returns a map at 2 x the token grid."""
    patch_size = 2
    masked = _masked(patch_size)
    model = _small_model(teacher_upsample=2, max_window_tokens=3)
    head = model.highres_distillation_head
    assert head is not None
    out = model(masked, patch_size)
    teacher = _RecordingTeacher()
    targets = head.teacher_targets(masked, out[0], out[1], teacher)
    assert targets is not None
    _i0, _j0, wh, ww = targets.window
    assert teacher.image.shape[-2:] == (wh * TP * 2, ww * TP * 2)
    assert targets.features.shape == (len(targets.samples), 2 * wh, 2 * ww, 3)


def test_feature_map_layout_matches_the_encoder_term() -> None:
    """feature_map[i * k + a, j * k + b] is head(token[i, j]) chunk (a, b).

    Scoring feature_map against the teacher map gives the encoder term.
    """
    torch.manual_seed(0)
    model = _small_model(teacher_upsample=2)
    head = model.highres_distillation_head
    assert head is not None
    k, d = 2, head.encoder_head.in_features
    tokens = torch.randn(3, 4, 5, d)
    fmap = head.feature_map(tokens)
    assert fmap.shape == (3, 4 * k, 5 * k, 384)
    raw = head.encoder_head(tokens).reshape(3, 4, 5, k, k, 384)
    for i, j, a, b in ((0, 0, 0, 1), (2, 3, 1, 0), (3, 4, 1, 1)):
        assert torch.allclose(fmap[:, i * k + a, j * k + b], raw[:, i, j, a, b])
    # The encoder term's target layout: features [n, wh*k, ww*k] -> [n, wh, ww, k*k].
    target = torch.randn(3, 4 * k, 5 * k, 384)
    per_token = target.reshape(3, 4, k, 5, k, 384).permute(0, 1, 3, 2, 4, 5)
    per_token = per_token.reshape(3, 4, 5, k * k, 384)
    pred = head.encoder_head(tokens).reshape(3, 4, 5, k * k, 384)
    want = torch.nn.functional.cosine_similarity(pred, per_token, dim=-1).mean()
    got = torch.nn.functional.cosine_similarity(fmap, target, dim=-1).mean()
    assert torch.allclose(want, got, atol=1e-6)


def test_hr_c_up2head16_script_model_forward() -> None:
    """The hr_c_up2head16 script: hr_c_fine_distill's model with the 2 x head.

    Same train module, fine factor always 1; one CPU step with a small random teacher.
    """
    patch_size = 2
    up2 = _script_module("hr_c_up2head16")
    fine_distill = _script_module("hr_c_fine_distill")
    script = "scripts/official/v1_3/highres/hr_c_up2head16.py"
    common = up2.build_common_components(script, SubCmd.dry_run, "t", "local", [])
    model_config = up2.build_model_config(common)
    head_config = model_config.highres_distillation_head_config
    assert head_config.teacher_upsample == 2
    assert head_config.max_window_tokens == 16
    assert head_config.teacher_checkpoint_path == fine_distill.TEACHER_CHECKPOINT
    tm_config = up2.build_train_module_config(common)
    assert tm_config.as_config_dict() == (
        fine_distill.build_train_module_config(common).as_config_dict()
    )
    dl_config = up2.build_dataloader_config(common)
    assert dl_config.fine_factor_choices == [1]
    assert dl_config.fine_factor_probs == [1.0]
    model_config.highres_distillation_head_config = HighresDistillationHeadConfig(
        **SMALL_TEACHER, teacher_upsample=2
    )
    model = model_config.build()
    head = model.highres_distillation_head
    assert head is not None and head.patches_per_token == 2
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    masking = dl_config.masking_config.build()
    batch = _batch(patch_size)
    batch = OlmoEarthSample(
        **{k: v[:2] for k, v in batch.as_dict().items() if v is not None}
    )
    assert B >= 2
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
