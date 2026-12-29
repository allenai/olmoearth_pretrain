"""hr_c_targets: hr_c_fine_distill + a global distillation term and no highres base target.

* the global term: pooled visible tokens of the window -> the teacher's CLS token, added
  with its weight, logged, and training its own head; off (no head) at weight 0;
* a zero modality weight drops that modality from the patch-discrimination loss and
  leaves the others unchanged;
* the hr_c_targets script's ViT-Base model + train module: one CPU step.
"""

from unittest.mock import patch

import pytest
import torch

from olmoearth_pretrain.datatypes import MaskValue, OlmoEarthSample
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn.highres_distillation import HighresDistillationHeadConfig
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.train.loss import ModalityPatchDiscriminationMaskedNegativesVec
from tests.integration.nn.test_highres_run_c import HR, _batch, _script_module
from tests.integration.nn.test_highres_run_c_distill import (
    SMALL_TEACHER,
    _masked,
    _small_model,
    _small_train_module,
)


@pytest.mark.parametrize("patch_size", [1, 4])
def test_global_term(patch_size: int) -> None:
    """Total = weights x (enc, dec, global) on top of the base; the global head learns."""
    masked = _masked(patch_size)
    model = _small_model(encoder_weight=2.0, decoder_weight=1.0, global_weight=0.5)
    head = model.highres_distillation_head
    assert head is not None and head.global_head is not None
    assert head.global_head.out_features == 384
    train_module = _small_train_module(model)
    model.zero_grad()
    torch.manual_seed(1)
    loss, *_rest, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg
    )
    assert metrics is not None and torch.isfinite(loss)
    glob = metrics["loss_terms/hr_distill_global"]
    assert 0.5 < glob < 1.5
    # Same seed with the global weight at 0: the totals differ by 0.5 x the raw term.
    head.global_weight = 0.0
    torch.manual_seed(1)
    loss0, *_rest, metrics0 = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg
    )
    head.global_weight = 0.5
    assert metrics0 is not None
    assert torch.allclose(metrics0["loss_terms/hr_distill_global"], glob)
    assert torch.allclose(loss.detach() - loss0.detach(), 0.5 * glob, atol=1e-4)
    loss.backward()
    grad = head.global_head.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and (grad != 0).any()


def test_global_off_by_default() -> None:
    """Weight 0: no head, no metric, the same total as before."""
    masked = _masked(4)
    model = _small_model()
    head = model.highres_distillation_head
    assert head is not None and head.global_head is None
    train_module = _small_train_module(model)
    *_rest, metrics = train_module.model_forward(masked, 4, train_module.token_exit_cfg)
    assert metrics is not None and "loss_terms/hr_distill_global" not in metrics


def test_global_target_is_the_teacher_cls() -> None:
    """The global target is the teacher's first (CLS) output token of the window."""
    from tests.integration.nn.test_highres_run_c_distill import _RecordingTeacher

    masked = _masked(2)
    model = _small_model(global_weight=1.0)
    head = model.highres_distillation_head
    assert head is not None
    out = model(masked, 2)
    teacher = _RecordingTeacher()
    targets = head.teacher_targets(masked, out[0], out[1], teacher)
    assert targets is not None and targets.cls is not None
    assert targets.cls.shape == (len(targets.samples), 3)
    # _RecordingTeacher's prefix token is all zeros.
    assert (targets.cls == 0).all()
    model_off = _small_model()
    head_off = model_off.highres_distillation_head
    assert head_off is not None
    targets_off = head_off.teacher_targets(masked, out[0], out[1], teacher)
    assert targets_off is not None and targets_off.cls is None


def test_zero_modality_weight_drops_only_that_modality() -> None:
    """Patch disc with {highres: 0} = the full loss minus highres's own term."""
    masked = _masked(4)
    model = _small_model()
    train_module = _small_train_module(model)
    _loss, _latent, decoded, target, _metrics = train_module.model_forward(
        masked, 4, train_module.token_exit_cfg
    )
    kwargs = dict(tau=0.1, same_target_threshold=0.999, truncate_to_decoder=True)
    full = ModalityPatchDiscriminationMaskedNegativesVec(**kwargs).compute(
        decoded, target
    )
    without = ModalityPatchDiscriminationMaskedNegativesVec(
        **kwargs, modality_weights={HR: 0.0}
    ).compute(decoded, target)
    mods = target.modalities
    preds, masks = decoded.flatten_tokens_and_masks_per_modality()
    targs = target.flatten_tokens_and_masks_per_modality()[0]
    i = mods.index(HR)
    assert (masks[i] == MaskValue.DECODER.value).any()
    hr_term = ModalityPatchDiscriminationMaskedNegativesVec(
        **kwargs
    )._compute_modality_loss_parallel(preds[i], masks[i], targs[i], HR)
    assert hr_term > 0
    assert torch.allclose(full - without, hr_term, atol=1e-5)


def test_hr_c_targets_script_model_forward() -> None:
    """The hr_c_targets script: C's model + heads, highres off the base loss; one CPU step."""
    patch_size = 2
    targets_mod = _script_module("hr_c_targets")
    fine_distill = _script_module("hr_c_fine_distill")
    script = "scripts/official/v1_3/highres/hr_c_targets.py"
    common = targets_mod.build_common_components(
        script, SubCmd.dry_run, "t", "local", []
    )
    model_config = targets_mod.build_model_config(common)
    head_config = model_config.highres_distillation_head_config
    assert (head_config.encoder_weight, head_config.decoder_weight) == (2.0, 1.0)
    assert head_config.global_weight == 1.0
    # Everything but the head is hr_c_fine_distill's.
    ref = fine_distill.build_model_config(common)
    model_config.highres_distillation_head_config = None
    ref.highres_distillation_head_config = None
    assert model_config.as_config_dict() == ref.as_config_dict()
    tm_config = targets_mod.build_train_module_config(common)
    ref_tm = fine_distill.build_train_module_config(common)
    assert tm_config.loss_config.loss_config["modality_weights"] == {HR: 0.0}
    assert "modality_weights" not in ref_tm.loss_config.loss_config
    tm_config.loss_config.loss_config.pop("modality_weights")
    assert tm_config.as_config_dict() == ref_tm.as_config_dict()
    tm_config = targets_mod.build_train_module_config(common)
    model_config.highres_distillation_head_config = HighresDistillationHeadConfig(
        **SMALL_TEACHER, encoder_weight=2.0, global_weight=1.0
    )
    model: LatentMIM = model_config.build()
    head = model.highres_distillation_head
    assert head is not None and head.global_head is not None
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    masking = targets_mod.build_dataloader_config(common).masking_config.build()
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
    for term in ("enc", "dec", "global"):
        assert metrics[f"loss_terms/hr_distill_{term}"] > 0
    loss.backward()
    assert (head.global_head.weight.grad != 0).any()
