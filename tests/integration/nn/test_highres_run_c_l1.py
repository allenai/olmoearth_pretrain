"""hr_c_l1: run C's highres recipe + the auxiliary L1 pixel reconstruction head.

* a train step of a small v1.3-shaped model with pixel targets, the truncated
  patch-discrimination loss, map supervision, the student and the pixel heads, at every
  patch size, highres missing in some samples;
* the hr_c_l1 script's own model and train module (ViT-Base) on CPU at patch sizes 2
  and 8.
"""

from unittest.mock import patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskValue, OlmoEarthSample
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.pixel_reconstruction_head import (
    PixelReconstructionHeadConfig,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModuleConfig
from tests.integration.nn.test_highres_run_c import (
    ENCODED,
    HR,
    HR_NIR,
    S1,
    S2,
    SRTM,
    TOKENIZATION,
    _batch,
    _run_c_masking,
    _script_module,
    _small_train_module,
)
from tests.integration.nn.test_naip_targets import _model_config

PIXEL_MODALITIES = [S2, S1, HR, HR_NIR]


def _small_model(weight: float = 1.0) -> LatentMIM:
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
    config.pixel_reconstruction_head_config = PixelReconstructionHeadConfig(
        modalities=PIXEL_MODALITIES, weight=weight
    )
    return config.build()


@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 5, 6, 7, 8])
def test_run_c_l1_step(patch_size: int) -> None:
    """Total = hr_c's loss + weight * L1; the heads, decoder and encoder get gradients."""
    # The mask is random; at large patch sizes (few tokens) a draw can leave highres with
    # no decode tokens, so take the first seed whose mask decodes both S2 and highres.
    for seed in range(20):
        torch.manual_seed(1000 * patch_size + seed)
        masked = (
            _run_c_masking()
            .build()
            .apply_mask(_batch(patch_size), patch_size, num_visible=2)
        )
        if all(
            (getattr(masked, f"{name}_mask") == MaskValue.DECODER.value).any()
            for name in (S2, HR)
        ):
            break
    else:
        raise AssertionError("no mask decoded both sentinel2_l2a and highres")
    weight = 0.25
    model = _small_model(weight)
    head = model.pixel_reconstruction_head
    assert head is not None
    # The TOKENIZATION override (one S2 band set) reaches the head.
    assert f"{S2}__0" in head.heads and f"{S2}__1" not in head.heads
    assert head.heads[f"{S2}__0"].out_features == Modality.SENTINEL2_L2A.num_bands
    assert head.heads[f"{HR}__0"].out_features == 3 * 16 * 16
    assert head.heads[f"{HR_NIR}__0"].out_features == 16 * 16
    train_module = _small_train_module(model)
    assert train_module.total_loss_name.endswith("+pixel_l1")
    model.zero_grad()
    loss, _latent, _decoded, _target, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics is not None and torch.isfinite(loss)
    base, l1 = metrics["loss_terms/base"], metrics["loss_terms/pixel_l1"]
    assert torch.isfinite(base) and l1 > 0
    scored = [name for name in PIXEL_MODALITIES if f"pixel_l1/{name}" in metrics]
    assert S2 in scored and HR in scored
    # Normalized inputs, untrained head: a finite positive L1 per modality.
    assert all(0 < metrics[f"pixel_l1/{name}"] < 20 for name in scored)
    loss.backward()
    for name in (f"{S2}__0", f"{HR}__0"):
        grad = head.heads[name].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and (grad != 0).any()
    assert any(
        p.grad is not None and (p.grad != 0).any() for p in model.decoder.parameters()
    )


def test_l1_weight_scales_only_the_l1_term() -> None:
    """Same seed, weights 0 and 1: the totals differ by exactly the unweighted L1."""
    patch_size = 4
    losses, l1s = [], []
    torch.manual_seed(0)
    masked = (
        _run_c_masking()
        .build()
        .apply_mask(_batch(patch_size), patch_size, num_visible=2)
    )
    model = _small_model()
    head = model.pixel_reconstruction_head
    assert head is not None
    train_module = _small_train_module(model)
    for weight in (0.0, 1.0):
        head.weight = weight
        torch.manual_seed(1)  # the same pixel draw
        loss, *_rest, metrics = train_module.model_forward(
            masked, patch_size, train_module.token_exit_cfg
        )
        assert metrics is not None
        losses.append(loss.detach())
        l1s.append(metrics["loss_terms/pixel_l1"])
    assert torch.allclose(l1s[0], l1s[1])
    assert torch.allclose(losses[1] - losses[0], l1s[1], atol=1e-4)


def test_pixel_head_requires_pixel_targets() -> None:
    """Without the pixel draw the decoder query is not on the scored pixel."""
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4),
        rank_microbatch_size=2,
        masking_config=_run_c_masking(),
        ema_decay=(1.0, 1.0),
        pixel_targets=False,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        with pytest.raises(ValueError, match="pixel_targets"):
            config.build(_small_model(), device=torch.device("cpu"))


@pytest.mark.parametrize("patch_size", [2, 8])
def test_hr_c_l1_script_model_forward(patch_size: int) -> None:
    """The hr_c_l1 script's ViT-Base model + run C train module: one CPU step."""
    hr_c_l1 = _script_module("hr_c_l1")
    hr_c = _script_module("hr_c")
    script = "scripts/official/v1_3/highres/hr_c_l1.py"
    common = hr_c_l1.build_common_components(script, SubCmd.dry_run, "t", "local", [])
    model_config = hr_c_l1.build_model_config(common)
    head_config = model_config.pixel_reconstruction_head_config
    assert head_config.weight == hr_c_l1.PIXEL_L1_WEIGHT
    assert set(head_config.modalities) == {
        S2,
        S1,
        Modality.LANDSAT.name,
        HR,
        HR_NIR,
    }
    # Everything but the head is hr_c's.
    model_config.pixel_reconstruction_head_config = None
    assert model_config.as_config_dict() == (
        hr_c.build_model_config(common).as_config_dict()
    )
    tm_config = hr_c_l1.build_train_module_config(common)
    assert tm_config.as_config_dict() == (
        hr_c.build_train_module_config(common).as_config_dict()
    )
    model_config.pixel_reconstruction_head_config = head_config
    model: LatentMIM = model_config.build()
    assert model.pixel_reconstruction_head is not None
    assert set(model.pixel_reconstruction_head.heads) == {
        f"{S2}__0",
        f"{S1}__0",
        f"{Modality.LANDSAT.name}__0",
        f"{HR}__0",
        f"{HR_NIR}__0",
    }
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    masking = hr_c_l1.build_dataloader_config(common).masking_config.build()
    batch = _batch(patch_size)
    batch = OlmoEarthSample(
        **{k: v[:2] for k, v in batch.as_dict().items() if v is not None}
    )
    # Highres is rarely decoded when the window is a single token: redraw until it is.
    for seed in range(100):
        torch.manual_seed(seed)
        masked = masking.apply_mask(batch, patch_size, num_visible=2)
        assert masked.highres_mask is not None
        if (masked.highres_mask == MaskValue.DECODER.value).any():
            break
    loss, _latent, _decoded, _target, metrics = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert metrics is not None and torch.isfinite(loss)
    assert metrics["loss_terms/pixel_l1"] > 0
    loss.backward()
    grad = model.pixel_reconstruction_head.heads[f"{HR}__0"].weight.grad
    assert grad is not None and (grad != 0).any()
