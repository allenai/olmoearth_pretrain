"""highres / highres_nir in run C's recipe (scripts/official/v1_3/highres).

* ``gather_pixels`` turns a fixed-input (token_pixels) modality's cell into the drawn
  base pixel's block, resampled to a full token (a patch-size-1 token);
* run C's masking (uniform visible count, predicted visible remainder, decode cap that
  skips the maps) with the solo-visible option: highres alone visible;
* a train step of a small v1.3-shaped model with pixel targets and the truncated
  patch-discrimination loss at every patch size, highres missing in some samples;
* the hr_c script's own model and train module (ViT-Base) on CPU at patch sizes 2 and 8.
"""

import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from olmo_core.optim.adamw import AdamWConfig

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import OlmoEarthSample
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.pixel_targets import (
    gather_pixels,
    sample_pixel_offsets,
    spatial_token_grid,
)
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.loss import LossConfig
from olmoearth_pretrain.train.masking import (
    MaskedOlmoEarthSample,
    MaskingConfig,
    MaskValue,
)
from olmoearth_pretrain.train.train_module.latent_mim import (
    LatentMIMTrainModule,
    LatentMIMTrainModuleConfig,
)
from tests.integration.nn.test_naip_targets import _model_config

S2 = Modality.SENTINEL2_L2A.name
S1 = Modality.SENTINEL1.name
HR = Modality.HIGHRES.name
HR_NIR = Modality.HIGHRES_NIR.name
SRTM = Modality.SRTM.name
assert Modality.HIGHRES.token_pixels is not None
TP: int = Modality.HIGHRES.token_pixels
B, H, T = 4, 8, 3


def _tile(patch_size: int) -> int:
    """Tile side in base pixels: H, or 2 tokens when the patch size does not divide H."""
    return H if H % patch_size == 0 else 2 * patch_size


TOKENIZATION = TokenizationConfig(
    overrides={
        S2: ModalityTokenization(band_groups=[Modality.SENTINEL2_L2A.band_order]),
    }
)
ENCODED = [S2, S1, HR, HR_NIR, SRTM]
REPO = Path(__file__).resolve().parents[3]


def _batch(patch_size: int, seed: int = 7) -> OlmoEarthSample:
    """S2 + S1 + highres + highres_nir + srtm, normalized; highres at t=1 only.

    Sample 2 has no highres at all and sample 3 no NIR.
    """
    g = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    h = _tile(patch_size)
    size = h // patch_size * TP
    hr = torch.full((B, size, size, T, 3), float(MISSING_VALUE))
    hr[:, :, :, 1] = rand(B, size, size, 3)
    hr[2] = MISSING_VALUE
    nir = hr[..., :1].clone()
    nir[3] = MISSING_VALUE
    return OlmoEarthSample(
        sentinel2_l2a=rand(B, h, h, T, Modality.SENTINEL2_L2A.num_bands),
        sentinel1=rand(B, h, h, T, Modality.SENTINEL1.num_bands),
        highres=hr,
        highres_nir=nir,
        srtm=rand(B, h, h, 1, Modality.SRTM.num_bands),
        timestamps=torch.tensor(
            [[[1, 0, 2025], [15, 4, 2025], [1, 9, 2025]]], dtype=torch.long
        ).expand(B, -1, -1),
    )


def _run_c_masking(solo_visible_prob: float = 0.0) -> MaskingConfig:
    strategy = {
        "type": "random_time_with_decode",
        "encode_ratio": 0.5,
        "decode_ratio": 0.5,
        "random_ratio": 0.5,
        "only_decode_modalities": [SRTM],
        "num_visible": "uniform",
        "decode_visible_remainder": True,
        "max_decode_tokens": 40,
        "decode_cap_skips_decode_only": True,
    }
    if solo_visible_prob:
        strategy["solo_visible_prob"] = solo_visible_prob
        strategy["solo_visible_modalities"] = [HR, HR_NIR]
    return MaskingConfig(strategy_config=strategy, tokenization_config=TOKENIZATION)


@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 5, 6, 7, 8])
def test_gather_resamples_the_drawn_pixel_to_a_token(patch_size: int) -> None:
    """Cell (i, j) = the drawn base pixel's sub-square of the token, bilinear-sampled to TP x TP."""
    batch = _batch(patch_size)
    assert batch.highres is not None and batch.sentinel2_l2a is not None
    mask = torch.full(batch.highres.shape[:-1] + (1,), MaskValue.DECODER.value)
    sample = MaskedOlmoEarthSample(
        highres=batch.highres,
        highres_mask=mask,
        sentinel2_l2a=batch.sentinel2_l2a,
        sentinel2_l2a_mask=torch.zeros(
            batch.sentinel2_l2a.shape[:-1] + (1,), dtype=torch.long
        ),
        timestamps=batch.timestamps,
    )
    grid = spatial_token_grid(sample, patch_size)
    assert grid == (_tile(patch_size) // patch_size,) * 2
    offsets = sample_pixel_offsets(B, grid, patch_size, torch.device("cpu"))
    gathered = gather_pixels(sample, offsets, patch_size)
    hr, got = sample.highres, gathered.highres
    assert hr is not None and got is not None and gathered.highres_mask is not None
    assert got.shape == (B, grid[0] * TP, grid[1] * TP, T, 3)
    assert torch.equal(gathered.highres_mask, mask[:, : grid[0] * TP, : grid[1] * TP])

    def ref_axis(off: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bilinear (align_corners=False, border) source taps across the sub-square."""
        k = torch.arange(TP, dtype=torch.float64)
        x = ((off + (k + 0.5) / TP) / patch_size * TP - 0.5).clamp(0, TP - 1)
        x0 = x.floor().long()
        return x0, (x0 + 1).clamp(max=TP - 1), (x - x0).float()

    for b in (0, 2):
        for i in range(grid[0]):
            for j in range(grid[1]):
                token = hr[b, i * TP : (i + 1) * TP, j * TP : (j + 1) * TP]
                y0, y1, wy = ref_axis(int(offsets[b, i, j, 0]))
                x0, x1, wx = ref_axis(int(offsets[b, i, j, 1]))
                wy_, wx_ = wy.view(-1, 1, 1, 1), wx.view(1, -1, 1, 1)
                top = token[y0][:, x0] * (1 - wx_) + token[y0][:, x1] * wx_
                bot = token[y1][:, x0] * (1 - wx_) + token[y1][:, x1] * wx_
                want = top * (1 - wy_) + bot * wy_
                if (token == token.flatten()[0]).all():
                    want = token
                cell = got[b, i * TP : (i + 1) * TP, j * TP : (j + 1) * TP]
                assert torch.allclose(cell, want, atol=1e-4), (b, i, j)
    # Missing stays exactly missing.
    assert (got[2] == MISSING_VALUE).all()


def test_solo_visible_masks_everything_but_highres() -> None:
    """With probability 1, highres(+nir) are the only encoded band sets when present."""
    masking = _run_c_masking(solo_visible_prob=1.0).build()
    for num_visible in (1, 2, 4):
        masked = masking.apply_mask(_batch(2), 2, num_visible=num_visible)
        for b in range(B):
            encoded = {
                name
                for name in (S2, S1, HR, HR_NIR)
                if (
                    getattr(masked, f"{name}_mask")[b] == MaskValue.ONLINE_ENCODER.value
                ).any()
            }
            if b == 2:  # no highres: the usual split, never highres
                assert encoded and HR not in encoded
            elif num_visible == 1 or b == 3:
                assert encoded == {HR}
            else:
                assert encoded == {HR, HR_NIR}
            # The other band sets are hidden but predicted.
            for name in (S2, S1):
                if name not in encoded:
                    m = getattr(masked, f"{name}_mask")[b]
                    assert not (m == MaskValue.ONLINE_ENCODER.value).any()


def _small_train_module(model: LatentMIM) -> LatentMIMTrainModule:
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4),
        rank_microbatch_size=B,
        loss_config=LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
                "same_target_threshold": 0.999,
                "truncate_to_decoder": True,
            }
        ),
        masking_config=_run_c_masking(),
        token_exit_cfg={modality: 0 for modality in Modality.names()},
        ema_decay=(1.0, 1.0),
        pixel_targets=True,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        return config.build(model, device=torch.device("cpu"))


@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("solo", [0.0, 1.0])
def test_run_c_step_with_highres(patch_size: int, solo: float) -> None:
    """Pixel targets + truncated patch-disc + student + supervision head: finite, highres trained."""
    torch.manual_seed(patch_size)
    masked = (
        _run_c_masking(solo)
        .build()
        .apply_mask(_batch(patch_size), patch_size, num_visible=2)
    )
    model: LatentMIM = _model_config(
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
    ).build()
    train_module = _small_train_module(model)
    for location_query_patch_size in sorted({1, patch_size}):
        model.zero_grad()
        loss, _latent, decoded, target_output, _ = train_module.model_forward(
            masked,
            patch_size,
            train_module.token_exit_cfg,
            location_query_patch_size=location_query_patch_size,
        )
        assert torch.isfinite(loss)
        for name in (HR, HR_NIR):
            assert getattr(decoded, name).shape[1:3] == (
                _tile(patch_size) // patch_size,
                _tile(patch_size) // patch_size,
            )
            assert (
                getattr(target_output, name).shape[:-1]
                == getattr(decoded, name).shape[:-1]
            )
        loss.backward()
        grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        assert all(torch.isfinite(g).all() for g in grads.values())
        assert any("per_modality_embeddings.highres." in n for n in grads)


def _script_module(name: str) -> Any:
    sys.path.insert(0, str(REPO / "scripts/official/v1_3/highres"))
    return __import__(name)


@pytest.mark.parametrize("patch_size", [2, 8])
def test_hr_c_script_model_forward(patch_size: int) -> None:
    """The hr_c script's ViT-Base model + run C train module: one CPU forward/backward."""
    hr_c = _script_module("hr_c")
    common = hr_c.build_common_components(
        "scripts/official/v1_3/highres/hr_c.py", SubCmd.dry_run, "test", "local", []
    )
    assert HR in common.training_modalities and HR_NIR in common.training_modalities
    model: LatentMIM = hr_c.build_model_config(common).build()
    tm_config = hr_c.build_train_module_config(common)
    assert tm_config.pixel_targets
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    dl_config = hr_c.build_dataloader_config(common)
    assert dl_config.masking_config is not None
    masking = dl_config.masking_config.build()
    batch = _batch(patch_size)
    batch = OlmoEarthSample(
        **{k: v[:2] for k, v in batch.as_dict().items() if v is not None}
    )
    masked = masking.apply_mask(batch, patch_size, num_visible=2)
    loss, _latent, decoded, _target, _ = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert torch.isfinite(loss)
    assert decoded.highres is not None
    loss.backward()
    assert any(
        p.grad is not None
        for n, p in model.encoder.named_parameters()
        if "per_modality_embeddings.highres." in n
    )
