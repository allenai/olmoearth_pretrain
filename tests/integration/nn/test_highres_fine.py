"""Fine highres tokens (hr_c_fine): ``m x m`` highres tokens nested in each base token.

* the masking decides per base cell (all ``m x m`` tokens of a cell and timestep are
  visible together) and caps the visible / predicted highres tokens;
* a train step of a small v1.3-shaped model (pixel targets, truncated
  patch-discrimination loss, supervision, student) at every fine factor and several
  patch sizes;
* the token-size encoding separates fine factors and starts at zero;
* RoPE positions of fine tokens are their centres in base-token units;
* the hr_c_fine script's model, masking and train module (ViT-Base) on CPU.
"""

from unittest.mock import patch

import pytest
import torch

from olmoearth_pretrain.data.constants import MISSING_VALUE, Modality
from olmoearth_pretrain.datatypes import OlmoEarthSample
from olmoearth_pretrain.internal.experiment import SubCmd
from olmoearth_pretrain.nn.flexi_vit import (
    fixed_input_fine_factors,
    get_modalities_to_process,
)
from olmoearth_pretrain.nn.latent_mim import LatentMIM
from olmoearth_pretrain.nn.supervision_head import (
    SupervisionModalityConfig,
    SupervisionTaskType,
)
from olmoearth_pretrain.train.masking import MaskingConfig, MaskValue
from tests.integration.nn.test_highres_run_c import (
    ENCODED,
    HR,
    HR_NIR,
    S1,
    S2,
    SRTM,
    TOKENIZATION,
    TP,
    B,
    T,
    _script_module,
    _small_train_module,
    _tile,
)
from tests.integration.nn.test_naip_targets import _model_config


def _fine_batch(patch_size: int, fine: int, seed: int = 7) -> OlmoEarthSample:
    """Like run C's test batch, highres at ``fine`` tokens per base token and side."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    h = _tile(patch_size)
    size = h // patch_size * fine * TP
    hr = torch.full((B, size, size, T, 3), float(MISSING_VALUE))
    hr[:, :, :, 1] = rand(B, size, size, 3)
    hr[0, :, :, 2] = rand(size, size, 3)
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


def _fine_masking(
    max_visible: int | None = None, max_decode: int | None = None
) -> MaskingConfig:
    strategy = {
        "type": "random_time_with_decode",
        "encode_ratio": 0.5,
        "decode_ratio": 0.5,
        "random_ratio": 0.5,
        "only_decode_modalities": [SRTM],
        "num_visible": "uniform",
        "decode_visible_remainder": True,
        "max_decode_tokens": 200,
        "decode_cap_skips_decode_only": True,
        "max_visible_fixed_input_tokens": max_visible,
        "max_fixed_input_decode_tokens": max_decode,
    }
    return MaskingConfig(strategy_config=strategy, tokenization_config=TOKENIZATION)


def _token_mask(mask: torch.Tensor) -> torch.Tensor:
    """``[B, H, W, T, 1]`` pixel mask -> ``[B, h, w, T]`` per highres token."""
    return mask[:, ::TP, ::TP, :, 0]


@pytest.mark.parametrize("fine", [1, 2, 3, 4])
@pytest.mark.parametrize("patch_size", [1, 2, 4, 8])
def test_masking_is_per_base_cell_and_capped(patch_size: int, fine: int) -> None:
    """One decision per (base cell, timestep); visible and predicted highres capped."""
    max_visible, max_decode = 12 * fine * fine, 5 * fine * fine
    masking = _fine_masking(max_visible, max_decode).build()
    batch = _fine_batch(patch_size, fine)
    g = _tile(patch_size) // patch_size
    for num_visible in (1, 2, 4):
        torch.manual_seed(num_visible)
        masked = masking.apply_mask(batch, patch_size, num_visible=num_visible)
        for name in (HR, HR_NIR):
            mask = getattr(masked, f"{name}_mask")
            # Constant within every token; visibility constant within every base
            # cell (the decode caps drop single tokens).
            per_token = mask[..., 0].reshape(B, g * fine, TP, g * fine, TP, T)
            assert (per_token.amax(dim=(2, 4)) == per_token.amin(dim=(2, 4))).all()
            online = (mask[..., 0] == MaskValue.ONLINE_ENCODER.value).reshape(
                B, g, fine * TP, g, fine * TP, T
            )
            assert (online.amax(dim=(2, 4)) == online.amin(dim=(2, 4))).all()
            tokens = _token_mask(mask)
            assert tokens.shape == (B, g * fine, g * fine, T)
            data = getattr(batch, name)
            missing = (data == MISSING_VALUE).all(dim=-1)[:, ::TP, ::TP]
            assert ((tokens == MaskValue.MISSING.value) == missing).all()
            visible = (tokens == MaskValue.ONLINE_ENCODER.value).sum(dim=(1, 2, 3))
            assert (visible <= max_visible // num_visible).all()
        decode = sum(
            (
                _token_mask(getattr(masked, f"{name}_mask")) == MaskValue.DECODER.value
            ).sum(dim=(1, 2, 3))
            for name in (HR, HR_NIR)
        )
        assert (decode <= max_decode).all()


@pytest.mark.parametrize("fine", [1, 2, 3, 4])
@pytest.mark.parametrize("patch_size", [1, 2, 3, 4, 8])
def test_fine_step(patch_size: int, fine: int) -> None:
    """A full train-module forward/backward with fine highres tokens."""
    torch.manual_seed(patch_size * 10 + fine)
    batch = _fine_batch(patch_size, fine)
    masked = _fine_masking(64, 64).build().apply_mask(batch, patch_size, num_visible=2)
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
    g = _tile(patch_size) // patch_size
    for location_query_patch_size in sorted({1, patch_size}):
        model.zero_grad()
        loss, latent, decoded, target_output, _ = train_module.model_forward(
            masked,
            patch_size,
            train_module.token_exit_cfg,
            location_query_patch_size=location_query_patch_size,
        )
        assert torch.isfinite(loss)
        assert fixed_input_fine_factors(latent.as_dict()) == {HR: fine, HR_NIR: fine}
        for name in (HR, HR_NIR):
            assert getattr(decoded, name).shape[1:3] == (g * fine, g * fine)
            assert (
                getattr(target_output, name).shape[:-1]
                == getattr(decoded, name).shape[:-1]
            )
        for name in (S2, S1):
            assert getattr(decoded, name).shape[1:3] == (g, g)
        loss.backward()
        grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        assert all(torch.isfinite(x).all() for x in grads.values())
        assert any("per_modality_embeddings.highres." in n for n in grads)
        assert any("token_size_embed" in n for n in grads)


def test_token_size_encoding() -> None:
    """Zero at init; the features separate fine factors and match equal token sizes."""
    model: LatentMIM = _model_config(ENCODED, tokenization_config=TOKENIZATION).build()
    enc = model.encoder.composite_encodings
    assert (enc.token_size_embed.weight == 0).all()
    torch.nn.init.normal_(enc.token_size_embed.weight)
    device = torch.device("cpu")
    by_fine = [enc.token_size_encoding(4, 10.0, m, device) for m in (1, 2, 3, 4)]
    for a in range(4):
        for b in range(a + 1, 4):
            assert not torch.allclose(by_fine[a], by_fine[b])
    # 4 base pixels split in 2 = 2 base pixels unsplit.
    assert torch.allclose(by_fine[1], enc.token_size_encoding(2, 10.0, 1, device))
    # Half the input resolution at twice the split = the same ground size.
    assert torch.allclose(
        enc.token_size_encoding(1, 5.0, 1, device),
        enc.token_size_encoding(1, 10.0, 2, device),
    )


@pytest.mark.parametrize("fine", [2, 4])
@pytest.mark.parametrize("patch_size", [1, 4])
def test_hr_c_fine_script_model_forward(patch_size: int, fine: int) -> None:
    """The hr_c_fine script: knobs, fine-token positions and one CPU forward/backward."""
    hr_c_fine = _script_module("hr_c_fine")
    hc = hr_c_fine.hc
    hr_c = _script_module("hr_c")
    script = "scripts/official/v1_3/highres/hr_c_fine.py"
    common = hr_c_fine.build_common_components(script, SubCmd.dry_run, "t", "local", [])
    model_config = hr_c_fine.build_model_config(common)
    assert model_config.as_config_dict() == (
        hr_c.build_model_config(common).as_config_dict()
    )
    model: LatentMIM = model_config.build()
    tm_config = hr_c_fine.build_train_module_config(common)
    dl_config = hr_c_fine.build_dataloader_config(common)
    assert dl_config.fine_factor_choices == [1, 2, 3, 4]
    assert dl_config.fine_factor_probs == [0.2, 0.4, 0.2, 0.2]
    assert dl_config.max_fine_grid == 40
    for config in (tm_config, dl_config):
        strategy = config.masking_config.strategy_config
        assert strategy["max_visible_fixed_input_tokens"] == hc.MAX_VISIBLE_FINE_TOKENS
        assert strategy["max_fixed_input_decode_tokens"] == hc.MAX_FINE_DECODE_TOKENS
    tm_config.rank_microbatch_size = 2
    tm_config.compile_model = False
    tm_config.dp_config = None
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = tm_config.build(model, device=torch.device("cpu"))
    batch = _fine_batch(patch_size, fine)
    batch = OlmoEarthSample(
        **{k: v[:2] for k, v in batch.as_dict().items() if v is not None}
    )
    torch.manual_seed(0)
    masked = dl_config.masking_config.build().apply_mask(batch, patch_size, 2)
    loss, latent, decoded, _target, _ = train_module.model_forward(
        masked, patch_size, train_module.token_exit_cfg, location_query_patch_size=1
    )
    assert torch.isfinite(loss)
    g = _tile(patch_size) // patch_size
    assert latent.highres.shape[1:3] == decoded.highres.shape[1:3] == (g * fine,) * 2
    assert decoded.sentinel2_l2a.shape[1:3] == (g, g)
    loss.backward()
    grads = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any("per_modality_embeddings.highres." in n for n in grads)
    assert any("encoder.composite_encodings.token_size_embed" in n for n in grads)
    assert any("decoder.composite_encodings.token_size_embed" in n for n in grads)


def test_fine_rope_positions() -> None:
    """Fine tokens sit at their centres: the m x m tokens of a cell average its coordinate."""
    hr_c_fine = _script_module("hr_c_fine")
    script = "scripts/official/v1_3/highres/hr_c_fine.py"
    common = hr_c_fine.build_common_components(script, SubCmd.dry_run, "t", "local", [])
    model: LatentMIM = hr_c_fine.build_model_config(common).build()
    enc = model.encoder
    patch_size, fine, g, d = 4, 3, 2, 8
    tokens = {
        S2: torch.zeros(1, g, g, 1, 1, d),
        HR: torch.zeros(1, g * fine, g * fine, 1, 1, d),
    }
    masks = {f"{k}_mask": torch.zeros(v.shape[:-1]) for k, v in tokens.items()}
    timestamps = torch.tensor([[[1, 0, 2025]]])
    positions = enc.build_rope_positions(tokens, masks, patch_size, 10, timestamps)
    assert positions is not None
    n_s2 = g * g
    # Tokens are concatenated in get_modalities_to_process order (a set: hash-seed dependent).
    order = get_modalities_to_process(list(tokens), enc.supported_modality_names)
    start = 0 if order[0] == S2 else (g * fine) ** 2
    s2_pos = positions[0, start : start + n_s2, -2:].reshape(g, g, 2)
    hr_start = n_s2 if order[0] == S2 else 0
    hr_pos = positions[0, hr_start : hr_start + (g * fine) ** 2, -2:]
    hr_pos = hr_pos.reshape(g, fine, g, fine, 2)
    assert torch.allclose(hr_pos.mean(dim=(1, 3)), s2_pos, atol=1e-5)
    step = (s2_pos[1, 0, 0] - s2_pos[0, 0, 0]) / fine
    assert step > 0
    assert torch.allclose(hr_pos[0, 1, 0, 0, 0] - hr_pos[0, 0, 0, 0, 0], step)
    # The first fine token's centre is half a fine token inside the cell's edge.
    edge = s2_pos[0, 0, 0] - (s2_pos[1, 0, 0] - s2_pos[0, 0, 0]) / 2
    assert torch.allclose(hr_pos[0, 0, 0, 0, 0], edge + step / 2, atol=1e-5)
