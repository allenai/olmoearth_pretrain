"""Tests for encoder-side token grouping (``olmoearth_pretrain/nn/token_grouping.py``).

* merged sequence lengths: ``tstack`` ceil(T / k) tokens per (modality, cell),
  ``txattn`` min(T, k), ``modfuse`` one per (cell, timestep); one timestep gives one
  token in every temporal mode;
* the encoder output keeps its per-modality layout and the location-token grid;
* zero init: with one visible member per group, a grouping encoder matches the plain
  encoder with the same weights exactly (the merge layers start as identity / mean);
* no leakage: changing the raw values of inputs the online encoder does not see
  (decoder-masked or missing) leaves the location tokens unchanged, while changing a
  visible input changes them;
* gradients reach the merge layers.
"""

import math

import pytest
import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.nn.flexi_vit import AttentionPoolerConfig, EncoderConfig
from olmoearth_pretrain.nn.token_grouping import TokenGroupingConfig
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample, MaskValue

B, H, W = 2, 16, 16
PATCH_SIZE = 4
SPATIAL_TIME = [
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LANDSAT.name,
]
MODALITIES = SPATIAL_TIME + [Modality.WORLDCOVER.name]
TOKENIZATION = TokenizationConfig(
    overrides={
        "sentinel2_l2a": ModalityTokenization(
            band_groups=[list(Modality.SENTINEL2_L2A.band_order)]
        ),
        "landsat": ModalityTokenization(
            band_groups=[list(Modality.LANDSAT.band_order)]
        ),
    }
)
MODES = ["tstack", "txattn", "modfuse"]


def _sample(
    t: int, seed: int = 0, all_visible: bool = False, modalities=SPATIAL_TIME
) -> MaskedOlmoEarthSample:
    gen = torch.Generator().manual_seed(seed)
    h_p, w_p = H // PATCH_SIZE, W // PATCH_SIZE
    values = torch.tensor(
        [
            MaskValue.ONLINE_ENCODER.value,
            MaskValue.DECODER.value,
            MaskValue.MISSING.value,
        ]
    )
    fields: dict[str, torch.Tensor] = {}
    for name in modalities:
        if all_visible:
            token_mask = torch.zeros(B, h_p, w_p, t, 1, dtype=torch.long)
        else:
            token_mask = values[torch.randint(0, 3, (B, h_p, w_p, t, 1), generator=gen)]
            token_mask[:, 0, 0, 0] = MaskValue.ONLINE_ENCODER.value
        fields[name] = torch.randn(
            B, H, W, t, Modality.get(name).num_bands, generator=gen
        )
        fields[f"{name}_mask"] = token_mask.repeat_interleave(
            PATCH_SIZE, 1
        ).repeat_interleave(PATCH_SIZE, 2)
    fields["worldcover"] = torch.rand(B, H, W, 1, 1, generator=gen)
    fields["worldcover_mask"] = torch.full(
        (B, H, W, 1, 1), MaskValue.DECODER.value, dtype=torch.long
    )
    months = torch.arange(t) % 12
    ts = torch.stack(
        [torch.ones(t, dtype=torch.long), months, torch.full((t,), 2020)], dim=-1
    )
    fields["timestamps"] = ts.unsqueeze(0).expand(B, -1, -1)
    return MaskedOlmoEarthSample(**fields)


def _encoder(mode: str | None, seed: int = 0):
    torch.manual_seed(seed)
    cfg = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=32,
        num_heads=2,
        depth=2,
        mlp_ratio=2.0,
        max_patch_size=PATCH_SIZE,
        min_patch_size=PATCH_SIZE,
        max_sequence_length=12,
        drop_path=0.0,
        position_encoding="rope_3d_mixed",
        rope_mixed_base=10000.0,
        tokenization_config=TOKENIZATION,
        attention_pooler_config=AttentionPoolerConfig(pooler_dim=16, pooler_depth=1),
        token_grouping_config=(
            None
            if mode is None
            else TokenGroupingConfig(mode=mode, group_size=4, num_heads=2)
        ),
    )
    return cfg.build().eval()


def _merged_len(enc, sample) -> int:
    seen = {}
    grouper = enc.token_grouper

    def hook(_m, _inp, out):
        seen["n"] = out[0].shape[1]

    h = grouper.register_forward_hook(hook)
    with torch.no_grad():
        enc(sample, patch_size=PATCH_SIZE)
    h.remove()
    return seen["n"]


@pytest.mark.parametrize("t", [1, 3, 6])
@pytest.mark.parametrize("mode", MODES)
def test_merged_lengths(mode: str, t: int) -> None:
    """Merged sequence length per mode (worldcover passes through: 1 token per cell)."""
    enc = _encoder(mode)
    cells = (H // PATCH_SIZE) * (W // PATCH_SIZE)
    n = _merged_len(enc, _sample(t))
    if mode == "tstack":
        expect = cells * 3 * math.ceil(t / 4)
    elif mode == "txattn":
        expect = cells * 3 * min(t, 4)
    else:
        expect = cells * t
    assert n == expect + cells  # + worldcover pass-through
    if t == 1 and mode != "modfuse":
        assert n == cells * 3 + cells  # one timestep -> one token per (mod, cell)


@pytest.mark.parametrize("mode", MODES)
def test_output_layout(mode: str) -> None:
    """tokens_and_masks keeps its per-modality shapes; location tokens are unchanged."""
    sample = _sample(6)
    with torch.no_grad():
        out = _encoder(mode)(sample, patch_size=PATCH_SIZE)
        ref = _encoder(None)(sample, patch_size=PATCH_SIZE)
    for name in MODALITIES:
        assert (
            getattr(out["tokens_and_masks"], name).shape
            == getattr(ref["tokens_and_masks"], name).shape
        )
    assert out["location_tokens"].shape == ref["location_tokens"].shape
    assert torch.isfinite(out["location_tokens"]).all()


@pytest.mark.parametrize("mode", MODES)
def test_zero_init_matches_plain_encoder(mode: str) -> None:
    """One visible member per group: the grouping encoder equals the plain one."""
    if mode == "modfuse":
        sample = _sample(3, all_visible=True, modalities=[Modality.SENTINEL2_L2A.name])
    else:
        sample = _sample(1, all_visible=True)
    grouped = _encoder(mode)
    plain = _encoder(None)
    missing, unexpected = plain.load_state_dict(grouped.state_dict(), strict=False)
    assert not missing and all(k.startswith("token_grouper.") for k in unexpected)
    with torch.no_grad():
        a = grouped(sample, patch_size=PATCH_SIZE)["location_tokens"]
        b = plain(sample, patch_size=PATCH_SIZE)["location_tokens"]
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def _perturb(sample, select) -> MaskedOlmoEarthSample:
    d = sample.as_dict()
    for name in SPATIAL_TIME:
        x = d[name].clone()
        m = d[f"{name}_mask"][..., 0]  # [B, H, W, T]
        sel = select(m)
        x[sel] = x[sel] + 5.0
        d[name] = x
    return MaskedOlmoEarthSample(**d)


@pytest.mark.parametrize("mode", MODES)
def test_no_leakage(mode: str) -> None:
    """Hidden inputs do not reach the location tokens; visible ones do."""
    enc = _encoder(mode)
    # non-zero merge layers, so the test does not pass trivially through zero init
    with torch.no_grad():
        for p in enc.token_grouper.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    sample = _sample(6, seed=3)
    hidden = _perturb(sample, lambda m: m != MaskValue.ONLINE_ENCODER.value)
    shown = _perturb(sample, lambda m: m == MaskValue.ONLINE_ENCODER.value)
    with torch.no_grad():
        base = enc(sample, patch_size=PATCH_SIZE)["location_tokens"]
        a = enc(hidden, patch_size=PATCH_SIZE)["location_tokens"]
        b = enc(shown, patch_size=PATCH_SIZE)["location_tokens"]
    torch.testing.assert_close(a, base, rtol=0, atol=0)
    assert not torch.allclose(b, base)


@pytest.mark.parametrize("mode", MODES)
def test_grads_reach_merge_layers(mode: str) -> None:
    """A backward pass gives finite, non-zero gradients to the merge layers."""
    enc = _encoder(mode).train()
    out = enc(_sample(6, seed=5), patch_size=PATCH_SIZE)
    out["location_tokens"].square().mean().backward()
    grads = [p.grad for p in enc.token_grouper.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("mode", MODES)
def test_train_module_forward_pixel_targets(mode: str) -> None:
    """R4-style train step (pixel targets, per-pixel location queries): finite loss and grads.

    The projection-only target (token exit 0) skips the encoder's attention, so the
    targets stay per original token; the decoder reads the location tokens.
    """
    from unittest.mock import patch

    from olmo_core.optim.adamw import AdamWConfig

    from olmoearth_pretrain.data.transform import TransformConfig
    from olmoearth_pretrain.nn.flexi_vit import PredictorConfig
    from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
    from olmoearth_pretrain.train.loss import LossConfig
    from olmoearth_pretrain.train.masking import MaskingConfig
    from olmoearth_pretrain.train.train_module.latent_mim import (
        LatentMIMTrainModuleConfig,
    )

    torch.manual_seed(0)
    decoder_config = PredictorConfig(
        supported_modality_names=MODALITIES,
        encoder_embedding_size=32,
        decoder_embedding_size=16,
        num_heads=2,
        depth=1,
        mlp_ratio=2.0,
        max_sequence_length=12,
        drop_path=0.0,
        position_encoding="rope",
        tokenization_config=TOKENIZATION,
        use_attention_pooler=True,
        pooler_dim=16,
    )
    encoder_config = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=32,
        num_heads=2,
        depth=2,
        mlp_ratio=2.0,
        max_patch_size=PATCH_SIZE,
        min_patch_size=PATCH_SIZE,
        max_sequence_length=12,
        drop_path=0.0,
        position_encoding="rope_3d_mixed",
        rope_mixed_base=10000.0,
        tokenization_config=TOKENIZATION,
        attention_pooler_config=AttentionPoolerConfig(pooler_dim=16, pooler_depth=1),
        token_grouping_config=TokenGroupingConfig(mode=mode, group_size=4, num_heads=2),
    )
    model = LatentMIMConfig(
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        projection_only_target=True,
    ).build()
    config = LatentMIMTrainModuleConfig(
        optim_config=AdamWConfig(lr=1e-4),
        rank_microbatch_size=B,
        loss_config=LossConfig(
            loss_config={
                "type": "modality_patch_discrimination_masked_negatives_vec",
                "tau": 0.1,
                "same_target_threshold": 0.999,
            }
        ),
        masking_config=MaskingConfig(strategy_config={"type": "random"}),
        token_exit_cfg={modality: 0 for modality in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        pixel_targets=True,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    loss, _latent, _decoded, _target, _metrics = train_module.model_forward(
        _sample(6, seed=7),
        PATCH_SIZE,
        train_module.token_exit_cfg,
        location_query_patch_size=1,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.encoder.token_grouper.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
