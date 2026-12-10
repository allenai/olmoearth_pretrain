"""Tests for trained-in ALGM cell merging (``olmoearth_pretrain/nn/algm.py``).

* f = 0 is exactly the plain encoder (same weights);
* the cell plan, and the merge count floor(f * candidates) per sample;
* fully visible inputs keep the same token count in every sample (no padding), and the
  fast pass matches the masked path;
* masked / missing tokens never merge, and inputs the online encoder does not see do
  not change any visible output;
* gradients reach every block; an R4-style train step runs with cell masking.
"""

import pytest
import torch

from olmoearth_pretrain.nn.algm import AlgmConfig
from olmoearth_pretrain.nn.flexi_vit import AttentionPoolerConfig, EncoderConfig
from olmoearth_pretrain.train.masking import MaskValue

from .test_sandwich import (
    MODALITIES,
    PATCH_SIZE,
    SPATIAL_TIME,
    TOKENIZATION,
    B,
    _sample,
)


def _encoder(algm: bool = True, seed: int = 0, fraction: float | None = None):
    torch.manual_seed(seed)
    cfg = EncoderConfig(
        supported_modality_names=MODALITIES,
        embedding_size=32,
        num_heads=2,
        depth=6,
        mlp_ratio=2.0,
        max_patch_size=PATCH_SIZE,
        min_patch_size=PATCH_SIZE,
        max_sequence_length=12,
        drop_path=0.0,
        position_encoding="rope_3d_mixed",
        rope_mixed_base=10000.0,
        tokenization_config=TOKENIZATION,
        attention_pooler_config=AttentionPoolerConfig(pooler_dim=16, pooler_depth=1),
        algm_config=AlgmConfig() if algm else None,
    )
    enc = cfg.build()
    if algm and fraction is not None:
        enc.algm.fraction_override = fraction
    return enc


def _fwd(enc, s, **kw):
    return enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1, **kw)


def test_config_roundtrip() -> None:
    """Dict configs are coerced; the module has no parameters."""
    cfg = EncoderConfig(
        supported_modality_names=MODALITIES,
        algm_config={"merge_after_block": 1, "eval_fraction": 0.5},
    )
    assert isinstance(cfg.algm_config, AlgmConfig)
    enc = _encoder()
    assert sum(p.numel() for p in enc.algm.parameters()) == 0
    ref = _encoder(algm=False)
    assert enc.state_dict().keys() == ref.state_dict().keys()


@pytest.mark.parametrize("hw", [16, 20])
@pytest.mark.parametrize("train", [True, False])
def test_fraction_zero_equals_plain(hw: int, train: bool) -> None:
    """F = 0 merges nothing: identical to the plain encoder with the same weights."""
    enc = _encoder(fraction=0.0).train(train)
    ref = _encoder(algm=False).train(train)
    ref.load_state_dict(enc.state_dict())
    # eval mode with padding would differ: the plain path passes no attention mask there
    s = _sample(hw, t=3, seed=3, all_visible=not train)
    with torch.no_grad():
        a, b = _fwd(enc, s), _fwd(ref, s)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    for k in SPATIAL_TIME:
        torch.testing.assert_close(
            getattr(a["tokens_and_masks"], k), getattr(b["tokens_and_masks"], k)
        )


@pytest.mark.parametrize("hw", [16, 20])
def test_plan(hw: int) -> None:
    """Every spatial token is in exactly one cell; slot 0 always exists."""
    algm = _encoder().algm
    h = hw // PATCH_SIZE
    dims = {"sentinel2_l2a": (B, h, h, 3, 1, 32), "worldcover": (B, h, h, 1, 1, 32)}
    p = algm.plan(dims, torch.device("cpu"))
    n = p.num_tokens
    hc = (h + 1) // 2
    assert p.slot_src.shape == (hc * hc * 4, 4)
    assert (p.slot_src[:, 0] < n).all()
    present = p.slot_src[p.slot_src < n]
    assert torch.equal(present.sort().values, torch.arange(n))
    assert int(p.full.sum()) == (h // 2) ** 2 * 4
    g = torch.arange(p.slot_src.shape[0]).unsqueeze(1).expand_as(p.slot_src)
    ok = p.slot_src < n
    assert torch.equal(p.group_of[p.slot_src[ok]], g[ok])


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75, 0.9])
def test_select_count_and_uniform_tokens(fraction: float) -> None:
    """floor(f * candidates) cells merge; fully visible samples keep equal counts."""
    algm = _encoder().algm
    dims = {"sentinel2_l2a": (B, 5, 5, 3, 1, 32)}
    p = algm.plan(dims, torch.device("cpu"))
    tokens = torch.randn(B, p.num_tokens, 32)
    merged = algm.select(tokens, None, p, fraction)
    n_cand = int(p.full.sum())
    assert (merged.sum(1) == int(n_cand * fraction)).all()
    assert not merged[:, ~p.full].any()
    _, _, dropped = algm.merge(tokens, None, merged, p)
    keep = (~dropped).sum(1)
    assert (keep == keep[0]).all()
    assert int(keep[0]) == p.num_tokens - 3 * int(n_cand * fraction)


def test_select_prefers_similar_cells() -> None:
    """A cell of four identical tokens is merged before random cells."""
    algm = _encoder().algm
    dims = {"sentinel2_l2a": (1, 4, 4, 1, 1, 8)}
    p = algm.plan(dims, torch.device("cpu"))
    tokens = torch.randn(1, p.num_tokens, 8)
    cell = p.slot_src[2]
    tokens[0, cell] = torch.randn(8)
    merged = algm.select(tokens, None, p, 0.25)
    assert merged[0].tolist() == [False, False, True, False]


def test_masked_never_merge() -> None:
    """Cells with any invisible token are never candidates."""
    algm = _encoder().algm
    dims = {"sentinel2_l2a": (B, 4, 4, 2, 1, 8)}
    p = algm.plan(dims, torch.device("cpu"))
    tokens = torch.randn(B, p.num_tokens, 8)
    visible = torch.rand(B, p.num_tokens) > 0.3
    merged = algm.select(tokens, visible, p, 1.0)
    cell_vis = visible[:, p.slot_src].all(-1)
    assert torch.equal(merged, cell_vis)
    _, _, dropped = algm.merge(tokens, None, merged, p)
    assert not (dropped & ~visible).any()


@pytest.mark.parametrize("hw", [16, 20])
def test_fast_pass_matches_masked_path(hw: int) -> None:
    """Fully visible: the fast pass equals the removal path (same merges)."""
    enc = _encoder(fraction=0.75).eval()
    s = _sample(hw, t=2, all_visible=True)
    with torch.no_grad():
        a = _fwd(enc, s, fast_pass=True)
        enc.train()
        b = _fwd(enc, s)
    torch.testing.assert_close(
        a["location_tokens"], b["location_tokens"], atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("hw", [16, 20])
def test_merge_changes_output_and_unmerges(hw: int) -> None:
    """F > 0 changes the output; merged children share their cell's output token."""
    enc = _encoder(fraction=1.0).eval()
    ref = _encoder(algm=False).eval()
    ref.load_state_dict(enc.state_dict())
    s = _sample(hw, t=2, all_visible=True)
    with torch.no_grad():
        a = _fwd(enc, s, fast_pass=True)
        b = _fwd(ref, s, fast_pass=True)
    assert not torch.allclose(a["location_tokens"], b["location_tokens"])
    x = a["tokens_and_masks"].sentinel2_l2a  # [B, h, w, t, bs, D]
    h = (hw // PATCH_SIZE) // 2 * 2
    cells = x[:, :h, :h].unflatten(1, (h // 2, 2)).unflatten(3, (h // 2, 2))
    torch.testing.assert_close(cells, cells[:, :, :1, :, :1].expand_as(cells))


@pytest.mark.parametrize("hw", [16, 20])
def test_no_leakage(hw: int) -> None:
    """Inputs the online encoder does not see do not change any visible output."""
    enc = _encoder(fraction=0.9).train()
    s = _sample(hw, t=3, seed=1, cells=False)
    with torch.no_grad():
        base = _fwd(enc, s)
        changed = {}
        for name in SPATIAL_TIME:
            x = getattr(s, name).clone()
            hidden = getattr(s, f"{name}_mask") != MaskValue.ONLINE_ENCODER.value
            x[hidden.expand_as(x)] += 100.0
            changed[name] = x
        out = _fwd(enc, s._replace(**changed))
    torch.testing.assert_close(out["location_tokens"], base["location_tokens"])
    for name in SPATIAL_TIME:
        torch.testing.assert_close(
            getattr(out["tokens_and_masks"], name),
            getattr(base["tokens_and_masks"], name),
        )


def test_gradients_and_autocast() -> None:
    """Every block gets gradients (train draw of f); bf16 autocast runs."""
    enc = _encoder().train()
    s = _sample(16, t=3, seed=2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = _fwd(enc, s)
    out["location_tokens"].float().pow(2).mean().backward()
    for i, blk in enumerate(enc.blocks):
        g = sum(p.grad.abs().sum() for p in blk.parameters() if p.grad is not None)
        assert g > 0, f"block {i} got no gradient"
    enc.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _fwd(enc, _sample(16, t=2, all_visible=True), fast_pass=True)


def test_train_draw_range() -> None:
    """Training draws f from train_fraction_range; eval uses eval_fraction."""
    algm = _encoder().algm
    algm.train()
    fs = [algm.fraction() for _ in range(200)]
    assert 0.5 <= min(fs) and max(fs) <= 0.9 and max(fs) - min(fs) > 0.2
    algm.eval()
    assert algm.fraction() == 0.75
    algm.fraction_override = 0.6
    algm.train()
    assert algm.fraction() == 0.6


@pytest.mark.parametrize("hw", [16, 20])
def test_train_module_forward_pixel_targets(hw: int) -> None:
    """R4-style train step with ALGM (pixel targets, per-pixel location queries): finite loss and grads."""
    from unittest.mock import patch

    from olmo_core.optim.adamw import AdamWConfig

    from olmoearth_pretrain.data.constants import Modality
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
    model = LatentMIMConfig(
        encoder_config=EncoderConfig(
            supported_modality_names=MODALITIES,
            embedding_size=32,
            num_heads=2,
            depth=6,
            mlp_ratio=2.0,
            max_patch_size=PATCH_SIZE,
            min_patch_size=PATCH_SIZE,
            max_sequence_length=12,
            drop_path=0.1,
            position_encoding="rope_3d_mixed",
            rope_mixed_base=10000.0,
            tokenization_config=TOKENIZATION,
            attention_pooler_config=AttentionPoolerConfig(
                pooler_dim=16, pooler_depth=1
            ),
            algm_config=AlgmConfig(),
        ),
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
        masking_config=MaskingConfig(
            strategy_config={
                "type": "random_time_with_decode_cells",
                "only_decode_modalities": ["worldcover"],
            },
            tokenization_config=TOKENIZATION,
        ),
        token_exit_cfg={modality: 0 for modality in Modality.names()},
        ema_decay=(1.0, 1.0),
        transform_config=TransformConfig(transform_type="no_transform"),
        pixel_targets=True,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    loss, _latent, _decoded, _target, _metrics = train_module.model_forward(
        _sample(hw, t=3, seed=7),
        PATCH_SIZE,
        train_module.token_exit_cfg,
        location_query_patch_size=1,
    )
    assert torch.isfinite(loss)
    loss.backward()
    for i, blk in enumerate(model.encoder.blocks):
        g = sum(p.grad.abs().sum() for p in blk.parameters() if p.grad is not None)
        assert torch.isfinite(g) and g > 0, f"block {i} got no gradient"
