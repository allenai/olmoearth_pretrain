"""Tests for trained-in temporal merging (``olmoearth_pretrain/nn/tmerge.py``).

* f = 0 is exactly the plain encoder (same weights);
* the line/edge plan (same cell, modality and band set; adjacent timesteps only);
* the merge count min(floor(f * visible tokens), candidate edges) per sample, and equal
  token counts for fully visible samples;
* runs merge into their mean, with the members' mean position (time);
* the most similar edge merges first; masked / missing tokens never merge;
* the fast pass matches the masked path; members share their run's output;
* inputs the online encoder does not see do not change any visible output;
* gradients reach every block; an R4-style train step runs with pixel targets.
"""

import pytest
import torch

from olmoearth_pretrain.nn.flexi_vit import AttentionPoolerConfig, EncoderConfig
from olmoearth_pretrain.nn.tmerge import TmergeConfig
from olmoearth_pretrain.train.masking import MaskValue

from .test_sandwich import (
    MODALITIES,
    PATCH_SIZE,
    SPATIAL_TIME,
    TOKENIZATION,
    B,
    _sample,
)


def _encoder(tmerge: bool = True, seed: int = 0, fraction: float | None = None):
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
        tmerge_config=TmergeConfig() if tmerge else None,
    )
    enc = cfg.build()
    if tmerge and fraction is not None:
        enc.tmerge.fraction_override = fraction
    return enc


def _fwd(enc, s, **kw):
    return enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1, **kw)


def test_config_roundtrip() -> None:
    """Dict configs are coerced; the module has no parameters."""
    cfg = EncoderConfig(
        supported_modality_names=MODALITIES,
        tmerge_config={"merge_after_block": 1, "eval_fraction": 0.3},
    )
    assert isinstance(cfg.tmerge_config, TmergeConfig)
    enc = _encoder()
    assert sum(p.numel() for p in enc.tmerge.parameters()) == 0
    ref = _encoder(tmerge=False)
    assert enc.state_dict().keys() == ref.state_dict().keys()


@pytest.mark.parametrize("hw", [16, 20])
@pytest.mark.parametrize("train", [True, False])
def test_fraction_zero_equals_plain(hw: int, train: bool) -> None:
    """F = 0 merges nothing: identical to the plain encoder with the same weights."""
    enc = _encoder(fraction=0.0).train(train)
    ref = _encoder(tmerge=False).train(train)
    ref.load_state_dict(enc.state_dict())
    s = _sample(hw, t=3, seed=3, all_visible=not train, cells=False)
    with torch.no_grad():
        a, b = _fwd(enc, s), _fwd(ref, s)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    for k in SPATIAL_TIME:
        torch.testing.assert_close(
            getattr(a["tokens_and_masks"], k), getattr(b["tokens_and_masks"], k)
        )


def test_plan() -> None:
    """Lines: one (cell, modality, band set) across time; every timed token once."""
    tm = _encoder().tmerge
    h = 3
    dims = {
        "sentinel2_l2a": (B, h, h, 4, 1, 32),
        "sentinel1": (B, h, h, 2, 1, 32),
        "worldcover": (B, h, h, 1, 1, 32),
    }
    p = tm.plan(dims, torch.device("cpu"))
    n = p.num_tokens
    assert n == h * h * (4 + 2 + 1)
    assert p.line_src.shape == (h * h * 3, 4)
    present = p.line_src[p.line_src < n]
    assert torch.equal(present.sort().values, torch.arange(n))
    # S2 tokens are [h, w, t, bs] row-major: the same cell at t and t + 1 is 1 apart
    s2 = p.line_src[: h * h]
    assert torch.equal(s2[:, 1:] - s2[:, :-1], torch.ones(h * h, 3, dtype=torch.long))
    s1 = p.line_src[h * h : 2 * h * h]
    assert (s1[:, 2:] == n).all() and (s1[:, :2] >= h * h * 4).all()
    assert int(p.edge_ok.sum()) == h * h * 3 + h * h * 1
    wc = p.line_src[2 * h * h :]
    assert (wc[:, 1:] == n).all()


@pytest.mark.parametrize("fraction", [0.1, 0.3, 0.5, 0.6, 0.9])
def test_select_count_and_uniform_tokens(fraction: float) -> None:
    """min(floor(f * N), edges) edges merge; fully visible samples keep equal counts."""
    tm = _encoder().tmerge
    dims = {"sentinel2_l2a": (B, 5, 5, 6, 1, 32), "worldcover": (B, 5, 5, 1, 1, 32)}
    p = tm.plan(dims, torch.device("cpu"))
    tokens = torch.randn(B, p.num_tokens, 32)
    merged = tm.select(tokens, None, p, fraction)
    k = min(int(p.num_tokens * fraction), int(p.edge_ok.sum()))
    assert (merged.flatten(1).sum(1) == k).all()
    assert not merged[:, ~p.edge_ok].any()
    _, _, dropped, _ = tm.merge(tokens, None, merged, p)
    keep = (~dropped).sum(1)
    assert (keep == p.num_tokens - k).all()


def test_runs_merge_to_mean() -> None:
    """A run of 3 timesteps becomes their mean, at the mean position (time)."""
    tm = _encoder().tmerge
    dims = {"sentinel2_l2a": (1, 1, 1, 5, 1, 4)}
    p = tm.plan(dims, torch.device("cpu"))
    tokens = torch.randn(1, 5, 4)
    positions = torch.stack(
        [torch.tensor([0.0, 1.0, 3.0, 4.0, 9.0]), torch.zeros(5), torch.zeros(5)], -1
    ).unsqueeze(0)
    merged = torch.tensor([[[False, True, True, False]]])  # runs {0}, {1, 2, 3}, {4}
    out, pos, dropped, root_of = tm.merge(tokens, positions, merged, p)
    assert dropped[0].tolist() == [False, False, True, True, False]
    assert root_of[0].tolist() == [0, 1, 1, 1, 4]
    torch.testing.assert_close(out[0, 1], tokens[0, 1:4].mean(0))
    torch.testing.assert_close(out[0, [0, 4]], tokens[0, [0, 4]])
    torch.testing.assert_close(pos[0, 1], torch.tensor([8.0 / 3, 0.0, 0.0]))
    back = tm.unmerge(out, dropped, root_of)
    torch.testing.assert_close(back[0, 2], out[0, 1])
    torch.testing.assert_close(back[0, 3], out[0, 1])


def test_select_prefers_similar_edges() -> None:
    """The edge between two identical tokens is merged before random edges."""
    tm = _encoder().tmerge
    dims = {"sentinel2_l2a": (1, 2, 2, 3, 1, 8)}
    p = tm.plan(dims, torch.device("cpu"))
    tokens = torch.randn(1, p.num_tokens, 8)
    a, b = p.line_src[2, 1], p.line_src[2, 2]
    tokens[0, b] = tokens[0, a] * 2.0
    merged = tm.select(tokens, None, p, 1.0 / p.num_tokens)
    assert merged.sum() == 1 and merged[0, 2, 1]


def test_masked_never_merge() -> None:
    """Edges with an invisible end are never candidates; at f = 1 all others merge."""
    tm = _encoder().tmerge
    dims = {"sentinel2_l2a": (B, 4, 4, 5, 1, 8)}
    p = tm.plan(dims, torch.device("cpu"))
    tokens = torch.randn(B, p.num_tokens, 8)
    visible = torch.rand(B, p.num_tokens) > 0.3
    merged = tm.select(tokens, visible, p, 1.0)
    vl = visible[:, p.line_src]
    assert torch.equal(merged, vl[:, :, :-1] & vl[:, :, 1:])
    _, _, dropped, _ = tm.merge(tokens, None, merged, p)
    assert not (dropped & ~visible).any()


@pytest.mark.parametrize("hw", [16, 20])
def test_fast_pass_matches_masked_path(hw: int) -> None:
    """Fully visible: the fast pass equals the removal path (same merges)."""
    enc = _encoder(fraction=0.5).eval()
    s = _sample(hw, t=4, all_visible=True)
    with torch.no_grad():
        a = _fwd(enc, s, fast_pass=True)
        enc.train()
        b = _fwd(enc, s)
    torch.testing.assert_close(
        a["location_tokens"], b["location_tokens"], atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("hw", [16, 20])
def test_merge_changes_output_and_unmerges(hw: int) -> None:
    """F > 0 changes the output; with every edge merged, outputs are constant in time."""
    enc = _encoder(fraction=1.0).eval()
    ref = _encoder(tmerge=False).eval()
    ref.load_state_dict(enc.state_dict())
    s = _sample(hw, t=3, all_visible=True)
    with torch.no_grad():
        a = _fwd(enc, s, fast_pass=True)
        b = _fwd(ref, s, fast_pass=True)
    assert not torch.allclose(a["location_tokens"], b["location_tokens"])
    for name in SPATIAL_TIME:
        x = getattr(a["tokens_and_masks"], name)  # [B, h, w, t, bs, D]
        torch.testing.assert_close(x, x[:, :, :, :1].expand_as(x))


@pytest.mark.parametrize("hw", [16, 20])
def test_no_leakage(hw: int) -> None:
    """Inputs the online encoder does not see do not change any visible output."""
    enc = _encoder(fraction=0.6).train()
    s = _sample(hw, t=4, seed=1, cells=False)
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
    s = _sample(16, t=4, seed=2, cells=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = _fwd(enc, s)
    out["location_tokens"].float().pow(2).mean().backward()
    for i, blk in enumerate(enc.blocks):
        g = sum(p.grad.abs().sum() for p in blk.parameters() if p.grad is not None)
        assert g > 0, f"block {i} got no gradient"
    enc.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _fwd(enc, _sample(16, t=3, all_visible=True), fast_pass=True)


def test_train_draw_range() -> None:
    """Training draws f from train_fraction_range; eval uses eval_fraction."""
    tm = _encoder().tmerge
    tm.train()
    fs = [tm.fraction() for _ in range(200)]
    assert 0.4 <= min(fs) and max(fs) <= 0.6 and max(fs) - min(fs) > 0.1
    tm.eval()
    assert tm.fraction() == 0.5
    tm.fraction_override = 0.3
    tm.train()
    assert tm.fraction() == 0.3


@pytest.mark.parametrize("hw", [16, 20])
def test_train_module_forward_pixel_targets(hw: int) -> None:
    """R4-style train step with temporal merging (pixel targets, per-pixel location queries): finite loss and grads."""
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
            tmerge_config=TmergeConfig(),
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
