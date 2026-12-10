"""Tests for the sandwich (fine/coarse) encoder (``olmoearth_pretrain/nn/sandwich.py``).

* the block schedule and the coarse index plan (even and odd grids, partial cells);
* the encoder output keeps its per-modality layout and location-token grid;
* no leakage: changing inputs the online encoder does not see (decoder-masked or
  missing) leaves the visible outputs and location tokens unchanged, while changing a
  visible input changes them;
* the inference fast pass on fully visible inputs matches the masked (training) path;
* gradients reach the merge / expand layers and every block;
* ``random_time_with_decode_cells`` masks are constant over 2x2 token cells and keep
  missing pixels missing.
"""

import pytest
import torch

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import OlmoEarthSample
from olmoearth_pretrain.nn.flexi_vit import AttentionPoolerConfig, EncoderConfig
from olmoearth_pretrain.nn.sandwich import SandwichConfig
from olmoearth_pretrain.nn.tokenization import ModalityTokenization, TokenizationConfig
from olmoearth_pretrain.train.masking import (
    MaskedOlmoEarthSample,
    MaskingConfig,
    MaskValue,
    group_mask_cells,
)

B = 2
PATCH_SIZE = 4
SPATIAL_TIME = [Modality.SENTINEL2_L2A.name, Modality.SENTINEL1.name]
MODALITIES = SPATIAL_TIME + [Modality.WORLDCOVER.name]
TOKENIZATION = TokenizationConfig(
    overrides={
        "sentinel2_l2a": ModalityTokenization(
            band_groups=[list(Modality.SENTINEL2_L2A.band_order)]
        ),
    }
)
COARSE = [1, 2, 4, 5]  # depth 6: [fine, coarse, coarse, fine, coarse, coarse]


def _sample(
    hw: int, t: int, seed: int = 0, all_visible: bool = False, cells: bool = True
) -> MaskedOlmoEarthSample:
    """Synthetic masked sample; token masks constant over 2x2 cells if ``cells``."""
    gen = torch.Generator().manual_seed(seed)
    h_p = hw // PATCH_SIZE
    values = torch.tensor(
        [
            MaskValue.ONLINE_ENCODER.value,
            MaskValue.DECODER.value,
            MaskValue.MISSING.value,
        ]
    )
    fields: dict[str, torch.Tensor] = {}
    for name in SPATIAL_TIME:
        if all_visible:
            token_mask = torch.zeros(B, h_p, h_p, t, 1, dtype=torch.long)
        else:
            hc = (h_p + 1) // 2 if cells else h_p
            token_mask = values[torch.randint(0, 3, (B, hc, hc, t, 1), generator=gen)]
            token_mask[:, 0, 0, 0] = MaskValue.ONLINE_ENCODER.value
            if cells:
                token_mask = token_mask.repeat_interleave(2, 1).repeat_interleave(2, 2)
                token_mask = token_mask[:, :h_p, :h_p]
        fields[name] = torch.randn(
            B, hw, hw, t, Modality.get(name).num_bands, generator=gen
        )
        fields[f"{name}_mask"] = token_mask.repeat_interleave(
            PATCH_SIZE, 1
        ).repeat_interleave(PATCH_SIZE, 2)
    fields["worldcover"] = torch.rand(B, hw, hw, 1, 1, generator=gen)
    fields["worldcover_mask"] = torch.full(
        (B, hw, hw, 1, 1),
        MaskValue.ONLINE_ENCODER.value if all_visible else MaskValue.DECODER.value,
        dtype=torch.long,
    )
    months = torch.arange(t) % 12
    ts = torch.stack(
        [torch.ones(t, dtype=torch.long), months, torch.full((t,), 2020)], dim=-1
    )
    fields["timestamps"] = ts.unsqueeze(0).expand(B, -1, -1)
    return MaskedOlmoEarthSample(**fields)


def _encoder(sandwich: bool = True, seed: int = 0):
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
        sandwich_config=SandwichConfig(coarse_block_ids=COARSE) if sandwich else None,
    )
    return cfg.build()


def test_schedule_and_config_roundtrip() -> None:
    """Fine/coarse runs follow coarse_block_ids; dict configs are coerced."""
    enc = _encoder()
    assert enc.sandwich.schedule == [
        ("fine", [0]),
        ("coarse", [1, 2]),
        ("fine", [3]),
        ("coarse", [4, 5]),
    ]
    assert len(enc.sandwich.merges) == 2
    cfg = EncoderConfig(
        supported_modality_names=MODALITIES,
        sandwich_config={"coarse_block_ids": [1, 2], "factor": 2},
    )
    assert isinstance(cfg.sandwich_config, SandwichConfig)


@pytest.mark.parametrize("hw", [16, 20, 4])
def test_plan(hw: int) -> None:
    """Every fine token of a spatial modality lands in exactly one coarse slot."""
    enc = _encoder()
    t = 3
    h_p = hw // PATCH_SIZE
    dims = {
        "sentinel2_l2a": (B, h_p, h_p, t, 1, 32),
        "sentinel1": (B, h_p, h_p, t, 1, 32),
        "worldcover": (B, h_p, h_p, 1, 1, 32),
    }
    p = enc.sandwich.plan(dims, torch.device("cpu"))
    hc = (h_p + 1) // 2
    assert p.num_groups == hc * hc * (2 * t + 1)
    n = h_p * h_p * (2 * t + 1)
    assert sorted(p.child_src.tolist()) == list(range(n))
    assert len(set(p.child_dst.tolist())) == n
    assert int(p.num_children.sum()) == n
    assert p.single_src.numel() == 0


@pytest.mark.parametrize("hw", [16, 20])
def test_output_layout(hw: int) -> None:
    """Per-modality token layout and location-token grid match the plain encoder."""
    s = _sample(hw, t=3)
    with torch.no_grad():
        out = _encoder().train()(s, patch_size=PATCH_SIZE, location_query_patch_size=1)
        ref = _encoder(sandwich=False).train()(
            s, patch_size=PATCH_SIZE, location_query_patch_size=1
        )
    for k in ("sentinel2_l2a", "sentinel1", "worldcover"):
        assert (
            getattr(out["tokens_and_masks"], k).shape
            == getattr(ref["tokens_and_masks"], k).shape
        )
    assert out["location_tokens"].shape == ref["location_tokens"].shape
    assert torch.isfinite(out["location_tokens"]).all()


@pytest.mark.parametrize("hw", [16, 20])
def test_no_leakage(hw: int) -> None:
    """Inputs the online encoder does not see do not change any visible output."""
    enc = _encoder().train()
    s = _sample(hw, t=3, seed=1)
    with torch.no_grad():
        # make the merge / expand layers non-trivial
        for m in enc.sandwich.merges:
            m.up.weight.normal_(0, 0.5)
        base = enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1)
        changed = {}
        visible = {}
        for name in SPATIAL_TIME:
            x = getattr(s, name).clone()
            m = getattr(s, f"{name}_mask")
            hidden = m != MaskValue.ONLINE_ENCODER.value
            visible[name] = ~hidden[..., 0]
            x[hidden.expand_as(x)] += 100.0
            changed[name] = x
        out = enc(
            s._replace(**changed), patch_size=PATCH_SIZE, location_query_patch_size=1
        )
        torch.testing.assert_close(out["location_tokens"], base["location_tokens"])
        for name in SPATIAL_TIME:
            a = getattr(out["tokens_and_masks"], name)
            b = getattr(base["tokens_and_masks"], name)
            torch.testing.assert_close(a, b)
        # a visible input does change them
        x = s.sentinel2_l2a.clone()
        x[0, :PATCH_SIZE, :PATCH_SIZE, 0] += 5.0
        out2 = enc(
            s._replace(sentinel2_l2a=x),
            patch_size=PATCH_SIZE,
            location_query_patch_size=1,
        )
        assert not torch.allclose(out2["location_tokens"], base["location_tokens"])


@pytest.mark.parametrize("hw", [16, 20])
@pytest.mark.parametrize("sandwich", [True, False])
def test_fast_pass_matches_masked_path(hw: int, sandwich: bool) -> None:
    """Fully visible: the fast pass (no removal) equals the removal path."""
    enc = _encoder(sandwich=sandwich).eval()
    s = _sample(hw, t=2, all_visible=True)
    with torch.no_grad():
        for m in enc.sandwich.merges if sandwich else []:
            m.up.weight.normal_(0, 0.5)
        a = enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1, fast_pass=True)
        enc.train()
        b = enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1)
    torch.testing.assert_close(
        a["location_tokens"], b["location_tokens"], atol=1e-5, rtol=1e-4
    )


def test_autocast_bf16() -> None:
    """bf16 autocast (as in training and FT): train and fast-pass forwards run."""
    enc = _encoder()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        enc.train()
        out = enc(_sample(20, t=2), patch_size=PATCH_SIZE, location_query_patch_size=1)
        out["location_tokens"].float().mean().backward()
        enc.eval()
        with torch.no_grad():
            enc(
                _sample(16, t=2, all_visible=True),
                patch_size=PATCH_SIZE,
                location_query_patch_size=1,
                fast_pass=True,
            )


def test_merge_expand_keep_dtype_under_autocast() -> None:
    """Under bf16 autocast the float32 residual stream stays float32."""
    sw = _encoder().sandwich
    dims = {"sentinel2_l2a": (B, 3, 3, 2, 1, 32)}
    p = sw.plan(dims, torch.device("cpu"))
    fine = torch.randn(B, 18, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        coarse = sw.merge(0, fine, None, p)
        assert coarse.dtype == torch.float32
        out = sw.expand(0, fine, coarse, p)
    assert out.dtype == torch.float32


def test_gradients_reach_all_layers() -> None:
    """Merge / expand layers and every block get gradients."""
    enc = _encoder().train()
    s = _sample(16, t=3, seed=2)
    out = enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1)
    out["location_tokens"].float().pow(2).mean().backward()
    for m in enc.sandwich.merges:
        for p in (m.norm.weight, m.down.weight, m.up.weight):
            assert p.grad is not None and p.grad.abs().sum() > 0
    for i, blk in enumerate(enc.blocks):
        g = sum(p.grad.abs().sum() for p in blk.parameters() if p.grad is not None)
        assert g > 0, f"block {i} got no gradient"


@pytest.mark.parametrize("token_px,h", [(4, 32), (4, 20), (8, 24)])
def test_group_mask_cells(token_px: int, h: int) -> None:
    """Cell-constant token masks; missing pixels stay missing; others keep a value."""
    gen = torch.Generator().manual_seed(0)
    hp = h // token_px
    vals = torch.tensor([0, 1, 2, 3])  # encoder, target-only, decoder, missing
    tok = vals[torch.randint(0, 4, (3, hp, hp, 2, 1), generator=gen)]
    mask = tok.repeat_interleave(token_px, 1).repeat_interleave(token_px, 2)
    out = group_mask_cells(mask, token_px, 2)
    missing = MaskValue.MISSING.value
    assert torch.equal(out == missing, mask == missing)
    t = out[:, ::token_px, ::token_px]
    for i in range(0, hp, 2):
        for j in range(0, hp, 2):
            cell = t[:, i : i + 2, j : j + 2]
            for b in range(cell.shape[0]):
                for tt in range(cell.shape[3]):
                    v = cell[b, ..., tt, 0]
                    present = v[v != missing]
                    assert present.unique().numel() <= 1
    # pixels within a token stay constant
    assert torch.equal(
        out, t.repeat_interleave(token_px, 1).repeat_interleave(token_px, 2)
    )


def test_cells_masking_strategy() -> None:
    """``random_time_with_decode_cells`` gives 2x2-cell-constant S2 / S1 masks."""
    strategy = MaskingConfig(
        strategy_config={
            "type": "random_time_with_decode_cells",
            "encode_ratio": 0.5,
            "decode_ratio": 0.5,
            "random_ratio": 1.0,
            "only_decode_modalities": ["worldcover"],
            "cell_factor": 2,
        },
        tokenization_config=TOKENIZATION,
    ).build()
    torch.manual_seed(0)
    hw, t = 32, 3
    batch = OlmoEarthSample(
        sentinel2_l2a=torch.rand(B, hw, hw, t, 12),
        sentinel1=torch.rand(B, hw, hw, t, 2),
        worldcover=torch.rand(B, hw, hw, 1, 1),
        timestamps=torch.tensor([[1, m, 2020] for m in range(t)]).expand(B, -1, -1),
    )
    masked = strategy.apply_mask(batch, PATCH_SIZE)
    n_enc = 0
    for name in SPATIAL_TIME:
        m = getattr(masked, f"{name}_mask")[:, ::PATCH_SIZE, ::PATCH_SIZE]
        cells = m.unfold(1, 2, 2).unfold(2, 2, 2)  # [B, hc, wc, T, S, 2, 2]
        assert (cells == cells[..., :1, :1]).all()
        n_enc += int((m == MaskValue.ONLINE_ENCODER.value).sum())
    assert n_enc > 0


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("hw", [16, 20])
def test_train_module_forward_pixel_targets(hw: int, mixed: bool) -> None:
    """R4-style train step (pixel targets, per-pixel location queries): finite loss and grads.

    ``mixed`` adds arm E's EMA full-depth target (arm P1): the EMA sandwich encoder runs
    its plain full forward (no token exits), scored per token cell by the aux head.
    """
    from unittest.mock import patch

    from olmo_core.optim.adamw import AdamWConfig

    from olmoearth_pretrain.data.transform import TransformConfig
    from olmoearth_pretrain.nn.flexi_vit import PredictorConfig
    from olmoearth_pretrain.nn.latent_mim import LatentMIMConfig
    from olmoearth_pretrain.train.loss import LossConfig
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
        aux_output_head=mixed,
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
            sandwich_config=SandwichConfig(coarse_block_ids=COARSE),
        ),
        decoder_config=decoder_config,
        projection_only_target=True,
        ema_target_encoder=mixed,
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
        ema_target_decay=(0.999, 1.0),
        ema_target_modalities=SPATIAL_TIME if mixed else None,
    )
    with patch("olmoearth_pretrain.train.train_module.train_module.build_world_mesh"):
        train_module = config.build(model, device=torch.device("cpu"))
    loss, _latent, _decoded, _target, metrics = train_module.model_forward(
        _sample(hw, t=3, seed=7),
        PATCH_SIZE,
        train_module.token_exit_cfg,
        location_query_patch_size=1,
    )
    assert torch.isfinite(loss)
    if mixed:
        proj, ema = metrics["projection_target_loss"], metrics["ema_target_loss"]
        assert torch.isfinite(ema) and ema > 0
        assert torch.allclose(loss.detach(), proj + ema)
    loss.backward()
    grads = [p.grad for p in model.encoder.sandwich.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert all(g.abs().sum() > 0 for g in grads)
    if mixed:
        assert model.ema_target_encoder is not None
        assert all(p.grad is None for p in model.ema_target_encoder.parameters())
        aux = model.decoder.to_aux_output_embed
        assert aux is not None and aux.weight.grad.abs().sum() > 0


def _windowed_encoder(window: int, seed: int = 0):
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
        sandwich_config=SandwichConfig(coarse_block_ids=COARSE, fine_window=window),
    )
    return cfg.build()


@pytest.mark.parametrize("hw", [16, 20])
def test_reshape_path_matches_index_path(hw: int) -> None:
    """Whole-cell reshape merge / expand == the general index path."""
    sw = _encoder().sandwich
    h_p = hw // PATCH_SIZE
    dims = {
        "sentinel2_l2a": (B, h_p, h_p, 3, 1, 32),
        "sentinel1": (B, h_p, h_p, 3, 1, 32),
    }
    p = sw.plan(dims, torch.device("cpu"))
    assert p.even == (h_p % 2 == 0)
    if not p.even:
        return
    fine = torch.randn(B, 2 * h_p * h_p * 3, 32)
    torch.testing.assert_close(
        sw._children_by_reshape(fine, p),
        sw._to_slots(fine, p).reshape(B, p.num_groups, -1),
    )
    coarse = torch.randn(B, p.num_groups, 32)
    a = sw.expand(0, fine, coarse, p)
    p.even = False
    b = sw.expand(0, fine, coarse, p)
    p.even = True
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("hw,window", [(16, 2), (20, 2), (20, 3)])
def test_window_plan_roundtrip(hw: int, window: int) -> None:
    """Every fine token sits in exactly one window slot of its spatial window."""
    sw = _windowed_encoder(window).sandwich
    h_p = hw // PATCH_SIZE
    dims = {
        "sentinel2_l2a": (B, h_p, h_p, 3, 1, 32),
        "sentinel1": (B, h_p, h_p, 3, 1, 32),
        "worldcover": (B, h_p, h_p, 1, 1, 32),
    }
    wp = sw.window_plan(dims, torch.device("cpu"))
    n = h_p * h_p * 7
    x = torch.randn(B, n, 5)
    xw = sw.to_windows(x, wp)
    torch.testing.assert_close(sw.from_windows(xw, wp, B), x)
    assert int(wp.valid.sum()) == n
    assert wp.full == (h_p % window == 0)


@pytest.mark.parametrize("hw", [16, 20])
def test_window_covering_grid_equals_global(hw: int) -> None:
    """A window as large as the grid gives the global encoder's output."""
    s = _sample(hw, t=2, seed=3)
    with torch.no_grad():
        a = _encoder(seed=4).train()(
            s, patch_size=PATCH_SIZE, location_query_patch_size=1
        )
        b = _windowed_encoder(8, seed=4).train()(
            s, patch_size=PATCH_SIZE, location_query_patch_size=1
        )
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])


@pytest.mark.parametrize("hw", [16, 20])
def test_window_no_leakage_and_fast_pass(hw: int) -> None:
    """Windows keep hidden inputs out and the fast pass equals the masked path."""
    enc = _windowed_encoder(2).train()
    s = _sample(hw, t=3, seed=5)
    with torch.no_grad():
        base = enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1)
        changed = {}
        for name in SPATIAL_TIME:
            x = getattr(s, name).clone()
            hidden = getattr(s, f"{name}_mask") != MaskValue.ONLINE_ENCODER.value
            x[hidden.expand_as(x)] += 100.0
            changed[name] = x
        out = enc(
            s._replace(**changed), patch_size=PATCH_SIZE, location_query_patch_size=1
        )
        torch.testing.assert_close(out["location_tokens"], base["location_tokens"])
        assert torch.isfinite(base["location_tokens"]).all()
        v = _sample(hw, t=2, all_visible=True)
        a = enc(v, patch_size=PATCH_SIZE, location_query_patch_size=1)
        enc.eval()
        f = enc(v, patch_size=PATCH_SIZE, location_query_patch_size=1, fast_pass=True)
    torch.testing.assert_close(
        a["location_tokens"], f["location_tokens"], atol=1e-5, rtol=1e-4
    )


def test_fine_block_is_local() -> None:
    """A windowed fine block mixes tokens only within each window."""
    enc = _windowed_encoder(2).eval()
    sw = enc.sandwich
    h_p, t, d = 4, 2, 32
    dims = {"sentinel2_l2a": (1, h_p, h_p, t, 1, d)}
    wp = sw.window_plan(dims, torch.device("cpu"))
    x = torch.randn(1, h_p * h_p * t, d)
    pos = torch.randn(1, h_p * h_p * t, 3)
    with torch.no_grad():
        a = enc._run_blocks(x, None, pos, [0], True, wp)
        x2 = x.clone()
        x2[0, 0] += 10.0  # token (0, 0, t=0): window 0
        b = enc._run_blocks(x2, None, pos, [0], True, wp)
    changed = (a - b).abs().sum(-1)[0].view(h_p, h_p, t) > 0
    assert changed[:2, :2].any()
    assert not changed[2:].any() and not changed[:, 2:].any()


def test_windowed_gradients_with_empty_windows() -> None:
    """Training step with windows that have no visible token: finite gradients."""
    enc = _windowed_encoder(1).train()
    s = _sample(16, t=2, seed=6)
    out = enc(s, patch_size=PATCH_SIZE, location_query_patch_size=1)
    out["location_tokens"].float().pow(2).mean().backward()
    for prm in enc.parameters():
        if prm.grad is not None:
            assert torch.isfinite(prm.grad).all()
