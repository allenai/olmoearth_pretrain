"""Unit tests for the two-stage per-patch CLS encoder (FT-efficient arm HC)."""

import pytest
import torch

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPoolerConfig,
    Encoder,
    EncoderConfig,
    HierarchicalClsConfig,
)

S2, S1, LATLON = (
    Modality.SENTINEL2_L2A.name,
    Modality.SENTINEL1.name,
    Modality.LATLON.name,
)
D = 32
STAGE_A_DIM = 16
STAGE_A_DEPTH = 2
DEPTH = 2
ONLINE = MaskValue.ONLINE_ENCODER.value
DECODER = MaskValue.DECODER.value
MISSING = MaskValue.MISSING.value


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _config(**overrides) -> EncoderConfig:
    kwargs = dict(
        supported_modality_names=[S2, S1, LATLON],
        embedding_size=D,
        num_heads=4,
        mlp_ratio=2.0,
        depth=DEPTH,
        drop_path=0.0,
        max_sequence_length=12,
        max_patch_size=8,
        min_patch_size=1,
        position_encoding="rope_3d_mixed",
        rope_temporal_coordinate_scale=1 / 30,
        patch_embed_hidden_sizes=[8],
        attention_pooler_config=AttentionPoolerConfig(
            pooler_dim=D, mean_pool=True, student_dims=[8, 4]
        ),
        hcls_config=HierarchicalClsConfig(
            stage_a_dim=STAGE_A_DIM,
            stage_a_depth=STAGE_A_DEPTH,
            stage_a_num_heads=2,
            num_cls=2,
        ),
    )
    kwargs.update(overrides)
    return EncoderConfig(**kwargs)


def _encoder(seed: int = 0) -> Encoder:
    torch.manual_seed(seed)
    return _config().build()


def _batch(
    b: int = 3,
    hw: int = 16,
    t: int = 2,
    ps: int = 4,
    with_s1: bool = True,
    seed: int = 1,
    all_visible: bool = False,
) -> MaskedOlmoEarthSample:
    """Patch-consistent random masks; sample 0 hides every token of patch (0, 0)."""
    g = torch.Generator().manual_seed(seed)
    n = hw // ps

    def mask(bandsets: int) -> torch.Tensor:
        if all_visible:
            cell = torch.full((b, n, n, t, bandsets), ONLINE)
        else:
            cell = torch.where(
                torch.rand(b, n, n, t, bandsets, generator=g) < 0.5, ONLINE, DECODER
            )
            cell[0, 0, 0] = DECODER
        return cell.repeat_interleave(ps, 1).repeat_interleave(ps, 2).float()

    days = torch.randint(1, 28, (b, t, 1), generator=g)
    months = torch.randint(0, 12, (b, t, 1), generator=g)
    kwargs = dict(
        timestamps=torch.cat([days, months, torch.full((b, t, 1), 2021)], -1),
        sentinel2_l2a=torch.randn(b, hw, hw, t, 12, generator=g),
        sentinel2_l2a_mask=mask(3),
        latlon=torch.randn(b, 2, generator=g),
        latlon_mask=torch.full((b, 1), ONLINE, dtype=torch.float32),
    )
    if with_s1:
        kwargs["sentinel1"] = torch.randn(b, hw, hw, t, 2, generator=g)
        kwargs["sentinel1_mask"] = mask(1)
    return MaskedOlmoEarthSample(**kwargs)


def _hide(batch: MaskedOlmoEarthSample, value: float = 100.0) -> MaskedOlmoEarthSample:
    """Add ``value`` to every input pixel whose band set is not encoder-visible."""
    changes = {}
    for name in (S2, S1):
        data = getattr(batch, name)
        if data is None:
            continue
        m = getattr(batch, f"{name}_mask")
        noise = torch.zeros_like(data)
        for s, bands in enumerate(Modality.get(name).bandsets_as_indices()):
            noise[..., bands] = value * (m[..., s : s + 1] != ONLINE)
        changes[name] = data + noise
    return batch._replace(**changes)


def test_modules_and_param_counts() -> None:
    """Stage A at d16 (2 blocks), stage B = blocks at d32, CLS init, 16-d encodings."""
    enc = _encoder()
    assert enc.hc_blocks is not None and len(enc.hc_blocks) == STAGE_A_DEPTH
    assert len(enc.blocks) == DEPTH
    assert enc.hc_cls.shape == (2, STAGE_A_DIM)
    assert enc.hc_cls.abs().sum() > 0  # trunc-normal init, not zeros
    assert enc.hc_in_proj.in_features == D and enc.hc_in_proj.out_features == 16
    assert enc.composite_encodings.embedding_size == STAGE_A_DIM
    assert enc.hc_blocks[0].norm1.normalized_shape == (STAGE_A_DIM,)
    assert enc.blocks[0].norm1.normalized_shape == (D,)


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("t", [1, 12])
@pytest.mark.parametrize("with_s1", [False, True])
def test_shapes(ps: int, t: int, with_s1: bool) -> None:
    """Location grid = patch grid, all valid; per-token outputs at the encoder width."""
    enc = _encoder()
    hw = 16
    batch = _batch(hw=hw, t=t, ps=ps, with_s1=with_s1)
    out = enc(batch, patch_size=ps, input_res=10)
    n = hw // ps
    assert out["location_tokens"].shape == (3, n, n, D)
    assert out["location_valid"].shape == (3, n, n) and out["location_valid"].all()
    assert out["student_location_tokens"].shape == (3, n, n, 8)
    assert out["location_query_positions"].shape == (3, n * n, 2)
    tm = out["tokens_and_masks"]
    assert getattr(tm, S2).shape == (3, n, n, t, 3, D)
    if with_s1:
        assert getattr(tm, S1).shape == (3, n, n, t, 1, D)
    assert torch.isfinite(out["location_tokens"]).all()


def test_per_token_outputs_are_the_cell_tokens() -> None:
    """Visible tokens carry their cell's stage-B output (whose mean = it); hidden are 0."""
    enc = _encoder()
    batch = _batch()
    out = enc(batch, patch_size=4, input_res=10)
    tm = out["tokens_and_masks"]
    s2, s1 = getattr(tm, S2), getattr(tm, S1)
    vis2 = getattr(tm, f"{S2}_mask") == ONLINE
    vis1 = getattr(tm, f"{S1}_mask") == ONLINE
    assert torch.all(s2[~vis2] == 0) and torch.all(s1[~vis1] == 0)
    assert torch.all(getattr(tm, LATLON) == 0)  # non-spatial: no cell
    loc = out["location_tokens"]
    pooler_norm = enc.attention_pooler.norm
    b, i, j = torch.nonzero(vis2.flatten(3).any(-1))[0].tolist()
    tt, s = torch.nonzero(vis2[b, i, j])[0].tolist()
    torch.testing.assert_close(loc[b, i, j], pooler_norm(s2[b, i, j, tt, s]))
    # every visible token of a cell (any modality) carries the same vector
    for v, x in ((vis2, s2), (vis1, s1)):
        sel = x[b, i, j][v[b, i, j]]
        if len(sel):
            torch.testing.assert_close(sel, s2[b, i, j, tt, s].expand_as(sel))


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("train", [True, False])
def test_hidden_inputs_do_not_leak(ps: int, train: bool) -> None:
    """+100 on every hidden input leaves all outputs unchanged (needs the leak fix < ps8)."""
    enc = _encoder()
    enc.train(train)
    batch = _batch(ps=ps, t=3)
    noisy = _hide(batch)
    assert not torch.equal(noisy.sentinel2_l2a, batch.sentinel2_l2a)
    a = enc(batch, patch_size=ps, input_res=10)
    b = enc(noisy, patch_size=ps, input_res=10)
    for key in ("location_tokens", "student_location_tokens"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=1e-5)
    for name in (S2, S1):
        torch.testing.assert_close(
            getattr(a["tokens_and_masks"], name),
            getattr(b["tokens_and_masks"], name),
            rtol=0,
            atol=1e-5,
        )


def test_masked_patch_and_masked_sample_are_finite() -> None:
    """An all-masked patch and an all-masked sample (only latlon visible) give finite tokens."""
    enc = _encoder()
    enc.train()
    batch = _batch()
    s2m = batch.sentinel2_l2a_mask.clone()
    s1m = batch.sentinel1_mask.clone()
    s2m[1] = DECODER
    s1m[1] = DECODER
    batch = batch._replace(sentinel2_l2a_mask=s2m, sentinel1_mask=s1m)
    out = enc(batch, patch_size=4, input_res=10)
    assert torch.isfinite(out["location_tokens"]).all()
    assert out["location_valid"].all()
    # the all-masked patch (0, 0) of sample 0 still differs from its neighbours
    loc = out["location_tokens"]
    assert not torch.allclose(loc[0, 0, 0], loc[0, 0, 1])


def test_eval_fast_pass_matches_masked_pass() -> None:
    """With everything visible, fast_pass (no token removal) gives the same outputs."""
    enc = _encoder()
    enc.eval()
    batch = _batch(all_visible=True)
    a = enc(batch, patch_size=4, input_res=10)
    b = enc(batch, patch_size=4, input_res=10, fast_pass=True)
    torch.testing.assert_close(a["location_tokens"], b["location_tokens"])
    torch.testing.assert_close(
        getattr(a["tokens_and_masks"], S2), getattr(b["tokens_and_masks"], S2)
    )


def test_cls_time_coordinate_ignores_the_mim_mask() -> None:
    """Only the stage-A CLS RoPE time depends on dates; the MIM mask does not move it."""
    enc = _encoder()
    calls = []

    def hook(module, args, kwargs):
        calls.append(kwargs["rope_positions"].detach().clone())

    handle = enc.hc_blocks[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        batch = _batch(t=4)
        enc(batch, patch_size=4, input_res=10)
        other = _batch(t=4, seed=9)._replace(
            timestamps=batch.timestamps,
            sentinel2_l2a=batch.sentinel2_l2a,
            sentinel1=batch.sentinel1,
        )
        enc(other, patch_size=4, input_res=10)
    finally:
        handle.remove()
    num_cls = 2 * 4 * 4
    t_a = calls[0][:, -num_cls:, 0]
    t_b = calls[1][:, -num_cls:, 0]
    torch.testing.assert_close(t_a, t_b)
    assert torch.all(t_a == t_a[:, :1])  # one time per sample
    # the mean of the sample's timestep coordinates (all S2 / S1 timesteps are present)
    token_t = calls[0][:, : -num_cls, 0]
    assert torch.all(t_a[:, 0] >= token_t.min(1).values - 1e-4)
    assert torch.all(t_a[:, 0] > 200)  # months since 2000, not 0


def test_gradients_reach_both_stages_and_cls() -> None:
    """A loss on the location tokens and the per-token outputs reaches every block."""
    enc = _encoder()
    enc.train()
    out = enc(_batch(), patch_size=4, input_res=10)
    loss = out["location_tokens"].pow(2).mean() + out["student_location_tokens"].mean()
    loss.backward()
    for prefix, depth in (("hc_blocks", STAGE_A_DEPTH), ("blocks", DEPTH)):
        for i in range(depth):
            grads = [
                p.grad
                for n, p in enc.named_parameters()
                if n.startswith(f"{prefix}.{i}.") and "rope_mixed_freqs" not in n
            ]
            assert grads and all(
                g is not None and g.abs().sum() > 0 for g in grads
            ), (prefix, i)
    for name in ("hc_cls", "hc_in_proj.weight", "hc_cls_norm.weight", "norm.weight"):
        p = dict(enc.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    patch_grads = [p.grad for p in enc.patch_embeddings.parameters()]
    assert any(g is not None and g.abs().sum() > 0 for g in patch_grads)


def test_config_round_trip_and_validation() -> None:
    """The HC config survives as_dict/from_dict (checkpoint loading) and validates."""
    cfg = _config()
    restored = Config.from_dict(cfg.as_config_dict())
    assert isinstance(restored.hcls_config, HierarchicalClsConfig)
    assert restored.hcls_config == cfg.hcls_config
    torch.manual_seed(0)
    a = cfg.build()
    torch.manual_seed(0)
    b = restored.build()
    assert a.state_dict().keys() == b.state_dict().keys()

    with pytest.raises(ValueError, match="num_cls"):
        _config(
            hcls_config=HierarchicalClsConfig(stage_a_dim=8, num_cls=2)
        ).validate()
    with pytest.raises(ValueError, match="mean_pool"):
        _config(
            attention_pooler_config=AttentionPoolerConfig(pooler_dim=D)
        ).validate()
    with pytest.raises(NotImplementedError):
        _config(num_register_tokens=2).validate()
