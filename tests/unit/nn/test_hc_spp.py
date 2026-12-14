"""Unit tests for the HC encoder with a sub-patch AttentionPooler (arms HC12-SPP / -SPPL / -SPP384)."""

import pytest
import torch

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.nn.flexi_vit import (
    AttentionPooler,
    AttentionPoolerConfig,
    Encoder,
)

from .test_hcls import DEPTH, STAGE_A_DEPTH, D, _batch, _config, _hide

ARMS = ["spp", "sppl", "spp384"]
NARROW = 16


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _pooler_config(arm: str) -> AttentionPoolerConfig:
    common = dict(pooler_depth=1, per_depth_read_proj=True, student_dims=[8, 4])
    if arm == "spp384":
        return AttentionPoolerConfig(
            pooler_dim=NARROW, num_heads=2, kv_mlp_hidden=4 * D, **common
        )
    return AttentionPoolerConfig(
        pooler_dim=D, attn_dim=D, local_read=arm == "sppl", **common
    )


def _encoder(arm: str, seed: int = 0) -> Encoder:
    torch.manual_seed(seed)
    return _config(attention_pooler_config=_pooler_config(arm)).build()


def _dim(arm: str) -> int:
    return NARROW if arm == "spp384" else D


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("ps", [1, 2, 4, 8])
def test_shapes_at_every_query_stride(arm: str, ps: int) -> None:
    """One location token per ``s x s`` pixels for every divisor ``s`` of the patch size."""
    enc = _encoder(arm)
    hw = 16
    batch = _batch(hw=hw, t=2, ps=ps)
    for s in [s for s in range(1, ps + 1) if ps % s == 0] + [None]:
        out = enc(batch, patch_size=ps, input_res=10, location_query_patch_size=s)
        n = hw // (s or ps)
        assert out["location_tokens"].shape == (3, n, n, _dim(arm))
        assert out["student_location_tokens"].shape == (3, n, n, 8)
        assert out["location_query_positions"].shape == (3, n * n, 2)
        assert "location_valid" not in out
        assert torch.isfinite(out["location_tokens"]).all()


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("train", [True, False])
def test_hidden_inputs_do_not_leak(arm: str, ps: int, train: bool) -> None:
    """+100 on every hidden input leaves the per-pixel location tokens unchanged."""
    enc = _encoder(arm)
    enc.train(train)
    batch = _batch(ps=ps, t=3)
    noisy = _hide(batch)
    a = enc(batch, patch_size=ps, input_res=10, location_query_patch_size=1)
    b = enc(noisy, patch_size=ps, input_res=10, location_query_patch_size=1)
    for key in ("location_tokens", "student_location_tokens"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=1e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_gradients_reach_every_block(arm: str) -> None:
    """A loss on the location tokens reaches stage A, stage B and the pooler."""
    enc = _encoder(arm)
    enc.train()
    out = enc(_batch(), patch_size=4, input_res=10, location_query_patch_size=2)
    out["location_tokens"].pow(2).mean().backward()
    prefixes = [(f"hc_blocks.{i}.", "a") for i in range(STAGE_A_DEPTH)]
    prefixes += [(f"blocks.{i}.", "b") for i in range(DEPTH)]
    prefixes += [
        ("attention_pooler.read_blocks.0.", "read"),
        ("attention_pooler.self_attn_blocks.0.", "self"),
    ]
    if arm == "spp384":
        prefixes.append(("attention_pooler.kv_proj.", "kv"))
    for prefix, _ in prefixes:
        grads = [
            p.grad
            for n, p in enc.named_parameters()
            if n.startswith(prefix) and "rope_mixed_freqs" not in n
        ]
        assert grads and all(g is not None and g.abs().sum() > 0 for g in grads), prefix
    params = dict(enc.named_parameters())
    for name in ("hc_cls", "norm.weight", "attention_pooler.learned_query"):
        assert params[name].grad is not None and params[name].grad.abs().sum() > 0


@pytest.mark.parametrize("arm", ARMS)
def test_config_and_state_round_trip(arm: str) -> None:
    """The config survives as_dict/from_dict and the rebuilt encoder loads strictly."""
    cfg = _config(attention_pooler_config=_pooler_config(arm))
    restored = Config.from_dict(cfg.as_config_dict())
    assert restored.attention_pooler_config == cfg.attention_pooler_config
    a = cfg.build().eval()
    b = restored.build().eval()
    b.load_state_dict(a.state_dict(), strict=True)
    batch = _batch(all_visible=True)
    with torch.no_grad():
        ya = a(batch, patch_size=4, input_res=10, location_query_patch_size=1)
        yb = b(batch, patch_size=4, input_res=10, location_query_patch_size=1)
    torch.testing.assert_close(ya["location_tokens"], yb["location_tokens"])


def test_narrow_pooler_modules() -> None:
    """SPP384: K/V MLP encoder -> hidden -> pooler_dim; blocks and query at pooler_dim."""
    pooler = _encoder("spp384").attention_pooler
    assert pooler.kv_proj.fc1.in_features == D
    assert pooler.kv_proj.fc1.out_features == 4 * D
    assert pooler.kv_proj.fc2.out_features == NARROW
    assert pooler.learned_query.shape == (1, NARROW)
    assert pooler.read_blocks[0].mlp.fc1.in_features == NARROW
    assert pooler.read_blocks[0].mlp.fc1.out_features == 2 * NARROW  # mlp_ratio 2
    assert pooler.self_attn_blocks[0].attn.q.in_features == NARROW


def _positions(n_h: int, n_w: int) -> torch.Tensor:
    r, c = torch.meshgrid(
        torch.arange(n_h).float(), torch.arange(n_w).float(), indexing="ij"
    )
    return torch.stack([r.flatten(), c.flatten()], -1)[None]


def _local_pooler() -> AttentionPooler:
    torch.manual_seed(0)
    return AttentionPooler(
        encoder_embedding_size=D,
        pooler_dim=D,
        num_heads=4,
        mlp_ratio=2.0,
        pooler_depth=1,
        use_2d_rope=True,
        per_depth_read_proj=True,
        attn_dim=D,
        local_read=True,
    ).eval()


@pytest.mark.parametrize("cell", [(0, 0), (2, 3), (5, 5)])
def test_local_read_only_sees_the_3x3_neighbourhood(cell: tuple[int, int]) -> None:
    """Perturbing one cell token changes the queries of exactly its 3x3 neighbourhood."""
    pooler = _local_pooler()
    n, ps = 6, 4
    tokens = torch.randn(1, n * n, D)
    with torch.no_grad():
        a = pooler(tokens, _positions(n, n), None, (n, n), ps, 1.0, 1)[0]
        tokens2 = tokens.clone()
        tokens2[0, cell[0] * n + cell[1]] = torch.randn(D)
        b = pooler(tokens2, _positions(n, n), None, (n, n), ps, 1.0, 1)[0]
    changed = (a - b).abs().amax(-1)[0].reshape(n, ps, n, ps).amax((1, 3)) > 1e-4
    ii, jj = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    expected = ((ii - cell[0]).abs() <= 1) & ((jj - cell[1]).abs() <= 1)
    assert torch.equal(changed, expected)
    exact = (a - b).abs().amax(-1)[0].reshape(n, ps, n, ps).amax((1, 3)) > 0
    assert torch.equal(exact, expected)


def test_local_read_chunking_is_exact() -> None:
    """Running the packed cells in chunks gives the same tokens as one call."""
    pooler = _local_pooler()
    n, ps = 5, 4
    tokens = torch.randn(3, n * n, D)
    pos = _positions(n, n).expand(3, -1, -1)
    with torch.no_grad():
        whole = pooler(tokens, pos, None, (n, n), ps, 1.0, 2)[0]
        pooler.LOCAL_CHUNK_CELLS = 7
        chunked = pooler(tokens, pos, None, (n, n), ps, 1.0, 2)[0]
    torch.testing.assert_close(whole, chunked, rtol=0, atol=1e-6)


def test_local_read_matches_global_on_one_cell() -> None:
    """On a 1x1 grid the local pooler is the global pooler."""
    local = _local_pooler()
    torch.manual_seed(0)
    kwargs = dict(
        encoder_embedding_size=D,
        pooler_dim=D,
        num_heads=4,
        mlp_ratio=2.0,
        pooler_depth=1,
        use_2d_rope=True,
        per_depth_read_proj=True,
        attn_dim=D,
    )
    glob = AttentionPooler(**kwargs).eval()
    glob.load_state_dict(local.state_dict())
    tokens = torch.randn(2, 1, D)
    pos = _positions(1, 1).expand(2, -1, -1)
    with torch.no_grad():
        a = glob(tokens, pos, None, (1, 1), 4, 1.0, 1)[0]
        b = local(tokens, pos, None, (1, 1), 4, 1.0, 1)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
