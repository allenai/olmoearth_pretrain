"""Unit tests for the HC lookup path (round 4 arm HClookup): persistent fine tokens."""

import pytest
import torch

from olmoearth_pretrain.config import Config
from olmoearth_pretrain.nn.flexi_vit import Encoder, HierarchicalClsConfig
from tests.unit.nn.test_hcls import (
    DEPTH,
    S1,
    S2,
    STAGE_A_DEPTH,
    STAGE_A_DIM,
    D,
    _batch,
    _config,
    _hide,
)


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


def _hc(**overrides) -> HierarchicalClsConfig:
    kwargs = dict(
        stage_a_dim=STAGE_A_DIM,
        stage_a_depth=STAGE_A_DEPTH,
        stage_a_num_heads=2,
        num_cls=2,
        lookup_every=1,
        lookup_attn_dim=8,
        lookup_num_heads=2,
        lookup_mlp_dim=8,
    )
    kwargs.update(overrides)
    return HierarchicalClsConfig(**kwargs)


def _encoder(seed: int = 0, active: bool = True, **overrides) -> Encoder:
    """Lookup encoder; ``active`` replaces the zero-initialised output projections."""
    torch.manual_seed(seed)
    enc = _config(hcls_config=_hc(**overrides)).build()
    if active:
        with torch.no_grad():
            for name, p in enc.named_parameters():
                if "hc_lookup" in name and (".proj." in name or ".fc2." in name):
                    p.normal_(std=0.3)
    return enc


def _outputs(enc: Encoder, batch, ps: int = 4, **kwargs) -> list[torch.Tensor]:
    out = enc(batch, patch_size=ps, input_res=10, **kwargs)
    res = [out["location_tokens"], getattr(out["tokens_and_masks"], S2)]
    if "student_location_tokens" in out:
        res.append(out["student_location_tokens"])
    if getattr(out["tokens_and_masks"], S1) is not None:
        res.append(getattr(out["tokens_and_masks"], S1))
    return res


@pytest.mark.parametrize("every,final", [(1, True), (2, True), (1, False)])
def test_modules(every: int, final: bool) -> None:
    """One exchange per ``every``-th stage-B block, plus the final read."""
    enc = _encoder(lookup_every=every, lookup_final_read=final)
    assert enc.hc_lookup is not None
    assert len(enc.hc_lookup) == (DEPTH + every - 1) // every
    assert (enc.hc_lookup_final is not None) == final
    layer = enc.hc_lookup[0]
    assert layer.gather_attn.q.in_features == D
    assert layer.gather_attn.k.in_features == STAGE_A_DIM
    assert layer.scatter_attn.q.in_features == STAGE_A_DIM
    assert layer.scatter_attn.k.in_features == D
    assert layer.mlp.fc1.out_features == 8
    assert _config().build().hc_lookup is None  # plain HC: no lookup modules


@pytest.mark.parametrize("train", [True, False])
def test_equals_plain_hc_at_init(train: bool) -> None:
    """Zero-initialised residual branches: the lookup encoder starts as plain HC."""
    enc = _encoder(active=False)
    torch.manual_seed(0)
    plain = _config().build()
    missing, unexpected = enc.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all("hc_lookup" in k for k in missing)
    enc.train(train)
    plain.train(train)
    batch = _batch()
    for a, b in zip(_outputs(enc, batch), _outputs(plain, batch)):
        torch.testing.assert_close(a, b)
    # ... and the path does something once the projections are non-zero
    active = _encoder()
    active.load_state_dict(plain.state_dict(), strict=False)
    active.train(train)
    assert not torch.allclose(_outputs(active, batch)[0], _outputs(plain, batch)[0])


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("t", [1, 12])
@pytest.mark.parametrize("with_s1", [False, True])
def test_shapes(ps: int, t: int, with_s1: bool) -> None:
    """Same output interface as plain HC at every patch size."""
    enc = _encoder()
    batch = _batch(hw=16, t=t, ps=ps, with_s1=with_s1)
    out = enc(batch, patch_size=ps, input_res=10)
    n = 16 // ps
    assert out["location_tokens"].shape == (3, n, n, D)
    assert out["location_valid"].all()
    assert getattr(out["tokens_and_masks"], S2).shape == (3, n, n, t, 3, D)
    assert torch.isfinite(out["location_tokens"]).all()


@pytest.mark.parametrize("ps", [1, 2, 4, 8])
@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("every", [1, 2])
def test_hidden_inputs_do_not_leak_through_the_lookup_path(
    ps: int, train: bool, every: int
) -> None:
    """+100 on every hidden input leaves all outputs unchanged, lookup path active."""
    enc = _encoder(lookup_every=every)
    enc.train(train)
    batch = _batch(ps=ps, t=3)
    noisy = _hide(batch)
    assert not torch.equal(noisy.sentinel2_l2a, batch.sentinel2_l2a)
    for a, b in zip(_outputs(enc, batch, ps), _outputs(enc, noisy, ps)):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)


def test_padding_slots_are_not_read() -> None:
    """A sample's outputs do not depend on its batch mates (packed padding is masked)."""
    enc = _encoder()
    enc.train()
    batch = _batch(b=3)
    full = _outputs(enc, batch)
    # sample 0 has the fewest visible tokens (patch (0, 0) hidden) -> it is padded
    solo = _outputs(enc, type(batch)(**{
        k: (v[:1] if v is not None else None) for k, v in batch._asdict().items()
    }))
    for a, b in zip(full, solo):
        torch.testing.assert_close(a[:1], b, rtol=0, atol=1e-5)


def test_eval_fast_pass_matches_masked_pass() -> None:
    """With everything visible, fast_pass (no token removal) gives the same outputs."""
    enc = _encoder()
    enc.eval()
    batch = _batch(all_visible=True)
    for a, b in zip(_outputs(enc, batch), _outputs(enc, batch, fast_pass=True)):
        torch.testing.assert_close(a, b)


def test_masked_sample_is_finite() -> None:
    """An all-masked sample (no fine tokens but the CLS) gives finite tokens."""
    enc = _encoder()
    enc.train()
    batch = _batch()
    s2m = batch.sentinel2_l2a_mask.clone()
    s1m = batch.sentinel1_mask.clone()
    s2m[1] = s1m[1] = 2.0  # DECODER
    batch = batch._replace(sentinel2_l2a_mask=s2m, sentinel1_mask=s1m)
    out = enc(batch, patch_size=4, input_res=10)
    assert torch.isfinite(out["location_tokens"]).all()


def test_gradients_reach_the_lookup_modules() -> None:
    """Every lookup parameter gets a gradient (at init: via the output projections)."""
    enc = _encoder()
    enc.train()
    out = enc(_batch(), patch_size=4, input_res=10)
    out["location_tokens"].pow(2).mean().backward()
    for name, p in enc.named_parameters():
        if "hc_lookup" in name and "rope_mixed_freqs" not in name:
            assert p.grad is not None and p.grad.abs().sum() > 0, name
    # zero-init model: the gather output projections still learn
    enc = _encoder(active=False)
    enc.train()
    enc(_batch(), patch_size=4, input_res=10)["location_tokens"].pow(2).mean().backward()
    for layer in [*enc.hc_lookup, enc.hc_lookup_final]:
        assert layer.gather_attn.proj.weight.grad.abs().sum() > 0


def test_config_round_trip_and_validation() -> None:
    """The lookup fields survive as_dict/from_dict; old HC configs still load."""
    cfg = _config(hcls_config=_hc(lookup_every=2))
    restored = Config.from_dict(cfg.as_config_dict())
    assert restored.hcls_config == cfg.hcls_config
    assert cfg.build().state_dict().keys() == restored.build().state_dict().keys()
    old = cfg.as_config_dict()
    for k in list(old["hcls_config"]):
        if k.startswith("lookup_"):
            del old["hcls_config"][k]
    assert Config.from_dict(old).hcls_config.lookup_every == 0
    with pytest.raises(NotImplementedError):
        _config(hcls_config=_hc(stage_a_local=True)).validate()
    with pytest.raises(ValueError, match="lookup_attn_dim"):
        _config(hcls_config=_hc(lookup_attn_dim=9)).validate()
