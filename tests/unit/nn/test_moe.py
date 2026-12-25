"""Unit tests for the mixture-of-experts MLP (``nn/moe.py``)."""

import copy

import pytest
import torch
from torch import nn

from olmoearth_pretrain.nn.attention import Block, Mlp
from olmoearth_pretrain.nn.moe import (
    MoEMlp,
    get_moe_aux_scale,
    moe_aux_scale,
    pop_moe_metrics,
    set_moe_aux_scale,
    upcycle_state_dict,
)
try:  # cast-once is a pretraining-only optimization, absent on the FT branch
    from olmoearth_pretrain.train.cast_once import LinearWeightCaster
except ImportError:  # pragma: no cover
    LinearWeightCaster = None

needs_cast_once = pytest.mark.skipif(LinearWeightCaster is None, reason="no train.cast_once on this branch")

DIM, HIDDEN, E = 16, 32, 8


@pytest.fixture(autouse=True)
def _fp32_matmul_highest():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    set_moe_aux_scale(1.0)
    yield
    torch.set_float32_matmul_precision(previous)
    set_moe_aux_scale(1.0)


def _upcycled(dense: Mlp, top_k: int = 2, **kwargs) -> MoEMlp:
    torch.manual_seed(1)
    moe = MoEMlp(DIM, HIDDEN, num_experts=E, top_k=top_k, **kwargs)
    sd = upcycle_state_dict(
        {f"mlp.{k}": v for k, v in dense.state_dict().items()},
        {f"mlp.{k}": v for k, v in moe.state_dict().items()},
    )
    moe.load_state_dict({k[len("mlp.") :]: v for k, v in sd.items()}, strict=True)
    return moe


def _reference(moe: MoEMlp, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Per-token loop: sum over the top-k experts of gate * expert(token)."""
    x2 = x.reshape(-1, x.shape[-1])
    probs = (x2 @ moe.router.T).softmax(-1)
    top_p, top_e = probs.topk(moe.top_k, -1)
    gates = top_p / top_p.sum(-1, keepdim=True)
    rows = []
    flat_mask = None if mask is None else mask.reshape(-1)
    for t in range(x2.shape[0]):
        if flat_mask is not None and not flat_mask[t]:
            rows.append(torch.zeros_like(x2[t]))
            continue
        rows.append(
            sum(
                gates[t, j] * moe.experts[int(top_e[t, j])](x2[t : t + 1])[0]
                for j in range(moe.top_k)
            )
        )
    return torch.stack(rows).reshape(x.shape)


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("train", [False, True])
def test_identical_experts_equal_dense(top_k: int, train: bool) -> None:
    """Upcycled (all experts = the dense MLP) top-k with renormalized gates == dense."""
    torch.manual_seed(0)
    dense = Mlp(DIM, HIDDEN)
    moe = _upcycled(dense, top_k=top_k)
    dense.train(train)
    moe.train(train)
    x = torch.randn(3, 11, DIM)
    torch.testing.assert_close(moe(x), dense(x), rtol=1e-5, atol=1e-6)
    mask = torch.rand(3, 11) > 0.3
    out = moe(x, token_mask=mask)
    torch.testing.assert_close(out[mask], dense(x)[mask], rtol=1e-5, atol=1e-6)
    assert (out[~mask] == 0).all()


def test_distinct_experts_match_reference_and_grads() -> None:
    """Sorted dispatch == the per-token loop, in outputs and every gradient."""
    torch.manual_seed(0)
    moe = MoEMlp(DIM, HIDDEN, num_experts=E, top_k=2, router_init_std=0.5)
    moe.eval()  # no aux loss: compare the plain mixture
    ref = copy.deepcopy(moe)
    x = torch.randn(2, 13, DIM)
    mask = torch.rand(2, 13) > 0.25
    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    out = moe(x1, token_mask=mask)
    want = _reference(ref, x2, mask)
    torch.testing.assert_close(out, want, rtol=1e-5, atol=1e-6)
    w = torch.randn_like(out)
    (out * w).sum().backward()
    (want * w).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-6)
    for (n, p), (_, q) in zip(
        moe.named_parameters(), ref.named_parameters(), strict=True
    ):
        assert p.grad is not None, n
        torch.testing.assert_close(
            p.grad, q.grad if q.grad is not None else torch.zeros_like(p), msg=n
        )
    assert moe.router.grad.abs().sum() > 0


def test_every_expert_gets_a_gradient_even_without_tokens() -> None:
    """Experts that get no tokens still get a (zero) gradient, for the grad all-reduce."""
    torch.manual_seed(0)
    moe = MoEMlp(DIM, HIDDEN, num_experts=E, top_k=1, aux_loss_weight=0.0)
    with torch.no_grad():
        moe.router.zero_()
        moe.router[0].fill_(10.0)  # positive inputs below -> every token to expert 0
    x = torch.rand(2, 5, DIM) + 0.1
    moe.train()
    moe(x).sum().backward()
    for e, expert in enumerate(moe.experts):
        for p in expert.parameters():
            assert p.grad is not None
            assert (p.grad.abs().sum() > 0) == (e == 0)


def test_aux_loss_gradient_is_seeded_with_scale() -> None:
    """The attached aux loss adds scale * d(aux)/d(router) to the router gradient."""
    torch.manual_seed(0)
    moe = MoEMlp(
        DIM,
        HIDDEN,
        num_experts=E,
        top_k=2,
        aux_loss_weight=0.01,
        z_loss_weight=0.001,
        router_init_std=0.3,
    )
    moe.train()
    x = torch.randn(4, 9, DIM)
    mask = torch.rand(4, 9) > 0.2

    def router_grad(
        aux_w: float, z_w: float, scale: float, main: float
    ) -> torch.Tensor:
        moe.aux_loss_weight, moe.z_loss_weight = aux_w, z_w
        moe.router.grad = None
        set_moe_aux_scale(scale)
        (main * moe(x, token_mask=mask)).sum().backward()
        moe.reset_stats()
        return moe.router.grad.clone()

    # Main-loss and aux gradients add up.
    base = router_grad(0.0, 0.0, 1.0, main=1.0)
    both = router_grad(0.01, 0.001, 0.25, main=1.0)
    got = router_grad(0.01, 0.001, 0.25, main=0.0)  # aux only
    torch.testing.assert_close(both, base + got, rtol=1e-4, atol=1e-6)

    # Expected aux gradient, by autograd on the same formula.
    r = moe.router.detach().clone().requires_grad_(True)
    x2 = x.reshape(-1, DIM)[mask.reshape(-1)]
    logits = x2 @ r.T
    probs = logits.softmax(-1)
    top_e = probs.topk(2, -1).indices
    frac = torch.bincount(top_e.reshape(-1), minlength=E).float() / (x2.shape[0] * 2)
    lb = E * (frac * probs.mean(0)).sum()
    z = torch.logsumexp(logits, -1).square().mean()
    (0.25 * (0.01 * lb + 0.001 * z)).backward()
    torch.testing.assert_close(got, r.grad, rtol=1e-4, atol=1e-8)


def test_balanced_router_lb_loss_is_one_and_metrics() -> None:
    """A uniform router gives lb = 1 when the load is even; metrics pop and reset."""
    moe = MoEMlp(DIM, HIDDEN, num_experts=4, top_k=1, router_init_std=1.0)
    with torch.no_grad():
        moe.router.copy_(torch.eye(4, DIM) * 5)
    x = torch.zeros(1, 8, DIM)
    for i in range(8):
        x[0, i, i % 4] = 1.0  # two tokens per expert
    moe.train()
    model = nn.ModuleDict({"blocks": nn.ModuleList([nn.Module(), nn.Module()])})
    model["blocks"][1].mlp = moe
    moe(x).sum().backward()
    metrics = pop_moe_metrics(model)
    for e in range(4):
        torch.testing.assert_close(metrics[f"moe/L1/load_{e}"], torch.tensor(0.25))
    torch.testing.assert_close(metrics["moe/L1/load_max"], torch.tensor(1.0))
    assert metrics["moe/lb_loss"] == pytest.approx(1.0, abs=1e-6)
    assert pop_moe_metrics(model) == {}
    with torch.no_grad():
        moe(x)  # no stats without grad (target / chunked first pass)
    assert pop_moe_metrics(model) == {}


def test_aux_scale_context() -> None:
    """``moe_aux_scale`` multiplies the global scale and restores it."""
    set_moe_aux_scale(0.5)
    with moe_aux_scale(0.25):
        assert get_moe_aux_scale() == 0.125
    assert get_moe_aux_scale() == 0.5


def test_block_routes_only_real_tokens() -> None:
    """A Block with an MoE MLP equals the dense Block on real tokens (padding mask)."""
    torch.manual_seed(0)
    dense = Block(DIM, num_heads=2, mlp_ratio=HIDDEN / DIM, qkv_bias=True)
    moe_block = copy.deepcopy(dense)
    moe_block.mlp = _upcycled(dense.mlp)
    dense.train()
    moe_block.train()
    x = torch.randn(2, 7, DIM)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[1, 5:] = False
    torch.testing.assert_close(
        moe_block(x, attn_mask=mask)[mask],
        dense(x, attn_mask=mask)[mask],
        rtol=1e-5,
        atol=1e-6,
    )
    stats = moe_block.mlp._stat_tokens
    assert stats is not None and int(stats) == int(mask.sum())


@needs_cast_once
def test_cast_once_matches_plain_autocast() -> None:
    """Under bf16 autocast, cast-once gives plain autocast's outputs and gradients.

    The experts are ``nn.Linear`` (converted by the caster); the router is an fp32
    parameter the caster skips.
    """
    torch.manual_seed(0)
    base = MoEMlp(DIM, HIDDEN, num_experts=E, top_k=2, router_init_std=0.5)
    base.train()
    x = torch.randn(3, 10, DIM)
    results = []
    for cast in (False, True):
        moe = copy.deepcopy(base)
        caster = LinearWeightCaster(moe) if cast else None
        if caster is not None:
            caster.begin_step()
            assert len(caster.masters) == 4 * E  # experts only, not the router
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = moe(x)
        out.float().square().sum().backward()
        if caster is not None:
            caster.collect_grads()
            caster.end_step()
        results.append((out.detach(), {n: p.grad for n, p in moe.named_parameters()}))
    (o0, g0), (o1, g1) = results
    torch.testing.assert_close(o1, o0, rtol=0, atol=0)
    for n in g0:
        torch.testing.assert_close(g1[n], g0[n], rtol=0, atol=0, msg=n)


def test_upcycle_state_dict_keys_and_noise() -> None:
    """Dense keys of MoE layers are replaced by expert copies (+ the fresh router)."""
    dense = {
        "enc.blocks.0.mlp.fc1.weight": torch.randn(HIDDEN, DIM),
        "enc.blocks.0.mlp.fc1.bias": torch.randn(HIDDEN),
        "enc.blocks.0.mlp.fc2.weight": torch.randn(DIM, HIDDEN),
        "enc.blocks.0.mlp.fc2.bias": torch.randn(DIM),
        "enc.blocks.0.norm2.weight": torch.randn(DIM),
    }
    moe = MoEMlp(DIM, HIDDEN, num_experts=3, top_k=2)
    model_sd = {f"enc.blocks.0.mlp.{k}": v for k, v in moe.state_dict().items()}
    model_sd["enc.blocks.0.norm2.weight"] = torch.zeros(DIM)
    out = upcycle_state_dict(dense, model_sd)
    assert set(out) == set(model_sd)
    for e in range(3):
        torch.testing.assert_close(
            out[f"enc.blocks.0.mlp.experts.{e}.fc1.weight"],
            dense["enc.blocks.0.mlp.fc1.weight"],
        )
    torch.testing.assert_close(out["enc.blocks.0.mlp.router"], moe.router.detach())
    noisy = upcycle_state_dict(dense, model_sd, noise_std=0.01)
    a = noisy["enc.blocks.0.mlp.experts.0.fc1.weight"]
    b = noisy["enc.blocks.0.mlp.experts.1.fc1.weight"]
    assert not torch.equal(a, b)
    rel = (a - dense["enc.blocks.0.mlp.fc1.weight"]).norm() / a.norm()
    assert 0.003 < rel < 0.03


def _grads(m: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def test_grouped_dispatch_matches_loop_under_bf16() -> None:
    """The sync-free grouped-GEMM path == the loop path (bf16 autocast), padding too."""
    torch.manual_seed(0)
    base = MoEMlp(DIM, HIDDEN, num_experts=E, top_k=2, router_init_std=0.5)
    base.train()
    x = torch.randn(3, 10, DIM)
    mask = torch.rand(3, 10) > 0.3
    res = []
    for dispatch in ("loop", "grouped"):
        moe = copy.deepcopy(base)
        moe.dispatch = dispatch
        xi = x.clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = moe(xi, token_mask=mask)
        (out.float() * torch.linspace(-1, 1, DIM)).sum().backward()
        res.append((out.detach().float(), xi.grad, _grads(moe), moe._stat_load.clone()))
    (o0, gx0, g0, l0), (o1, gx1, g1, l1) = res
    assert (o1[~mask] == 0).all()
    torch.testing.assert_close(o1, o0, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gx1, gx0, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(l1, l0)
    assert g1.keys() == g0.keys()
    for n in g0:
        err = (g1[n].float() - g0[n].float()).norm() / g0[n].float().norm().clamp(
            min=1e-12
        )
        assert err < 2e-2, f"{n}: {err:.2e}"


def test_grouped_identical_experts_equal_dense_bf16() -> None:
    """Grouped path, upcycled: equals the dense MLP up to bf16 rounding."""
    torch.manual_seed(0)
    dense = Mlp(DIM, HIDDEN)
    moe = _upcycled(dense)
    moe.dispatch = "grouped"
    x = torch.randn(2, 9, DIM)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        want = dense(x).float()
        got = moe(x).float()
    torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)


@needs_cast_once
def test_grouped_cast_once_matches_plain_autocast() -> None:
    """Grouped path: cast-once copies give exactly the plain-autocast gradients."""
    torch.manual_seed(0)
    base = MoEMlp(DIM, HIDDEN, num_experts=E, top_k=2, router_init_std=0.5)
    base.dispatch = "grouped"
    base.train()
    x = torch.randn(3, 10, DIM)
    results = []
    for cast in (False, True):
        moe = copy.deepcopy(base)
        caster = LinearWeightCaster(moe) if cast else None
        if caster is not None:
            caster.begin_step()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = moe(x)
        out.float().square().sum().backward()
        if caster is not None:
            caster.collect_grads()
            caster.end_step()
        results.append((out.detach(), {n: p.grad for n, p in moe.named_parameters()}))
    (o0, g0), (o1, g1) = results
    torch.testing.assert_close(o1, o0, rtol=0, atol=0)
    for n in g0:
        assert g1[n] is not None, n
        torch.testing.assert_close(g1[n], g0[n], rtol=0, atol=0, msg=n)
