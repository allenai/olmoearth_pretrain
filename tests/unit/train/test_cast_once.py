"""Cast-once Linear weights give the same outputs and gradients as plain autocast."""

import copy

import torch
from torch import nn

from olmoearth_pretrain.train.cast_once import LinearWeightCaster


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(8, 16)
        self.norm = nn.LayerNorm(16)
        self.b = nn.Linear(16, 16, bias=False)
        self.frozen = nn.Linear(16, 16)
        self.frozen.requires_grad_(False)
        self.head = nn.Linear(16, 4)  # also called outside autocast
        self.tied = nn.Linear(16, 16)
        self.tied.weight = self.b.weight  # one parameter in two Linears
        self.unused = nn.Linear(16, 16)  # no gradient: must stay None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            h = self.norm(self.a(x))
            h = self.b(h) + self.b(h * 0.5)  # same weight used twice
            h = self.tied(h) + self.frozen(h)
            y = self.head(h)
        # fp32 section, as in the train module's loss block
        return y.float().square().mean() + self.head(h.float()).mean()


def _grads(model: nn.Module) -> dict[str, torch.Tensor | None]:
    return {
        n: (p.grad.clone() if p.grad is not None else None)
        for n, p in model.named_parameters()
    }


def test_cast_once_matches_autocast() -> None:
    """Bit-identical loss and gradients over two microbatches and two steps.

    Exception: a Linear also called outside autocast matches to rounding only.
    """
    torch.manual_seed(0)
    ref = _Toy()
    test = copy.deepcopy(ref)
    caster = LinearWeightCaster(test)
    opt_ref = torch.optim.SGD(ref.parameters(), lr=0.1)
    opt_test = torch.optim.SGD(test.parameters(), lr=0.1)

    for step in range(2):
        xs = [torch.randn(5, 8) for _ in range(2)]
        caster.begin_step()
        for x in xs:
            loss_ref = ref(x)
            loss_ref.backward()
            loss_test = test(x)
            loss_test.backward()
            caster.collect_grads()
            assert torch.equal(loss_ref, loss_test), step
        caster.end_step()

        g_ref, g_test = _grads(ref), _grads(test)
        assert g_ref.keys() == g_test.keys()
        for name in g_ref:
            a, b = g_ref[name], g_test[name]
            assert (a is None) == (b is None), name
            if a is not None:
                assert b is not None
                assert a.dtype == b.dtype == torch.float32, name
                if name.startswith("head."):
                    # Used inside and outside autocast: the fp32 and bf16-path
                    # gradients are summed in a different order (rounding only).
                    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
                    # Step both models with the same gradient, so the next step
                    # starts from identical weights.
                    test_grad = test.get_parameter(name).grad
                    assert test_grad is not None
                    test_grad.copy_(a)
                else:
                    assert torch.equal(a, b), name
        opt_ref.step()
        opt_test.step()
        opt_ref.zero_grad(set_to_none=True)
        opt_test.zero_grad(set_to_none=True)


def test_inactive_caster_uses_fp32_weights() -> None:
    """Outside a train step (e.g. evals) the stock forward runs on the masters."""
    torch.manual_seed(0)
    ref = _Toy()
    test = copy.deepcopy(ref)
    LinearWeightCaster(test)
    x = torch.randn(3, 8)
    with torch.no_grad():
        assert torch.equal(ref(x), test(x))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(ref.a(x), test.a(x))
