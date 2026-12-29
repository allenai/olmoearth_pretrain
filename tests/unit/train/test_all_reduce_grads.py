"""Tests for the replicated-data-parallel gradient all-reduce in OlmoEarthTrainModule."""

import copy
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from olmoearth_pretrain.train.cast_once import LinearWeightCaster
from olmoearth_pretrain.train.train_module import train_module as train_module_mod
from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModule

WORLD_SIZE = 2


@pytest.fixture
def gloo_group(tmp_path: Path) -> Generator[None, None, None]:
    """A single-process gloo group; get_world_size is patched to WORLD_SIZE."""
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        with patch.object(train_module_mod, "get_world_size", return_value=WORLD_SIZE):
            yield
    finally:
        dist.destroy_process_group()


def _model() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(8, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 4)
    )
    model[1].bias.requires_grad_(False)
    return model


def _backward(model: nn.Module, step: int, num_microbatches: int) -> None:
    g = torch.Generator().manual_seed(step)
    for _ in range(num_microbatches):
        x = torch.randn(5, 8, generator=g)
        (model(x).square().mean() / num_microbatches).backward()


@pytest.mark.parametrize("num_microbatches", [1, 2])
def test_all_reduce_grads_matches_in_place_mean(
    gloo_group: None, num_microbatches: int
) -> None:
    """Gradients, clipping and fused AdamW steps match an in-place mean of the grads."""
    model = _model()
    ref = copy.deepcopy(model)
    tm = LatentMIMTrainModule.__new__(LatentMIMTrainModule)
    tm.model = model
    tm.world_mesh = None
    tm._params = list(model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=0.1, fused=True)
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=0.1, fused=True)

    for step in range(3):
        _backward(model, step, num_microbatches)
        _backward(ref, step, num_microbatches)
        tm._all_reduce_grads()
        ref_params = [p for p in ref.parameters() if p.grad is not None]
        for p in ref_params:
            p.grad.div_(WORLD_SIZE)
        for p, rp in zip(model.parameters(), ref.parameters()):
            assert (p.grad is None) == (rp.grad is None)
            if p.grad is not None:
                assert torch.equal(p.grad, rp.grad)

        norm = tm._total_grad_norm()
        nn.utils.clip_grads_with_norm_(tm._params, 0.01, norm)
        ref_norm = nn.utils.get_total_norm([p.grad for p in ref_params])
        nn.utils.clip_grads_with_norm_(ref_params, 0.01, ref_norm)
        assert torch.equal(norm, ref_norm)

        opt.step()
        ref_opt.step()
        opt.zero_grad(set_to_none=True)
        ref_opt.zero_grad(set_to_none=True)
        for p, rp in zip(model.parameters(), ref.parameters()):
            assert torch.equal(p, rp)


class _CastOnceToy(nn.Module):
    """Linears on the cast-once path, a LayerNorm off it, a frozen and an unused one."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(8, 16)
        self.norm = nn.LayerNorm(16)
        self.b = nn.Linear(16, 4)
        self.frozen = nn.Linear(16, 16)
        self.frozen.requires_grad_(False)
        self.unused = nn.Linear(16, 16)  # no gradient: must stay None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            h = self.frozen(self.norm(self.a(x)))
            y = self.b(h)
        return y.float().square().mean()


def _cast_once_module(model: nn.Module, in_place: bool) -> LatentMIMTrainModule:
    tm = LatentMIMTrainModule.__new__(LatentMIMTrainModule)
    tm.model = model
    tm.world_mesh = None
    tm._params = list(model.parameters())
    tm.weight_caster = LinearWeightCaster(model, dtype=torch.bfloat16)
    tm.in_place_grad_sync = in_place
    tm.optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, fused=True)
    return tm


@pytest.mark.parametrize("num_microbatches", [1, 2])
def test_in_place_grad_sync_matches_copying_sync(
    gloo_group: None, num_microbatches: int
) -> None:
    """The in-place sync matches the copying sync.

    Reducing the cast-once buffer in place gives the copying sync's gradients exactly,
    and its norm, clip and AdamW steps to float rounding.
    """
    torch.manual_seed(0)
    model = _CastOnceToy()
    ref = copy.deepcopy(model)
    tm = _cast_once_module(model, in_place=True)
    ref_tm = _cast_once_module(ref, in_place=False)
    caster = tm.weight_caster
    assert caster is not None

    for step in range(3):
        for module in (tm, ref_tm):
            assert module.weight_caster is not None
            module.weight_caster.begin_step()
            g = torch.Generator().manual_seed(step)
            for _ in range(num_microbatches):
                x = torch.randn(5, 8, generator=g)
                (module.model(x) / num_microbatches).backward()
                module.weight_caster.collect_grads()
            module.weight_caster.end_step()
            module._all_reduce_grads()

        # The cast-once buffer was reduced where it is, not copied.
        assert tm._grad_flats is not None and tm._grad_flats[0] is caster._grad32
        assert model.a.weight.grad is not None
        assert model.a.weight.grad.data_ptr() == caster._grad32.data_ptr()
        for p, rp in zip(model.parameters(), ref.parameters(), strict=True):
            assert (p.grad is None) == (rp.grad is None)
            if p.grad is not None:
                assert torch.equal(p.grad, rp.grad)
        assert model.unused.weight.grad is None

        norm, ref_norm = tm._total_grad_norm(), ref_tm._total_grad_norm()
        torch.testing.assert_close(norm, ref_norm, rtol=1e-6, atol=0)
        # A limit below the norm, so the clip scales the gradients.
        tm._clip_grads(0.01, norm)
        ref_tm._clip_grads(0.01, ref_norm)
        for p, rp in zip(model.parameters(), ref.parameters(), strict=True):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, rp.grad, rtol=1e-5, atol=0)

        tm.optimizer.step()
        ref_tm.optimizer.step()
        tm.zero_grads()
        ref_tm.zero_grads()
        assert tm._grad_flats is None
        for p, rp in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p, rp, rtol=1e-5, atol=1e-7)
