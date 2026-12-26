"""Tests for skipping the optimizer step on a non-finite loss in OlmoEarthTrainModule."""

import copy
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModule


class _CountHostSyncs(TorchDispatchMode):
    """Counts reads of tensor values on the host (each one a sync on GPU)."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None) -> Any:  # type: ignore[no-untyped-def]
        """Count _local_scalar_dense calls, then run the op."""
        if func is torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


def _train_module(model: nn.Module) -> LatentMIMTrainModule:
    """A train module with only the state that _backward and optim_step use."""
    tm = LatentMIMTrainModule.__new__(LatentMIMTrainModule)
    tm.model = model
    tm._params = list(model.parameters())
    tm.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tm.scheduler = None
    tm.max_grad_norm = 1.0
    tm._replicate_grad_sync = False
    tm._trainer = MagicMock()
    return tm


@pytest.mark.parametrize("bad_microbatch", [None, 0, 1])
def test_non_finite_loss_skips_optimizer_step(bad_microbatch: int | None) -> None:
    """A NaN loss in any microbatch skips the step, even when its gradients are finite."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    tm = _train_module(model)
    weights_before = [p.detach().clone() for p in model.parameters()]

    tm.zero_grads()
    for microbatch_idx in range(2):
        loss = model(torch.randn(3, 4)).square().mean()
        if microbatch_idx == bad_microbatch:
            # Adding NaN leaves the gradients finite, so only _backward can catch it.
            loss = loss + float("nan")
        tm._backward(loss, microbatch_idx)
    tm.optim_step()

    skipped = bad_microbatch is not None
    for weight, weight_before in zip(model.parameters(), weights_before):
        assert torch.equal(weight, weight_before) == skipped
    tm._trainer.record_metric.assert_any_call(
        "non-finite step skipped", float(skipped), reduce_type=None, namespace="optim"
    )


@pytest.mark.parametrize("bad_microbatch", [None, 0, 1])
def test_fused_optimizer_skips_without_host_sync(bad_microbatch: int | None) -> None:
    """A fused optimizer skips on the device: no host sync, weights and state untouched."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    tm = _train_module(model)
    tm.optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, fused=True)
    weights_before = [p.detach().clone() for p in model.parameters()]

    tm.zero_grads()
    with _CountHostSyncs() as syncs:
        for microbatch_idx in range(2):
            loss = model(torch.randn(3, 4)).square().mean()
            if microbatch_idx == bad_microbatch:
                loss = loss + float("nan")
            tm._backward(loss, microbatch_idx)
        tm.optim_step()

    assert syncs.count == 0
    skipped = bad_microbatch is not None
    for weight, weight_before in zip(model.parameters(), weights_before):
        assert torch.equal(weight, weight_before) == skipped
    steps = [tm.optimizer.state[p]["step"].item() for p in model.parameters()]
    assert steps == [0.0 if skipped else 1.0] * len(steps)
    recorded = [
        call.args[1]
        for call in tm._trainer.record_metric.call_args_list
        if call.args[0] == "non-finite step skipped"
    ]
    assert [float(value) for value in recorded] == [float(skipped)]


def test_fused_optimizer_step_matches_plain_step() -> None:
    """On finite gradients the found_inf path updates exactly like a plain fused step."""
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    reference = copy.deepcopy(model)
    tm = _train_module(model)
    tm.optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.1, weight_decay=0.02, fused=True
    )
    reference_optimizer = torch.optim.AdamW(
        reference.parameters(), lr=0.1, weight_decay=0.02, fused=True
    )

    for _ in range(3):
        x = torch.randn(3, 4)
        tm.zero_grads()
        tm._backward(model(x).square().mean(), 0)
        tm.optim_step()
        reference_optimizer.zero_grad(set_to_none=True)
        reference(x).square().mean().backward()
        nn.utils.clip_grad_norm_(reference.parameters(), tm.max_grad_norm)
        reference_optimizer.step()

    for param, reference_param in zip(model.parameters(), reference.parameters()):
        assert torch.equal(param, reference_param)
