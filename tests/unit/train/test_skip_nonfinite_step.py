"""Tests for skipping the optimizer step on a non-finite loss in OlmoEarthTrainModule."""

from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from olmoearth_pretrain.train.train_module.latent_mim import LatentMIMTrainModule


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
