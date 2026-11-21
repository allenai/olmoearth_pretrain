"""Tests for LoRA on linear layers."""

import torch
from torch import nn

from olmoearth_pretrain.nn.lora import LoRALinear, apply_lora, set_lora_enabled


def test_fresh_lora_is_identity_and_keeps_names() -> None:
    """A fresh LoRA changes no output, keeps weight/bias names, and can be switched off."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    x = torch.randn(3, 8)
    ref = model(x)
    keys = set(model.state_dict())
    assert apply_lora(model, rank=2, alpha=4, targets=["0", "2"]) == 2
    assert isinstance(model[0], LoRALinear)
    assert keys <= set(model.state_dict())
    torch.testing.assert_close(model(x), ref)
    with torch.no_grad():
        model[0].lora_B.add_(0.1)
    assert not torch.allclose(model(x), ref)
    set_lora_enabled(model, False)
    torch.testing.assert_close(model(x), ref)
