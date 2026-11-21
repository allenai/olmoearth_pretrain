"""LoRA for the encoder's linear layers.

``LoRALinear`` is an ``nn.Linear`` with a low-rank update ``(alpha / rank) * B A`` added to
its output. It keeps the wrapped layer's ``weight`` and ``bias`` names, so released
weights load into it unchanged; ``lora_A`` and ``lora_B`` are new (B starts at zero, so a
fresh LoRA leaves the model exactly as loaded).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from olmoearth_pretrain.config import Config


class LoRALinear(nn.Linear):
    """nn.Linear plus a rank-``rank`` update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        """Take over ``base``'s weight and bias and add zero-initialised LoRA factors."""
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.rank, self.scale = rank, alpha / rank
        self.lora_A = nn.Parameter(
            torch.empty(rank, self.in_features, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Base output plus the scaled low-rank update (when enabled)."""
        out = F.linear(x, self.weight, self.bias)
        if self.enabled:
            out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out


def apply_lora(module: nn.Module, rank: int, alpha: float, targets: list[str]) -> int:
    """Replace every nn.Linear in ``module`` whose attribute name is in ``targets``; returns the count."""
    count = 0
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and type(child) is nn.Linear:
                setattr(parent, name, LoRALinear(child, rank, alpha))
                count += 1
    return count


def set_lora_enabled(module: nn.Module, enabled: bool) -> None:
    """Turn every LoRA update in ``module`` on or off (off: the weights as loaded)."""
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled


@dataclass
class LoRAConfig(Config):
    """LoRA on the encoder's transformer blocks.

    Args:
        rank: Rank of each update.
        alpha: Scale numerator (the update is multiplied by alpha / rank).
        targets: Attribute names of the linear layers to adapt (attention q, k, v, proj
            and the MLP's fc1, fc2).
    """

    rank: int = 16
    alpha: float = 32.0
    targets: list[str] = field(
        default_factory=lambda: ["q", "k", "v", "proj", "fc1", "fc2"]
    )
