"""Debug variant of arm K (``rc_ps4_txattn4.py``): logs the 12 largest per-parameter gradient norms.

Rank 0 prints them (before clipping) on the first 30 optimizer steps. Used to find the source
of K's step-1 grad-norm spike (2.9e9 at step 1 in the 400-step smoke, decaying to ~10 by step 100).
"""

import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rc_ps4_tokens import model_config_builder, run_mode  # noqa: E402

from olmoearth_pretrain.train.train_module.train_module import (  # noqa: E402
    OlmoEarthTrainModule,
)

build_model_config = model_config_builder("txattn")

_orig_clip = OlmoEarthTrainModule._clip_grad_norm
_calls = [0]


def _logged_clip(self, max_grad_norm, *args, **kwargs):  # type: ignore[no-untyped-def]
    _calls[0] += 1
    if _calls[0] <= 30:
        norms = []
        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            n = p.grad.detach().float().norm()
            if isinstance(n, DTensor):
                n = n.full_tensor()
            norms.append((n.item(), name))
        if not dist.is_initialized() or dist.get_rank() == 0:
            norms.sort(reverse=True)
            top = ", ".join(f"{name}={v:.4g}" for v, name in norms[:12])
            print(f"GRADLOG step {_calls[0]}: {top}", flush=True)
    return _orig_clip(self, max_grad_norm, *args, **kwargs)


OlmoEarthTrainModule._clip_grad_norm = _logged_clip  # type: ignore[method-assign]

if __name__ == "__main__":
    torch.set_printoptions(precision=4)
    run_mode("txattn")
