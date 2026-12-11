"""R12 check: does the compiled supervision loss match the eager one on real batches?

``compile_model_forward`` compiles ``compute_supervision_loss`` with the rest of the
forward. An earlier compiled run died with a CUDA illegal memory access in the
class lookup's fused kernel (``triton_red_fused_abs_argmin_select_sub``). Its likely
cause, size-oblivious guards, has been reverted, but Inductor kernels have no bounds
checks, so a wrong index could also go unnoticed.

This trains the RC recipe eagerly (pass ``--train_module.compile_model=false
--train_module.compile_model_forward=false``) and, at every supervision-loss call,
also runs the loss compiled as the train module compiles it (``dynamic=True``, no
tiling analysis) on clones of the same predictions and batch. Per call it logs one
``R12`` line comparing the total and per-modality losses, the gradients with respect
to the predictions, and the class indices of every classification modality (the
lookup that crashed, compiled on its own). Training uses the eager values.
"""

import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rc_ld1_pixtgt_offset_pix512 as rc  # noqa: E402

from olmoearth_pretrain.nn import supervision_head as sh  # noqa: E402
from olmoearth_pretrain.train.train_module import latent_mim  # noqa: E402

logger = logging.getLogger(__name__)

_OPTIONS = {"triton.coalesce_tiling_analysis": False}
_eager_loss = sh.compute_supervision_loss
_compiled_loss = torch.compile(_eager_loss, dynamic=True, options=_OPTIONS)


def _class_indices(
    raw_target: torch.Tensor, class_values: torch.Tensor
) -> torch.Tensor:
    """The class lookup of ``_classification_loss``."""
    class_values = class_values.to(dtype=raw_target.dtype)
    target_vals = raw_target[..., 0]
    distances = (target_vals.unsqueeze(-1) - class_values).abs()
    return distances.argmin(dim=-1)


_compiled_indices = torch.compile(_class_indices, dynamic=True, options=_OPTIONS)
_calls = 0
_worst = {"loss_rel": 0.0, "grad_rel": 0.0, "index_mismatches": 0}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp(min=1e-12))


def _loss_and_grads(fn, preds, batch, head):  # noqa: ANN001, ANN202
    leaves = {k: v.detach().clone().requires_grad_() for k, v in preds.items()}
    total, per_modality = fn(leaves, batch, head)
    grads = torch.autograd.grad(total, list(leaves.values()), allow_unused=True)
    return total.detach(), per_modality, dict(zip(leaves, grads))


def _checked_supervision_loss(predictions, batch, supervision_head):  # noqa: ANN001, ANN202
    global _calls
    _calls += 1
    with torch.enable_grad():
        e_total, e_per, e_grads = _loss_and_grads(
            _eager_loss, predictions, batch, supervision_head
        )
        c_total, c_per, c_grads = _loss_and_grads(
            _compiled_loss, predictions, batch, supervision_head
        )
    loss_rel = max([_rel(c_total, e_total)] + [_rel(c_per[k], e_per[k]) for k in e_per])
    grad_rel = max(
        (
            float("inf") if c_grads[k] is None else _rel(c_grads[k], g)
            for k, g in e_grads.items()
            if g is not None
        ),
        default=0.0,
    )
    mismatches = 0
    for name, cfg in supervision_head.modality_configs.items():
        raw = getattr(batch, name, None)
        if raw is None or cfg.task_type != sh.SupervisionTaskType.CLASSIFICATION:
            continue
        values = supervision_head.get_class_values(name)
        mismatches += int(
            (_compiled_indices(raw, values) != _class_indices(raw, values)).sum()
        )
    _worst["loss_rel"] = max(_worst["loss_rel"], loss_rel)
    _worst["grad_rel"] = max(_worst["grad_rel"], grad_rel)
    _worst["index_mismatches"] += mismatches
    shapes = {k: tuple(v.shape) for k, v in predictions.items()}
    logger.info(
        "R12 call %d: loss rel diff %.3g, grad rel diff %.3g, index mismatches %d; "
        "worst so far %s; shapes %s",
        _calls,
        loss_rel,
        grad_rel,
        mismatches,
        _worst,
        shapes,
    )
    return _eager_loss(predictions, batch, supervision_head)


latent_mim.compute_supervision_loss = _checked_supervision_loss

if __name__ == "__main__":
    torch._dynamo.config.recompile_limit = 64
    rc.run()
