"""Cast ``nn.Linear`` weights to the autocast dtype once per train step.

Under ``torch.autocast`` every ``nn.Linear`` casts its fp32 weight and bias to bf16 on
each forward (one kernel per tensor), and the backward casts each bf16 weight
gradient back to fp32 (another kernel per tensor). The step is bound by CPU kernel
launches, so these ~2 launches per parameter matter more than their arithmetic.

:class:`LinearWeightCaster` keeps the fp32 parameters as the masters (optimizer,
checkpoints, EMA and evals all see them unchanged) and adds one flat bf16 buffer
holding a copy of every ``nn.Linear`` weight and bias:

* :meth:`LinearWeightCaster.begin_step` refreshes the whole buffer with one
  concatenate and one cast, and turns the bf16 path on.
* While on, a Linear called under autocast with the same dtype runs
  ``F.linear(x, w_bf16, b_bf16)``; autocast still casts ``x`` as before, and the
  weights are already in the target dtype so it casts nothing else. Outside autocast
  (e.g. the fp32 loss section), or while off, the stock ``nn.Linear.forward`` runs.
* :meth:`LinearWeightCaster.collect_grads` (after each backward) concatenates the
  bf16 weight gradients, casts them to fp32 in one kernel, and hands each master a
  view of that buffer as its gradient (adding if the master already has one, e.g.
  from a Linear also called outside autocast). Later microbatches of the same step
  add their gradients to the masters tensor by tensor.
  :meth:`LinearWeightCaster.end_step` turns the bf16 path off, so evals and
  anything outside the train step use the stock forward.

Results match plain autocast: the forward uses the same bf16 values (autocast's
cast of the fp32 weight), and each fp32 gradient is the same bf16 gradient cast to
fp32. (A Linear called both inside and outside autocast in one step matches only to
rounding: its fp32 gradient pieces are summed in a different order.) Only
``type(m) is nn.Linear`` modules are converted. A master whose storage is replaced
(``p.data = ...``) is picked up at the next :meth:`LinearWeightCaster.begin_step`.
"""

from __future__ import annotations

import logging
import types

import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger(__name__)

_ATTR = "_oe_cast_once"


def _cast_once_linear_forward(self: nn.Linear, x: Tensor) -> Tensor:
    state = getattr(self, _ATTR)
    caster: LinearWeightCaster = state[0]
    if caster.active:
        device_type = x.device.type
        if (
            torch.is_autocast_enabled(device_type)
            and torch.get_autocast_dtype(device_type) == caster.dtype
        ):
            return F.linear(x, state[1], state[2])
    return F.linear(x, self.weight, self.bias)


class LinearWeightCaster:
    """One bf16 copy of every ``nn.Linear`` weight, refreshed once per train step."""

    def __init__(self, model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> None:
        """Convert every ``nn.Linear`` in ``model`` to use the per-step copies."""
        self.dtype = dtype
        self.active = False

        linears = [m for m in model.modules() if type(m) is nn.Linear]
        masters: list[nn.Parameter] = []
        index: dict[int, int] = {}
        for m in linears:
            for p in (m.weight, m.bias):
                if p is not None and id(p) not in index:
                    if p.dtype != torch.float32:
                        raise ValueError(
                            f"cast-once expects fp32 Linear parameters, got {p.dtype}"
                        )
                    index[id(p)] = len(masters)
                    masters.append(p)
        self.masters = masters
        self._copies: list[Tensor] = []
        self._grad_params: list[nn.Parameter] = []
        self._grad_copies: list[Tensor] = []
        if not masters:
            return

        device = masters[0].device
        total = sum(p.numel() for p in masters)
        self._flat = torch.empty(total, dtype=dtype, device=device)
        self._stage = torch.empty(total, dtype=torch.float32, device=device)
        self._master_views, self._master_ptrs = self._flat_master_views()
        offset = 0
        for p in masters:
            n = p.numel()
            copy = self._flat[offset : offset + n].view_as(p)
            copy.requires_grad_(p.requires_grad)
            self._copies.append(copy)
            offset += n

        # Gradient buffers, laid out over the trainable masters only.
        self._grad_params = [p for p in masters if p.requires_grad]
        self._grad_copies = [
            c for p, c in zip(masters, self._copies, strict=True) if p.requires_grad
        ]
        grad_total = sum(p.numel() for p in self._grad_params)
        self._grad16 = torch.empty(grad_total, dtype=dtype, device=device)
        self._grad32 = torch.empty(grad_total, dtype=torch.float32, device=device)
        # Stand-ins for Linears that got no gradient this pass (e.g. the patch
        # embedding of a modality missing from the batch), so the concatenate keeps
        # a fixed layout. Their masters keep ``grad=None``.
        zeros16 = torch.zeros(grad_total, dtype=dtype, device=device)
        self._grad32_views: list[Tensor] = []
        self._zero16_views: list[Tensor] = []
        offset = 0
        for p in self._grad_params:
            n = p.numel()
            self._grad32_views.append(self._grad32[offset : offset + n].view_as(p))
            self._zero16_views.append(zeros16[offset : offset + n])
            offset += n
        self._grad32_in_use = False

        for m in linears:
            w = self._copies[index[id(m.weight)]]
            b = self._copies[index[id(m.bias)]] if m.bias is not None else None
            setattr(m, _ATTR, (self, w, b))
            m.forward = types.MethodType(_cast_once_linear_forward, m)  # type: ignore[method-assign]
        logger.info(
            "cast-once: %d Linear modules, %d parameters (%.1fM values) in one %s buffer",
            len(linears),
            len(masters),
            total / 1e6,
            dtype,
        )

    def _flat_master_views(self) -> tuple[list[Tensor], list[int]]:
        views = [p.detach().view(-1) for p in self.masters]
        return views, [p.data_ptr() for p in self.masters]

    @torch.no_grad()
    def begin_step(self) -> None:
        """Refresh the copies from the fp32 masters and enable the bf16 path."""
        if self._copies:
            if [p.data_ptr() for p in self.masters] != self._master_ptrs:
                # A master's storage was replaced (not updated in place).
                self._master_views, self._master_ptrs = self._flat_master_views()
            torch.cat(self._master_views, out=self._stage)
            self._flat.copy_(self._stage)
        self._grad32_in_use = False
        self.active = True

    def end_step(self) -> None:
        """Disable the bf16 path (call after the last :meth:`collect_grads`)."""
        self.active = False

    def grad_buffer(self) -> tuple[Tensor, list[tuple[nn.Parameter, Tensor]]] | None:
        """The fp32 gradient buffer and its per-master views, if this step filled it.

        Masters whose gradient is its view can be reduced in the buffer itself.
        Positions of masters that got no gradient hold zeros (the stand-ins of
        :meth:`collect_grads`).
        """
        if not self._grad32_in_use:
            return None
        return self._grad32, list(
            zip(self._grad_params, self._grad32_views, strict=True)
        )

    @torch.no_grad()
    def collect_grads(self) -> None:
        """Move the bf16 weight gradients onto the fp32 masters.

        Call after every backward, so gradients accumulate across microbatches in
        fp32 on the masters, as they do under plain autocast.
        """
        copies = self._grad_copies
        grads = [c.grad for c in copies]
        if not any(g is not None for g in grads):
            return
        if self._grad32_in_use:
            # Later microbatch: accumulate onto the masters tensor by tensor.
            for p, g in zip(self._grad_params, grads, strict=True):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad = g.to(torch.float32)
                else:
                    p.grad.add_(g)
        else:
            # Common case: one concatenate and one cast, then the masters' gradients
            # are views of the fp32 buffer (it is reused next step, after the
            # optimizer has consumed and dropped these gradients).
            torch.cat(
                [
                    z if g is None else g.view(-1)
                    for g, z in zip(grads, self._zero16_views, strict=True)
                ],
                out=self._grad16,
            )
            self._grad32.copy_(self._grad16)
            for p, g, view in zip(
                self._grad_params, grads, self._grad32_views, strict=True
            ):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad = view
                else:
                    p.grad.add_(view)
            self._grad32_in_use = True
        for c in copies:
            c.grad = None
