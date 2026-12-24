"""Mixture-of-experts MLP for the encoder blocks (sparse upcycling of a dense ViT).

:class:`MoEMlp` replaces a block's dense :class:`~olmoearth_pretrain.nn.attention.Mlp`
with ``num_experts`` experts of the same shape and a top-``k`` token router:

* Router: fp32 ``Linear(dim -> E)`` (no bias), softmax over experts; each token goes
  to its top-k experts, with the top-k probabilities renormalized to sum to 1 as the
  gates. The router weight is a plain ``nn.Parameter`` (not ``nn.Linear``), so
  ``cast_linear_weights_once`` leaves it in fp32; the experts are ordinary ``Mlp``
  modules whose ``nn.Linear`` layers the caster converts like any other.
* Dispatch: the (token, slot) assignments are sorted by expert, gathered once, split
  by expert (one host sync per layer for the split sizes), run expert by expert, and
  combined back in fp32 with the gates. Every expert runs every forward, also on zero
  tokens, so every expert parameter gets a (possibly zero) gradient on every rank: the
  replicated-DDP all-reduce concatenates the gradients that exist, so a rank where an
  expert got no tokens must still produce one.
* Padding: with ``token_mask`` (``[B, N]``, True = real token; the encoder's
  ``attn_mask`` in training), padded tokens are neither routed nor counted.
* Losses: the Switch load-balancing loss ``E * sum_e f_e * P_e`` (``f_e`` = fraction
  of assignments to expert ``e``, ``P_e`` = mean router probability) and the router
  z-loss ``mean(logsumexp(logits)^2)``, over the real tokens of this forward. They are
  not returned: :class:`_AttachAuxLoss` hooks ``weight * loss`` onto the layer's output
  so its gradient enters during the backward of the main loss (Megatron's
  ``MoEAuxLossAutoScaler``). That keeps them correct under the chunked forward
  (``train/chunked_forward.py``), whose graph-building forward runs inside the
  backward. The gradient is scaled by :func:`moe_aux_scale` (the train module sets
  ``1 / num_microbatches``; the chunked forward multiplies by ``1 / num_chunks``).
* Stats for logging (load per expert, losses) accumulate on the module during
  grad-enabled training forwards and are read and reset by :func:`pop_moe_metrics`.

Upcycling (:func:`upcycle_state_dict`): every expert starts as a copy of the dense MLP
(optionally with multiplicative noise), the router near uniform. With identical experts
the top-k mixture with renormalized gates equals the dense MLP exactly, so the
upcycled model reproduces the dense model at step 0; the experts diverge because each
receives the gradients of different tokens.
"""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from olmoearth_pretrain.config import Config

logger = logging.getLogger(__name__)

# Gradient scale applied to the attached aux losses (see module docstring).
_AUX_SCALE: list[float] = [1.0]


def set_moe_aux_scale(scale: float) -> None:
    """Set the global aux-loss gradient scale (e.g. ``1 / num_microbatches``)."""
    _AUX_SCALE[0] = float(scale)


def get_moe_aux_scale() -> float:
    """The current global aux-loss gradient scale."""
    return _AUX_SCALE[0]


@contextlib.contextmanager
def moe_aux_scale(factor: float) -> Generator[None, None, None]:
    """Multiply the aux-loss gradient scale by ``factor`` inside the block."""
    old = _AUX_SCALE[0]
    _AUX_SCALE[0] = old * factor
    try:
        yield
    finally:
        _AUX_SCALE[0] = old


class _AttachAuxLoss(torch.autograd.Function):
    """Identity on ``x``; the backward also seeds ``aux`` with gradient ``scale``."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, aux: Tensor, scale: float) -> Tensor:  # type: ignore[override]
        ctx.scale = scale
        ctx.aux_shape = aux.shape
        ctx.aux_dtype = aux.dtype
        return x

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor, None]:  # type: ignore[override]
        aux_grad = torch.full(
            ctx.aux_shape, ctx.scale, dtype=ctx.aux_dtype, device=grad.device
        )
        return grad, aux_grad, None


@dataclass
class MoEConfig(Config):
    """Which encoder blocks get a mixture-of-experts MLP, and how it routes.

    Args:
        num_experts: Experts per MoE layer.
        top_k: Experts per token.
        layers: Encoder block indices with an MoE MLP (None = every block).
        aux_loss_weight: Weight of the Switch load-balancing loss (per layer).
        z_loss_weight: Weight of the router z-loss (per layer).
        router_init_std: Std of the router weight init (small = near-uniform routing).
    """

    num_experts: int = 8
    top_k: int = 2
    layers: list[int] | None = None
    aux_loss_weight: float = 0.01
    z_loss_weight: float = 0.001
    router_init_std: float = 0.002

    def validate(self, depth: int) -> None:
        """Check the config against an encoder of ``depth`` blocks."""
        if self.num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        for i in self.layer_indices(depth):
            if not 0 <= i < depth:
                raise ValueError(f"MoE layer {i} out of range for depth {depth}")

    def layer_indices(self, depth: int) -> list[int]:
        """The MoE block indices for an encoder of ``depth`` blocks."""
        return list(range(depth)) if self.layers is None else sorted(set(self.layers))


class MoEMlp(nn.Module):
    """Top-k routed mixture of ``Mlp`` experts (drop-in for the block's ``mlp``)."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        num_experts: int = 8,
        top_k: int = 2,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
        aux_loss_weight: float = 0.01,
        z_loss_weight: float = 0.001,
        router_init_std: float = 0.002,
    ) -> None:
        """Build the experts and the router (see the module docstring)."""
        super().__init__()
        from olmoearth_pretrain.nn.attention import Mlp

        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight
        self.z_loss_weight = z_loss_weight
        self.experts = nn.ModuleList(
            [
                Mlp(
                    in_features=in_features,
                    hidden_features=hidden_features,
                    act_layer=act_layer,
                    drop=drop,
                )
                for _ in range(num_experts)
            ]
        )
        self.router = nn.Parameter(torch.empty(num_experts, in_features))
        nn.init.normal_(self.router, std=router_init_std)
        self.reset_stats()

    def reset_stats(self) -> None:
        """Clear the accumulated logging stats."""
        self._stat_load: Tensor | None = None  # assignments per expert
        self._stat_tokens: Tensor | None = None  # routed tokens
        self._stat_lb: Tensor | None = None  # sum of load-balancing losses
        self._stat_z: Tensor | None = None  # sum of z-losses
        self._stat_forwards = 0

    @torch.no_grad()
    def _accumulate(
        self, counts: Tensor, n_tokens: Tensor, lb: Tensor, z: Tensor
    ) -> None:
        if self._stat_load is None:
            self._stat_load = torch.zeros_like(counts, dtype=torch.float32)
            self._stat_tokens = torch.zeros((), device=counts.device)
            self._stat_lb = torch.zeros((), device=counts.device)
            self._stat_z = torch.zeros((), device=counts.device)
        self._stat_load += counts.float()
        self._stat_tokens += n_tokens.float()
        self._stat_lb += lb.detach().float()
        self._stat_z += z.detach().float()
        self._stat_forwards += 1

    def forward(self, x: Tensor, token_mask: Tensor | None = None) -> Tensor:
        """Route each token of ``x`` (``[..., C]``) to its top-k experts.

        Args:
            x: Input tokens.
            token_mask: Optional bool mask over ``x.shape[:-1]``; False tokens
                (padding) are not routed and get a zero output.
        """
        shape = x.shape
        num_e, k = self.num_experts, self.top_k
        x2 = x.reshape(-1, shape[-1])
        n = x2.shape[0]
        device_type = x.device.type
        with torch.autocast(device_type, enabled=False):
            logits = F.linear(x2.float(), self.router.float())  # [n, E]
            probs = logits.softmax(dim=-1)
            top_p, top_e = probs.topk(k, dim=-1)  # [n, k]
            gates = top_p / top_p.sum(dim=-1, keepdim=True)
        valid = None
        if token_mask is not None:
            valid = token_mask.reshape(-1).to(torch.bool)
            # Padded tokens go to bucket E, which is never computed.
            top_e = torch.where(valid[:, None], top_e, torch.full_like(top_e, num_e))
        flat_e = top_e.reshape(-1)  # [n * k], slot-major within a token
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=num_e + 1)
        sizes = counts.tolist()  # the one host sync
        n_routed = sum(sizes[:num_e])
        order = order[:n_routed]
        token_idx = order // k
        xs = x2.index_select(0, token_idx)
        outs = []
        for e, xe in enumerate(torch.split(xs, sizes[:num_e])):
            outs.append(self.experts[e](xe))
        ys = torch.cat(outs) if len(outs) > 1 else outs[0]
        flat_gates = gates.reshape(-1).index_select(0, order)
        ys = ys.float() * flat_gates.unsqueeze(-1)
        out = torch.zeros(n, shape[-1], dtype=ys.dtype, device=ys.device)
        out = out.index_add(0, token_idx, ys)
        out = out.reshape(shape)

        if self.training and torch.is_grad_enabled():
            with torch.autocast(device_type, enabled=False):
                if valid is None:
                    n_tok = torch.tensor(float(n), device=x.device)
                    mean_p = probs.mean(dim=0)
                    z = torch.logsumexp(logits, dim=-1).square().mean()
                else:
                    vf = valid.float()
                    n_tok = vf.sum()
                    denom = n_tok.clamp(min=1.0)
                    mean_p = (probs * vf[:, None]).sum(dim=0) / denom
                    z = (torch.logsumexp(logits, dim=-1).square() * vf).sum() / denom
                frac = counts[:num_e].float() / (n_tok * k).clamp(min=1.0)
                lb = num_e * (frac * mean_p).sum()
                aux = self.aux_loss_weight * lb + self.z_loss_weight * z
            out = _AttachAuxLoss.apply(out, aux, get_moe_aux_scale())
            self._accumulate(counts[:num_e], n_tok, lb, z)
        return out


def moe_modules(model: nn.Module) -> list[tuple[str, MoEMlp]]:
    """``(name, module)`` of every :class:`MoEMlp` in ``model``."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, MoEMlp)]


def pop_moe_metrics(model: nn.Module) -> dict[str, Tensor]:
    """Logging metrics from the stats accumulated since the last call (then reset).

    Per layer ``moe/<layer>/load_<e>`` (fraction of assignments, 1/E = balanced),
    ``moe/<layer>/load_max`` (max over experts, times E), and the mean
    load-balancing and z losses over layers (``moe/lb_loss``, ``moe/z_loss``).
    """
    metrics: dict[str, Tensor] = {}
    lbs, zs = [], []
    for name, m in moe_modules(model):
        if m._stat_load is None or m._stat_forwards == 0:
            m.reset_stats()
            continue
        match = re.search(r"blocks\.(\d+)\.", name)
        layer = f"L{match.group(1)}" if match else name
        load = m._stat_load / m._stat_load.sum().clamp(min=1.0)
        for e in range(m.num_experts):
            metrics[f"moe/{layer}/load_{e}"] = load[e]
        metrics[f"moe/{layer}/load_max"] = load.max() * m.num_experts
        lbs.append(m._stat_lb / m._stat_forwards)
        zs.append(m._stat_z / m._stat_forwards)
        m.reset_stats()
    if lbs:
        metrics["moe/lb_loss"] = torch.stack(lbs).mean()
        metrics["moe/z_loss"] = torch.stack(zs).mean()
    return metrics


def upcycle_state_dict(
    state_dict: dict[str, Tensor],
    model_state_dict: dict[str, Tensor],
    noise_std: float = 0.0,
    seed: int = 0,
) -> dict[str, Tensor]:
    """Expand a dense state dict to an MoE model's keys (sparse upcycling).

    For every ``<prefix>.mlp.experts.<e>.<param>`` key of ``model_state_dict`` whose
    dense ``<prefix>.mlp.<param>`` is in ``state_dict``, the expert gets a copy of the
    dense tensor (times ``1 + noise_std * N(0, 1)`` if ``noise_std`` > 0). Router keys
    (``<prefix>.mlp.router``) are taken from ``model_state_dict`` (its fresh init).
    The dense MLP keys of the MoE layers are dropped; all other keys pass through.
    """
    out = dict(state_dict)
    gen = torch.Generator().manual_seed(seed)
    expert_re = re.compile(r"^((?:.*\.)?mlp)\.experts\.(\d+)\.(.+)$")
    used_dense: set[str] = set()
    for key, ref in model_state_dict.items():
        m = expert_re.match(key)
        if m:
            dense_key = f"{m.group(1)}.{m.group(3)}"
            if dense_key not in state_dict:
                continue
            dense = state_dict[dense_key]
            if dense.shape != ref.shape:
                raise ValueError(
                    f"{dense_key} {tuple(dense.shape)} != {key} {tuple(ref.shape)}"
                )
            t = dense.detach().clone()
            if noise_std > 0:
                noise = torch.randn(t.shape, generator=gen, dtype=torch.float32)
                t = (t.float() * (1 + noise_std * noise)).to(dense.dtype)
            out[key] = t
            used_dense.add(dense_key)
        elif re.search(r"(?:^|\.)mlp\.router$", key) and key not in state_dict:
            out[key] = ref.detach().clone().cpu()
    for k in used_dense:
        del out[k]
    return out
