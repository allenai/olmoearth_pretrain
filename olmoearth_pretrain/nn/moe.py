"""Mixture-of-experts MLP for the encoder blocks (sparse upcycling of a dense ViT).

:class:`MoEMlp` replaces a block's dense :class:`~olmoearth_pretrain.nn.attention.Mlp`
with ``num_experts`` experts of the same shape and a top-``k`` token router:

* Router: fp32 ``Linear(dim -> E)`` (no bias), softmax over experts; each token goes
  to its top-k experts, with the top-k probabilities renormalized to sum to 1 as the
  gates. The router weight is a plain ``nn.Parameter`` (not ``nn.Linear``), so
  ``cast_linear_weights_once`` leaves it in fp32; the experts are ordinary ``Mlp``
  modules whose ``nn.Linear`` layers the caster converts like any other.
* Dispatch: the (token, slot) assignments are sorted by expert. On GPU under bf16
  (``dispatch="auto"``) all experts run as two ``torch._grouped_mm`` GEMMs over the
  sorted rows with device-side group offsets, so there is no host sync; padding rows
  are computed with gate 0. Otherwise (CPU / fp32, or ``dispatch="loop"``) the rows
  are split by expert (one host sync per layer for the split sizes) and the experts
  run one by one. Either way the outputs are combined in fp32 with the gates, and
  every expert runs every forward, also on zero rows, so every expert parameter gets
  a (possibly zero) gradient on every rank: the replicated-DDP all-reduce
  concatenates the gradients that exist, so a rank where an expert got no tokens
  must still produce one.
* Padding: with ``token_mask`` (``[B, N]``, True = real token; the encoder's
  ``attn_mask`` in training), padded tokens get a zero output and are not counted.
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


class _GroupedBiasAdd(torch.autograd.Function):
    """``h + bias[group]`` whose bias gradient is summed in fp32.

    The autograd of ``bias.index_select`` would sum thousands of bf16 rows per expert
    in bf16 (index_add in the bias dtype); this sums them in fp32 and rounds once, as
    ``nn.Linear``'s bias gradient does.
    """

    @staticmethod
    def forward(ctx: Any, h: Tensor, bias: Tensor, group: Tensor) -> Tensor:  # type: ignore[override]
        ctx.save_for_backward(group)
        ctx.bias_shape = bias.shape
        ctx.bias_dtype = bias.dtype
        return h + bias.index_select(0, group)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor, None]:  # type: ignore[override]
        (group,) = ctx.saved_tensors
        grad_bias = torch.zeros(ctx.bias_shape, dtype=torch.float32, device=grad.device)
        grad_bias.index_add_(0, group, grad.float())
        return grad, grad_bias.to(ctx.bias_dtype), None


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
        dispatch: str = "auto",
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
        # "auto" (grouped GEMMs on GPU under bf16, else the loop), "loop", "grouped".
        self.dispatch = dispatch
        if drop > 0:
            raise NotImplementedError("MoEMlp: expert dropout")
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

    def _use_grouped(self, x: Tensor) -> bool:
        if self.dispatch == "loop":
            return False
        if self.dispatch == "grouped":
            return True
        # auto: grouped bf16 GEMMs on Hopper+ GPUs under bf16 autocast (or bf16 input);
        # the per-expert loop elsewhere (CPU, fp32 evals, A100).
        dev = x.device.type
        bf16 = x.dtype == torch.bfloat16 or (
            torch.is_autocast_enabled(dev)
            and torch.get_autocast_dtype(dev) == torch.bfloat16
        )
        return x.is_cuda and bf16 and torch.cuda.get_device_capability(x.device)[0] >= 9

    def _stacked_expert_weights(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``(w1 [E,H,C], b1 [E,H], w2 [E,C,H], b2 [E,C])`` in bf16.

        Under an active ``cast_linear_weights_once`` the per-step bf16 copies are
        stacked (their gradients reach the fp32 masters in ``collect_grads``),
        otherwise the fp32 weights are cast.
        """
        parts: list[list[Tensor]] = [[], [], [], []]
        for expert in self.experts:
            for j, lin in enumerate((expert.fc1, expert.fc2)):
                state = getattr(lin, "_oe_cast_once", None)
                if state is not None and state[0].active:
                    w, b = state[1], state[2]
                else:
                    w, b = lin.weight, lin.bias
                parts[2 * j].append(w.to(torch.bfloat16))
                parts[2 * j + 1].append(b.to(torch.bfloat16))
        w1, b1, w2, b2 = (torch.stack(p) for p in parts)
        return w1, b1, w2, b2

    def _experts_grouped(self, xs: Tensor, sorted_e: Tensor, offs: Tensor) -> Tensor:
        """All experts on expert-sorted rows ``xs`` with two grouped GEMMs (no sync)."""
        w1, b1, w2, b2 = self._stacked_expert_weights()
        h = torch._grouped_mm(xs, w1.transpose(-2, -1), offs=offs)
        h = _GroupedBiasAdd.apply(h, b1, sorted_e)
        h = self.experts[0].act(h)
        y = torch._grouped_mm(h, w2.transpose(-2, -1), offs=offs)
        return _GroupedBiasAdd.apply(y, b2, sorted_e)

    def forward(self, x: Tensor, token_mask: Tensor | None = None) -> Tensor:
        """Route each token of ``x`` (``[..., C]``) to its top-k experts.

        Args:
            x: Input tokens.
            token_mask: Optional bool mask over ``x.shape[:-1]``; False tokens
                (padding) get a zero output and do not count in the router losses.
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
            # Padded tokens go to bucket E: not computed (loop path) and not counted.
            top_e = torch.where(valid[:, None], top_e, torch.full_like(top_e, num_e))
        flat_e = top_e.reshape(-1)  # [n * k], slot-major within a token
        counts = torch.bincount(flat_e, minlength=num_e + 1)
        if self._use_grouped(x):
            # Sync-free: every (token, slot) row is computed (padding rows go to the
            # last expert with gate 0), the group offsets stay on the device.
            run_e = flat_e.clamp(max=num_e - 1)
            order = torch.argsort(run_e, stable=True)
            sorted_e = run_e.index_select(0, order)
            run_counts = torch.bincount(run_e, minlength=num_e)
            offs = torch.cumsum(run_counts, 0).to(torch.int32)
            token_idx = order // k
            xs = x2.to(torch.bfloat16).index_select(0, token_idx)
            ys = self._experts_grouped(xs, sorted_e, offs)
            flat_gates = gates.reshape(-1)
            if valid is not None:
                flat_gates = flat_gates * valid.repeat_interleave(k).to(gates.dtype)
            flat_gates = flat_gates.index_select(0, order)
        else:
            order = torch.argsort(flat_e, stable=True)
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
        # Combine in (at least) fp32, return in the experts' output dtype (bf16 under
        # autocast, like the dense Mlp's fc2).
        out_dtype = ys.dtype
        acc_dtype = torch.promote_types(out_dtype, torch.float32)
        ys = ys.to(acc_dtype) * flat_gates.to(acc_dtype).unsqueeze(-1)
        out = torch.zeros(n, shape[-1], dtype=acc_dtype, device=ys.device)
        out = out.index_add(0, token_idx, ys)
        out = out.reshape(shape).to(out_dtype)

        if self.training and torch.is_grad_enabled():
            with torch.autocast(device_type, enabled=False):
                if valid is None:
                    n_tok = torch.full((), float(n), device=x.device)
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
