"""Muon for the transformer blocks' weight matrices, AdamW for every other parameter.

:class:`MuonAdamWConfig` is an olmo-core :class:`~olmo_core.optim.OptimConfig` (a subclass
of :class:`~olmo_core.optim.AdamWConfig`, so it carries the same AdamW settings) that
builds one :class:`MuonAdamW` optimizer with two parameter groups:

* group 0, AdamW, stepped exactly as :class:`torch.optim.AdamW` steps it (``fused``
  included): patch embeddings, norms, biases, learned queries and embeddings, the RoPE
  frequencies, output projections, supervision heads, the student and its
  back-projections;
* group 1, Muon (:class:`torch.optim.Muon`'s algorithm and Newton-Schulz coefficients):
  the 2-D weights of every attention :class:`~olmoearth_pretrain.nn.attention.Block`,
  i.e. the q/k/v/proj and MLP fc1/fc2 matrices of the encoder, the decoder and the
  AttentionPooler's read and self-attention blocks (``muon_params`` overrides the
  selection with FQN patterns).

**LR and weight-decay scaling.** The default is Moonlight's "match AdamW update RMS"
(Liu et al. 2025, *Muon is Scalable for LLM Training*; ``torch.optim.Muon``'s
``adjust_lr_fn="match_rms_adamw"``). Each orthogonalized update is scaled by
``0.2 * sqrt(max(A, B))``, which gives it an RMS of about 0.2, the typical RMS of an
AdamW update. The AdamW LR and decoupled weight decay therefore carry over unchanged,
and the Muon group defaults to the AdamW ``lr`` and ``weight_decay`` (``muon_lr`` and
``muon_weight_decay`` override them). Weight decay is ``p *= 1 - lr * wd`` with the
unscaled LR, as in torch and Moonlight. ``muon_adjust_lr_fn="original"`` gives Keller
Jordan's scaling (``sqrt(max(1, A / B))``), which needs a Muon LR around 0.02 instead.

**Schedules.** Each group carries its own ``lr`` and ``initial_lr``. olmo-core schedulers
(the wall-clock cosine and WSD included) set every group's LR from its own
``initial_lr``, so both groups follow the same curve, each from its own peak.

**Student group** (opt-in, ``student_lr_mult``). The detached student (the
AttentionPooler's ``student`` and the ``location_token_distillation_head``'s
back-projections, :func:`student_param_names`) moves out of group 0 into a last AdamW
group marked ``student=True``, with peak LR ``lr * student_lr_mult`` (same schedule
shape). With ``muon_params=[]`` there is no Muon group, so the config is plain AdamW
plus the student group. Setting :attr:`MuonAdamW.student_only` makes a step update the
student groups only (the student tail of
:class:`~olmoearth_pretrain.train.time_budget.TimeBudgetCallback`).

**Training-stack contract.** The optimizer step is eager and reads ``p.grad`` without
reassigning it, so it works on the lean module's persistent gradient buffers (CUDA
graphs) and on cast-once gradient views. Clipping happens before it, as for AdamW. When
the AdamW part is fused, :meth:`OlmoEarthTrainModule.optim_step` sets ``found_inf`` (a
device tensor) instead of reading the gradient norm on the host. The Muon group honors
it on the device too: on a skipped step its momentum and weights stay bitwise
unchanged, and the step still needs no host sync.

**Batched Newton-Schulz.** ``torch.optim.Muon`` orthogonalizes one matrix at a time
(about 20 kernel launches per matrix). With ``muon_batched=True`` (the default), the
momenta of all matrices with the same shape (up to transposition) are stacked and
orthogonalized with batched matmuls: the same iteration, a few dozen launches per step
in total. ``muon_batched=False`` without ``found_inf`` runs ``torch.optim.Muon``'s own
per-matrix code. The momentum buffers are stored per parameter, as ``torch.optim.Muon``
stores them (``state[p]["momentum_buffer"]``), so checkpoints load either way.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Any

import torch
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.optim import AdamWConfig, OptimConfig
from olmo_core.optim.config import INITIAL_LR_FIELD, LR_FIELD
from olmo_core.utils import move_to_device
from torch import Tensor, nn
from torch.optim._muon import (
    DEFAULT_A,
    DEFAULT_B,
    DEFAULT_C,
    DEFAULT_NS_STEPS,
    EPS,
    _adjust_lr,
    _single_tensor_muon,
)
from torch.optim.adam import adam
from torch.optim.optimizer import _to_scalar, _use_grad_for_differentiable

log = logging.getLogger(__name__)

MUON_ADJUST_LR_FNS = ("match_rms_adamw", "original")


def block_weight_matrix_names(model: nn.Module) -> list[str]:
    """FQNs of the trainable 2-D weights inside every attention ``Block`` of ``model``."""
    from olmoearth_pretrain.nn.attention import Block

    in_blocks: set[int] = set()
    for module in model.modules():
        if isinstance(module, Block):
            in_blocks.update(id(p) for p in module.parameters())
    return [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and p.ndim == 2 and id(p) in in_blocks
    ]


def student_param_names(model: nn.Module) -> list[str]:
    """FQNs of the trainable parameters of the detached student and its distillation head.

    The ``student`` of every AttentionPooler (the per-cell Linear + LayerNorm) and every
    :class:`~olmoearth_pretrain.nn.location_token_distillation_head.LocationTokenDistillationHead`
    (the back-projections that train it). Only the distillation loss reaches them.
    """
    from olmoearth_pretrain.nn.flexi_vit import AttentionPooler
    from olmoearth_pretrain.nn.location_token_distillation_head import (
        LocationTokenDistillationHead,
    )

    ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, AttentionPooler) and module.student is not None:
            ids.update(id(p) for p in module.student.parameters())
        elif isinstance(module, LocationTokenDistillationHead):
            ids.update(id(p) for p in module.parameters())
    return [n for n, p in model.named_parameters() if p.requires_grad and id(p) in ids]


def batched_newton_schulz(
    x: Tensor, coefficients: tuple[float, float, float], steps: int, eps: float
) -> Tensor:
    """``torch.optim.Muon``'s quintic Newton-Schulz on a ``(k, m, n)`` stack, ``m <= n``.

    The iteration of ``torch.optim._muon._zeropower_via_newtonschulz`` (bf16, each
    matrix first scaled to unit Frobenius norm), with batched matmuls.
    """
    a, b, c = coefficients
    x = x.bfloat16()
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    for _ in range(steps):
        gram = torch.bmm(x, x.mT)
        update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, update, x, beta=a)
    return x


def _muon_bucket_update(
    params: list[Tensor],
    grads: list[Tensor],
    bufs: list[Tensor],
    tall: tuple[bool, ...],
    keep: Tensor | None,
    lr: Tensor,
    momentum: float,
    nesterov: bool,
    coefficients: tuple[float, float, float],
    steps: int,
    eps: float,
    weight_decay: float,
    ratio: float,
) -> None:
    """One same-shape bucket of :meth:`MuonAdamW._muon_group_step`'s batched update.

    The same operations in the same order (momentum lerp, Nesterov, batched
    Newton-Schulz, decoupled decay, update), written so that ``torch.compile`` can fuse
    the stacking, the elementwise steps and the copies back (``muon_compiled``); ``lr``
    is a 0-dim device tensor, so a new LR needs no recompile.
    """
    grad = torch.stack([g.mT if t else g for g, t in zip(grads, tall)])
    buf = torch.stack([b.mT if t else b for b, t in zip(bufs, tall)])
    if keep is not None:
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        buf = buf.lerp(grad, keep * (1.0 - momentum))
        wd_factor = 1.0 - lr * weight_decay * keep
    else:
        buf = buf.lerp(grad, 1.0 - momentum)
        wd_factor = 1.0 - lr * weight_decay
    for dst, b, t in zip(bufs, buf.unbind(0), tall):
        dst.copy_(b.mT if t else b)
    update = grad.lerp(buf, momentum) if nesterov else buf
    ortho = batched_newton_schulz(update, coefficients, steps, eps)
    if keep is not None:
        ortho = ortho * keep
    step = -lr * ratio
    for p, o, t in zip(params, ortho.unbind(0), tall):
        p.copy_(p * wd_factor + (o.mT if t else o) * step)


class MuonAdamW(torch.optim.AdamW):
    """AdamW whose groups marked ``use_muon`` are stepped with Muon instead.

    Args:
        params: Parameter groups. A group with ``use_muon=True`` holds 2-D weights and
            takes the Muon settings below, each overridable per group under its
            unprefixed name (``lr``, ``weight_decay``, ``momentum``, ``nesterov``,
            ``ns_steps``, ``ns_eps``, ``ns_coefficients``, ``adjust_lr_fn``,
            ``batched``). The other groups are AdamW groups.
        lr: AdamW LR (:class:`torch.optim.AdamW`).
        betas: AdamW betas.
        eps: AdamW epsilon.
        weight_decay: AdamW decoupled weight decay.
        foreach: AdamW ``foreach``.
        fused: AdamW ``fused``.
        muon_lr: Muon group LR (None: ``lr``).
        muon_weight_decay: Muon decoupled weight decay (None: ``weight_decay``).
        muon_momentum: Muon momentum.
        muon_nesterov: Nesterov momentum.
        muon_ns_steps: Newton-Schulz iterations.
        muon_ns_eps: Newton-Schulz normalization epsilon.
        muon_ns_coefficients: Newton-Schulz polynomial coefficients.
        muon_adjust_lr_fn: ``"match_rms_adamw"`` (Moonlight) or ``"original"`` (Keller
            Jordan); see the module docstring.
        muon_batched: Orthogonalize same-shape matrices together.
        muon_compiled: With ``muon_batched``, run each same-shape bucket's update as
            one ``torch.compile``'d function (:func:`_muon_bucket_update`: the same
            math up to float rounding, fewer kernels; the LR is a device scalar).

    A group marked ``student=True`` is an AdamW group like the others, except that
    :attr:`student_only` steps it alone.
    """

    student_only: bool = False
    """When True, :meth:`step` updates only the groups marked ``student`` (the others'
    weights and optimizer state stay untouched). Not saved in the state dict."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float | Tensor = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        *,
        foreach: bool | None = None,
        fused: bool | None = None,
        muon_lr: float | None = None,
        muon_weight_decay: float | None = None,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = DEFAULT_NS_STEPS,
        muon_ns_eps: float = EPS,
        muon_ns_coefficients: tuple[float, float, float] = (
            DEFAULT_A,
            DEFAULT_B,
            DEFAULT_C,
        ),
        muon_adjust_lr_fn: str | None = "match_rms_adamw",
        muon_batched: bool = True,
        muon_compiled: bool = False,
    ) -> None:
        """Build the optimizer; see the class docstring."""
        if muon_adjust_lr_fn is not None and muon_adjust_lr_fn not in (
            MUON_ADJUST_LR_FNS
        ):
            raise ValueError(f"unknown muon_adjust_lr_fn {muon_adjust_lr_fn!r}")
        if not 0.0 <= muon_momentum < 1.0:
            raise ValueError(f"muon_momentum must be in [0, 1), got {muon_momentum}")
        # Read by add_param_group, which AdamW's __init__ calls.
        self._muon_defaults: dict[str, Any] = {
            "lr": lr if muon_lr is None else muon_lr,
            "weight_decay": (
                weight_decay if muon_weight_decay is None else muon_weight_decay
            ),
            "momentum": muon_momentum,
            "nesterov": muon_nesterov,
            "ns_steps": muon_ns_steps,
            "ns_eps": muon_ns_eps,
            "ns_coefficients": tuple(muon_ns_coefficients),
            "adjust_lr_fn": muon_adjust_lr_fn,
            "batched": muon_batched,
        }
        self.muon_compiled = muon_compiled
        self._compiled_update: Any = None
        # muon_compiled: one 0-dim device LR per Muon group (filled each step).
        self._lr_device: dict[int, Tensor] = {}
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            foreach=foreach,
            fused=fused,
        )

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Fill a Muon group's settings from the Muon defaults, then add it."""
        param_group.setdefault("use_muon", False)
        if param_group["use_muon"]:
            for key, value in self._muon_defaults.items():
                param_group.setdefault(key, value)
            params = param_group["params"]
            params = [params] if isinstance(params, Tensor) else list(params)
            for p in params:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon groups take 2-D parameters, got shape {tuple(p.shape)}"
                    )
        super().add_param_group(param_group)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Adam's ``__setstate__`` for the AdamW groups only.

        ``load_state_dict`` calls this. Adam's version reads a ``step`` from every
        non-empty parameter state, and Muon states (``momentum_buffer`` only) have none.
        """
        param_groups = state["param_groups"]
        super().__setstate__(
            {
                **state,
                "param_groups": [g for g in param_groups if not g.get("use_muon")],
            }
        )
        self.param_groups = param_groups

    @_use_grad_for_differentiable
    def step(self, closure: Any = None) -> Any:  # type: ignore[override]
        """One step: Muon for the ``use_muon`` groups, torch's AdamW for the others.

        With :attr:`student_only`, only the ``student`` groups.
        """
        self._cuda_graph_capture_health_check()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        grad_scale = getattr(self, "grad_scale", None)
        found_inf = getattr(self, "found_inf", None)
        for group in self.param_groups:
            if self.student_only and not group.get("student", False):
                continue
            if group["use_muon"]:
                self._muon_group_step(group, found_inf)
            else:
                self._adamw_group_step(group, grad_scale, found_inf)
        return loss

    def _adamw_group_step(
        self,
        group: dict[str, Any],
        grad_scale: Tensor | None,
        found_inf: Tensor | None,
    ) -> None:
        """``torch.optim.Adam.step``'s body for one group (AdamW: decoupled decay)."""
        params: list[Tensor] = []
        grads: list[Tensor] = []
        exp_avgs: list[Tensor] = []
        exp_avg_sqs: list[Tensor] = []
        max_exp_avg_sqs: list[Tensor] = []
        state_steps: list[Tensor] = []
        beta1, beta2 = group["betas"]
        has_complex = self._init_group(
            group, params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps
        )
        adam(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            max_exp_avg_sqs,
            state_steps,
            amsgrad=group["amsgrad"],
            has_complex=has_complex,
            beta1=beta1,
            beta2=beta2,
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=group["maximize"],
            foreach=group["foreach"],
            capturable=group["capturable"],
            differentiable=group["differentiable"],
            fused=group["fused"],
            grad_scale=grad_scale,
            found_inf=found_inf,
            decoupled_weight_decay=group["decoupled_weight_decay"],
        )

    def _muon_group_step(self, group: dict[str, Any], found_inf: Tensor | None) -> None:
        """Muon (``torch.optim.Muon``'s update) for one group; skips on ``found_inf``."""
        params: list[Tensor] = []
        grads: list[Tensor] = []
        bufs: list[Tensor] = []
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse or torch.is_complex(p):
                raise RuntimeError("Muon takes dense real gradients")
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p.grad, memory_format=torch.preserve_format
                )
            params.append(p)
            grads.append(p.grad)
            bufs.append(state["momentum_buffer"])
        if not params:
            return
        lr = _to_scalar(group["lr"])
        if isinstance(lr, Tensor):
            # Only with OptimConfig.compile (tensor LRs); costs a host sync.
            lr = float(lr)
        if found_inf is None and not group["batched"]:
            _single_tensor_muon(
                params,
                grads,
                bufs,
                lr=lr,
                weight_decay=group["weight_decay"],
                momentum=group["momentum"],
                nesterov=group["nesterov"],
                ns_coefficients=group["ns_coefficients"],
                ns_steps=group["ns_steps"],
                eps=group["ns_eps"],
                adjust_lr_fn=group["adjust_lr_fn"],
                has_complex=False,
            )
            return

        # Buckets of matrices with one orientation-normalized shape (m <= n) and one LR
        # ratio. Tall matrices are transposed, as torch's Newton-Schulz transposes them.
        buckets: dict[tuple[Any, ...], list[int]] = {}
        for i, p in enumerate(params):
            rows, cols = p.shape
            ratio = _adjust_lr(1.0, group["adjust_lr_fn"], p.shape)
            key: tuple[Any, ...] = (
                min(rows, cols),
                max(rows, cols),
                ratio,
                p.device,
                p.dtype,
            )
            if not group["batched"]:
                key = (*key, i)
            buckets.setdefault(key, []).append(i)

        momentum = group["momentum"]
        decay = lr * group["weight_decay"]
        keep = None if found_inf is None else 1.0 - found_inf.float()
        if self.muon_compiled and group["batched"]:
            if self._compiled_update is None:
                self._compiled_update = torch.compile(
                    _muon_bucket_update, dynamic=False, fullgraph=True
                )
            lr_device = self._lr_device.get(id(group))
            if lr_device is None or lr_device.device != params[0].device:
                lr_device = torch.zeros(
                    (), dtype=torch.float32, device=params[0].device
                )
                self._lr_device[id(group)] = lr_device
            # A fill kernel with the value as its argument: no host-to-device copy.
            lr_device.fill_(lr)
            for key, idx in buckets.items():
                self._compiled_update(
                    [params[i] for i in idx],
                    [grads[i] for i in idx],
                    [bufs[i] for i in idx],
                    tuple(params[i].shape[0] > params[i].shape[1] for i in idx),
                    keep,
                    lr_device,
                    momentum,
                    group["nesterov"],
                    tuple(group["ns_coefficients"]),
                    group["ns_steps"],
                    group["ns_eps"],
                    group["weight_decay"],
                    key[2],
                )
            return
        momentum_weight: float | Tensor
        wd_factor: float | Tensor
        if keep is None:
            momentum_weight = 1.0 - momentum
            wd_factor = 1.0 - decay
        else:
            momentum_weight = keep * (1.0 - momentum)
            wd_factor = 1.0 - decay * keep
        for key, idx in buckets.items():
            ratio = key[2]
            tall = [params[i].shape[0] > params[i].shape[1] for i in idx]
            grad = torch.stack(
                [grads[i].mT if t else grads[i] for i, t in zip(idx, tall)]
            )
            buf = torch.stack([bufs[i].mT if t else bufs[i] for i, t in zip(idx, tall)])
            if keep is not None:
                # On a skipped step buf + 0 * (grad - buf) must stay buf: needs a
                # finite grad.
                torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
            buf.lerp_(grad, momentum_weight)
            torch._foreach_copy_(
                [bufs[i] for i in idx],
                [b.mT if t else b for b, t in zip(buf.unbind(0), tall)],
            )
            update = grad.lerp_(buf, momentum) if group["nesterov"] else buf
            ortho = batched_newton_schulz(
                update, group["ns_coefficients"], group["ns_steps"], group["ns_eps"]
            )
            if keep is not None:
                ortho.mul_(keep)
            bucket_params = [params[i] for i in idx]
            torch._foreach_mul_(bucket_params, wd_factor)
            torch._foreach_add_(
                bucket_params,
                [o.mT if t else o for o, t in zip(ortho.unbind(0), tall)],
                alpha=-lr * ratio,
            )


@OptimConfig.register("muon_adamw")
@dataclass
class MuonAdamWConfig(AdamWConfig):
    """Muon for the attention blocks' weight matrices, AdamW (these settings) for the rest.

    The AdamW fields (``lr``, ``betas``, ``eps``, ``weight_decay``, ``foreach``,
    ``fused``) are :class:`~olmo_core.optim.AdamWConfig`'s. A recipe can therefore swap
    an AdamW config for this one with :meth:`from_adamw`, and a CLI override can swap
    the class:
    ``--train_module.optim_config._CLASS_=olmoearth_pretrain.train.muon.MuonAdamWConfig``.
    See :mod:`olmoearth_pretrain.train.muon` for the scaling convention.
    """

    muon_lr: float | None = None
    """Muon group peak LR; None: ``lr`` (right for ``match_rms_adamw``)."""

    muon_weight_decay: float | None = None
    """Muon decoupled weight decay; None: ``weight_decay``."""

    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = DEFAULT_NS_STEPS

    muon_adjust_lr_fn: str = "match_rms_adamw"
    """``match_rms_adamw`` (Moonlight, default) or ``original`` (Keller Jordan)."""

    muon_batched: bool = True
    """Orthogonalize same-shape matrices with batched matmuls."""

    muon_compiled: bool = False
    """With ``muon_batched``: each same-shape bucket's update as one compiled function
    (same math up to float rounding, fewer kernels)."""

    muon_params: list[str] | None = None
    """FQN patterns (fnmatch) of the Muon parameters; only 2-D ones are taken. None: the
    2-D weights of every attention ``Block`` (encoder, decoder, pooler). ``[]``: no Muon
    group (plain AdamW, plus the student group if ``student_lr_mult`` is set)."""

    student_lr_mult: float | None = None
    """None (default): the student is in group 0. A float: the student's parameters
    (:func:`student_param_names`) form a last AdamW group marked ``student=True`` with
    peak LR ``lr * student_lr_mult``, taken at build time (so it follows CLI ``lr``
    overrides)."""

    @classmethod
    def optimizer(cls) -> type[MuonAdamW]:  # type: ignore[override]
        """The optimizer class."""
        return MuonAdamW

    @classmethod
    def from_adamw(cls, adamw: AdamWConfig, **muon_fields: Any) -> MuonAdamWConfig:
        """This config with ``adamw``'s settings for the AdamW group."""
        fields = {f.name: getattr(adamw, f.name) for f in dataclasses.fields(adamw)}
        return cls(**fields, **muon_fields)

    def muon_param_names(self, model: nn.Module, strict: bool = True) -> list[str]:
        """FQNs of the parameters Muon steps, in ``named_parameters`` order."""
        if self.muon_params is None:
            names = block_weight_matrix_names(model)
            if strict and not names:
                raise OLMoConfigurationError("the model has no attention Block weights")
            return names
        named = {n: p for n, p in model.named_parameters() if p.requires_grad}
        chosen: set[str] = set()
        for pattern in self.muon_params:
            matches = [n for n in named if fnmatch(n, pattern)]
            if strict and not matches:
                raise OLMoConfigurationError(
                    f"muon_params pattern {pattern!r} matches no trainable parameter"
                )
            chosen.update(n for n in matches if named[n].ndim == 2)
        return [n for n in named if n in chosen]

    def build_groups(  # type: ignore[override]
        self, model: nn.Module, strict: bool = True
    ) -> list[dict[str, Any]]:
        """Group 0: AdamW (every trainable parameter Muon does not take); group 1: Muon.

        With ``student_lr_mult``, a last AdamW group of the student's parameters
        (taken out of the other groups), marked ``student=True``, at ``lr * mult``.
        """
        if self.group_overrides:
            raise OLMoConfigurationError(
                "group_overrides are not supported with MuonAdamWConfig"
            )
        muon_names = set(self.muon_param_names(model, strict=strict))
        student_names: set[str] = set()
        if self.student_lr_mult is not None:
            student_names = set(student_param_names(model))
            if not student_names:
                raise OLMoConfigurationError(
                    "student_lr_mult is set but the model has no student parameters"
                )
        adamw: list[Tensor] = []
        muon: list[Tensor] = []
        student: list[Tensor] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name in student_names:
                student.append(p)
            else:
                (muon if name in muon_names else adamw).append(p)
        groups: list[dict[str, Any]] = [{"params": adamw, "use_muon": False}]
        if muon:
            groups.append({"params": muon, "use_muon": True})
        if student:
            assert self.student_lr_mult is not None
            groups.append(
                {
                    "params": student,
                    "use_muon": False,
                    "student": True,
                    "lr": self.lr * self.student_lr_mult,
                }
            )
        return groups

    def build(self, model: nn.Module, strict: bool = True) -> MuonAdamW:  # type: ignore[override]
        """Build the optimizer, with ``OptimConfig.build``'s LR bookkeeping."""
        kwargs = self.as_dict()
        for key in (
            "group_overrides",
            "compile",
            "fixed_fields",
            "muon_params",
            "student_lr_mult",
        ):
            kwargs.pop(key)
        optim = MuonAdamW(self.build_groups(model, strict=strict), **kwargs)

        # As OptimConfig.build: 'lr' and 'initial_lr' in every group, and the fixed
        # fields restored after a checkpoint load.
        fixed_fields_per_group: list[dict[str, Any]] = [{} for _ in optim.param_groups]
        for fixed_fields, group in zip(fixed_fields_per_group, optim.param_groups):
            lr = group[LR_FIELD]
            if self.compile:
                group[LR_FIELD] = move_to_device(torch.tensor(lr), self.device)
            group.setdefault(INITIAL_LR_FIELD, lr)
            for k in self.fixed_fields:
                if k in group:
                    fixed_fields[k] = group[k]
        for g_idx, group in enumerate(optim.param_groups):
            numel = sum(p.numel() for p in group["params"])
            kind = "Muon" if group["use_muon"] else "AdamW"
            if group.get("student"):
                kind = "AdamW, student"
            log.info(
                f"MuonAdamW group {g_idx} ({kind}): "
                f"{len(group['params'])} parameters, {numel:,d} values, "
                f"lr {group[LR_FIELD]}, weight_decay {group['weight_decay']}"
            )
        if self.compile:
            log.info("Compiling optimizer step...")
            optim.step = torch.compile(optim.step)  # type: ignore[method-assign]

        def reset_fixed_fields(opt: torch.optim.Optimizer) -> None:
            for fixed, group in zip(fixed_fields_per_group, opt.param_groups):
                group.update(fixed)

        optim.register_load_state_dict_post_hook(reset_fixed_fields)
        return optim
