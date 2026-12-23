"""An exponential moving average of the weights, written as the final checkpoint's model.

:class:`WeightEMACallback` keeps an fp32 copy of every trainable parameter and, after each
optimizer step, moves it toward the weights with one ``torch._foreach_lerp_`` on the
parameters' device (one memory-bound kernel group, no host sync):

``ema = decay * ema + (1 - decay) * weights``

``decay`` is a per-step constant, or comes from a wall-clock half-life (``half_life_s``):
``decay = 0.5 ** (seconds since the last update / half_life_s)``, so the averaging window
is the same length of training time at any step rate.

At the end of training (``post_train``) it copies the EMA into the model's parameters.
Its priority (2) runs that before the :class:`~olmo_core.train.callbacks.CheckpointerCallback`
(priority 1) saves the final checkpoint, so ``step<N>/model_and_optim`` holds the EMA
weights as ``model.*``: what ``load_pretrain_checkpoint`` and the final-eval jobs
(``checkpoint_sweep_evals.py``) load. The optimizer state in that checkpoint is still the
raw run's. With ``save_raw_weights``, the raw weights are written first to
``<save_folder>/raw/step<N>/weights.pth`` (+ ``config.json``), a step dir that
``launch_final_evals.sh <save_folder>/raw <N> ...`` and ``load_pretrain_checkpoint``
accept, to evaluate the raw weights too.

The EMA is part of the callback's state (the trainer state in each checkpoint), so a
resumed run continues it. Single-process or replicated parameters only (no FSDP).
"""

from __future__ import annotations

import io
import json
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from olmo_core.distributed.utils import get_rank
from olmo_core.io import join_path
from olmo_core.train.callbacks import (
    Callback,
    CheckpointerCallback,
    ConfigSaverCallback,
)
from torch import Tensor
from torch.distributed.tensor import DTensor

from olmoearth_pretrain.train.time_budget import time_budget_progress

log = logging.getLogger(__name__)


@dataclass
class WeightEMACallback(Callback):
    """EMA of the trainable weights, copied into the model before the final save.

    Args:
        enabled: Off: no EMA, no state, no change to the checkpoint.
        decay: Per-step decay (``half_life_s`` unset).
        half_life_s: Wall-clock half-life in seconds; overrides ``decay``.
        update_interval: Update every N steps (with ``decay ** N`` when ``decay`` is
            used), to amortize the update.
        start_step: First step the EMA follows; before it, nothing is averaged.
        start_progress: Wall-clock progress (``TimeBudgetCallback``) at which the EMA
            starts. The first update copies the weights.
        swap_at_end: Copy the EMA into the model at the end of training, so the final
            checkpoint's model is the EMA.
        save_raw_weights: Before the swap, write the raw weights to
            ``<save_folder>/<raw_dir_name>/step<N>/weights.pth`` with ``config.json``.
        raw_dir_name: Folder (under the save folder) for the raw weights.
        save_ema_state: Keep the EMA tensors in the callback state (the checkpoint's
            trainer state), so a resumed run continues the average.
    """

    # Before the checkpointer (priority 1): post_train swaps in the EMA before it saves.
    priority: ClassVar[int] = 2

    enabled: bool = True
    decay: float = 0.999
    half_life_s: float | None = None
    update_interval: int = 1
    start_step: int = 0
    start_progress: float = 0.0
    swap_at_end: bool = True
    save_raw_weights: bool = False
    raw_dir_name: str = "raw"
    save_ema_state: bool = True

    def __post_init__(self) -> None:
        """Validate and set up the (non-config) state."""
        if not 0.0 <= self.decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {self.decay}")
        if self.half_life_s is not None and self.half_life_s <= 0:
            raise ValueError(f"half_life_s must be positive, got {self.half_life_s}")
        if self.update_interval < 1:
            raise ValueError(
                f"update_interval must be >= 1, got {self.update_interval}"
            )
        self._names: list[str] = []
        self._params: list[Tensor] = []
        self._ema: list[Tensor] | None = None
        self._num_updates = 0
        self._steps_since_update = 0
        self._last_time: float | None = None
        self._pending_state: dict[str, Any] | None = None

    @property
    def ema(self) -> dict[str, Tensor]:
        """The EMA weights by parameter name (empty before ``pre_train``)."""
        return dict(zip(self._names, self._ema or []))

    @property
    def num_updates(self) -> int:
        """EMA updates so far (the first one copies the weights)."""
        return self._num_updates

    def pre_train(self) -> None:
        """Allocate the EMA (a copy of the current trainable weights)."""
        if not self.enabled:
            return
        model = self.trainer.train_module.model  # type: ignore[attr-defined]
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if any(isinstance(p, DTensor) for _, p in named):
            raise NotImplementedError("WeightEMACallback needs unsharded parameters")
        self._names = [n for n, _ in named]
        self._params = [p for _, p in named]
        with torch.no_grad():
            self._ema = [p.detach().clone() for p in self._params]
        if self._pending_state is not None:
            self._restore(self._pending_state)
            self._pending_state = None
        numel = sum(p.numel() for p in self._params)
        log.info(
            f"weight EMA over {len(self._params)} parameters ({numel:,d} values, "
            f"{numel * 4 / 2**30:.2f} GiB fp32): "
            + (
                f"half-life {self.half_life_s:.0f} s"
                if self.half_life_s is not None
                else f"decay {self.decay}"
            )
            + f", every {self.update_interval} step(s), from step {self.start_step} / "
            f"progress {self.start_progress}"
        )

    def _decay_now(self, now: float) -> float:
        if self.half_life_s is not None:
            assert self._last_time is not None
            return 0.5 ** (max(now - self._last_time, 0.0) / self.half_life_s)
        return self.decay**self.update_interval

    def post_train_batch(self) -> None:
        """Move the EMA toward the weights the optimizer step just wrote."""
        if not self.enabled or self._ema is None:
            return
        if (
            self.trainer.global_step < self.start_step
            or time_budget_progress() < self.start_progress
        ):
            return
        now = time.monotonic()
        if self._num_updates == 0:
            with torch.no_grad():
                torch._foreach_copy_(self._ema, self._params)
            self._num_updates = 1
            self._last_time = now
            log.info(f"weight EMA starts at step {self.trainer.global_step}")
            return
        self._steps_since_update += 1
        if self._steps_since_update < self.update_interval:
            return
        if self.half_life_s is not None and self._last_time is None:
            # Resumed with a wall-clock half-life: time the next interval first.
            self._last_time = now
            return
        decay = self._decay_now(now)
        with torch.no_grad():
            torch._foreach_lerp_(self._ema, self._params, 1.0 - decay)
        self._num_updates += 1
        self._steps_since_update = 0
        self._last_time = now
        self.trainer.record_metric("ema/decay", decay, reduce_type=None)

    def post_train(self) -> None:
        """Maybe save the raw weights, then copy the EMA into the model."""
        if not self.enabled or self._ema is None:
            return
        if self._num_updates == 0:
            log.warning(
                "weight EMA never started (start_step/start_progress not reached): the "
                "final checkpoint keeps the raw weights"
            )
            return
        step = self.trainer.global_step
        if self.save_raw_weights:
            self.save_raw(step)
        if not self.swap_at_end:
            return
        for cb in self.trainer.callbacks.values():
            if (
                isinstance(cb, CheckpointerCallback)
                and cb.enabled
                and getattr(cb, "_latest_checkpoint_step", -1) >= step
            ):
                log.warning(
                    f"step {step} was already checkpointed with the raw weights, so the "
                    "checkpointer will not save the EMA weights"
                )
        with torch.no_grad():
            torch._foreach_copy_(self._params, self._ema)
        log.info(
            f"weight EMA ({self._num_updates} updates) copied into the model for the "
            f"final checkpoint (step {step})"
        )

    def raw_dir(self, step: int) -> str:
        """Where :meth:`save_raw` writes the raw weights of ``step``."""
        return str(
            join_path(self.trainer.save_folder, self.raw_dir_name, f"step{step}")
        )

    def save_raw(self, step: int) -> None:
        """Write the model's current (raw) weights as ``weights.pth`` + ``config.json``."""
        if get_rank() != 0:
            return
        model = self.trainer.train_module.model  # type: ignore[attr-defined]
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        buffer = io.BytesIO()
        torch.save(state, buffer)
        out = self.raw_dir(step)
        self.trainer.write_file("weights.pth", buffer.getvalue(), dir=out)
        config = None
        for cb in self.trainer.callbacks.values():
            if isinstance(cb, ConfigSaverCallback) and cb.config is not None:
                config = cb.config
        if config is not None:
            self.trainer.write_file("config.json", json.dumps(config), dir=out)
        log.info(f"raw (non-EMA) weights of step {step} saved to {out}")

    def state_dict(self) -> dict[str, Any]:
        """Update count, and the EMA tensors (CPU) when ``save_ema_state``."""
        if not self.enabled:
            return {}
        state: dict[str, Any] = {"num_updates": self._num_updates}
        if self.save_ema_state and self._ema is not None:
            state["ema"] = {
                n: t.detach().cpu() for n, t in zip(self._names, self._ema, strict=True)
            }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Keep the state until ``pre_train`` has allocated the EMA."""
        if state_dict:
            self._pending_state = state_dict

    def _restore(self, state: dict[str, Any]) -> None:
        ema = state.get("ema")
        if ema is None:
            # No EMA tensors saved: restart the average from the loaded weights.
            self._num_updates = 0
            return
        missing = set(self._names) - set(ema)
        if missing:
            raise RuntimeError(f"saved EMA lacks {len(missing)} parameters")
        assert self._ema is not None
        with torch.no_grad():
            for name, t in zip(self._names, self._ema, strict=True):
                t.copy_(ema[name])
        self._num_updates = int(state.get("num_updates", 1))
        self._last_time = None
        log.info(f"weight EMA restored ({self._num_updates} updates)")


def half_life_steps(decay: float) -> float:
    """Steps for a per-step ``decay`` to halve a weight: ``ln 0.5 / ln decay``."""
    return math.log(0.5) / math.log(decay)
