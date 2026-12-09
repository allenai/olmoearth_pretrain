"""Same-seed reproducibility check of the RC recipe on GPU.

Runs ``rc_ld1_pixtgt_offset_pix512.py`` for ``REPRO_STEPS`` steps (default 300) with no
checkpoints or evals and logs, every step on rank 0 and at full precision, the train
metrics, the all-reduced gradient norm and a fingerprint of rank 0's gradients before
the all-reduce (float64 sum and sum of squares over every parameter's gradient), plus a
SHA-256 of each rank's parameters after the last step. Launch
the same run name twice and diff the ``REPRO`` lines.

A run name ending in ``_det`` also turns on ``torch.use_deterministic_algorithms(True)``
with ``CUBLAS_WORKSPACE_CONFIG=:4096:8``. Without ``warn_only`` this switches SDPA's
Flash and Memory-Efficient backward to their deterministic kernels (with ``warn_only``
they stay non-deterministic), and any op with no deterministic CUDA kernel raises.
"""

import hashlib
import logging
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from olmo_core.distributed.utils import get_rank  # noqa: E402
from olmo_core.train.callbacks import Callback  # noqa: E402
from olmo_core.train.common import Duration, LoadStrategy  # noqa: E402
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_common_components as _rc_build_common_components,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_dataloader_config,
    build_dataset_config,
    build_model_config,
    build_train_module_config,
    build_visualize_config,
)
from rc_ld1_pixtgt_offset_pix512 import (  # noqa: E402
    build_trainer_config as _rc_build_trainer_config,
)

from olmoearth_pretrain.internal.experiment import CommonComponents, main  # noqa: E402

logger = logging.getLogger(__name__)

REPRO_STEPS = int(os.environ.get("REPRO_STEPS", "300"))
WANDB_PROJECT = "josiahs_v1_3_repro"


class ReproFingerprintCallback(Callback):
    """Log the train metrics and a gradient fingerprint every step."""

    def pre_optim_step(self) -> None:
        """Fingerprint this rank's gradients (the all-reduce runs in optim_step)."""
        grads = [
            p.grad
            for p in self.trainer.train_module.model.parameters()
            if p.grad is not None
        ]
        total = torch.stack([g.double().sum() for g in grads]).sum()
        squares = torch.stack([g.double().square().sum() for g in grads]).sum()
        if get_rank() == 0:
            logger.info(
                f"REPRO grad step={self.step} sum={total.item()!r} sq={squares.item()!r}"
            )

    def log_metrics(self, step: int, metrics: dict[str, float]) -> None:
        """Log the reduced train metrics and gradient norm at full precision."""
        if get_rank() == 0:
            keys = sorted(k for k in metrics if k.startswith("train/")) + [
                "optim/total grad norm"
            ]
            values = " ".join(f"{k}={metrics[k]!r}" for k in keys if k in metrics)
            logger.info(f"REPRO metrics step={step} {values}")

    def post_train(self) -> None:
        """Hash this rank's parameters after the last step."""
        h = hashlib.sha256()
        for p in self.trainer.train_module.model.parameters():
            h.update(p.detach().float().cpu().numpy().tobytes())
        logger.info(f"REPRO params rank={get_rank()} step={self.step} {h.hexdigest()}")


def build_common_components(*args, **kwargs) -> CommonComponents:
    """The RC components; a ``_det`` run name turns on deterministic algorithms."""
    common = _rc_build_common_components(*args, **kwargs)
    if common.run_name.endswith("_det"):
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    return common


def build_trainer_config(common: CommonComponents):
    """The RC trainer for REPRO_STEPS steps, per-step metrics, no evals or checkpoints."""
    trainer_config = _rc_build_trainer_config(common)
    trainer_config.max_duration = Duration.steps(REPRO_STEPS)
    trainer_config.metrics_collect_interval = 1
    trainer_config.load_strategy = LoadStrategy.never
    trainer_config.callbacks["checkpointer"].enabled = False
    trainer_config.callbacks.pop("downstream_evaluator", None)
    trainer_config.callbacks["wandb"].project = WANDB_PROJECT
    trainer_config.add_callback("repro_fingerprint", ReproFingerprintCallback())
    return trainer_config


if __name__ == "__main__":
    main(
        common_components_builder=build_common_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        dataset_config_builder=build_dataset_config,
        dataloader_config_builder=build_dataloader_config,
        trainer_config_builder=build_trainer_config,
        visualize_config_builder=build_visualize_config,
    )
