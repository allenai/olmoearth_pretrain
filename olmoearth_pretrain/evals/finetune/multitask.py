"""Multi-task intermediate fine-tuning (round 4 FT8, 2026-12-21).

One encoder is fine-tuned jointly on the TRAIN splits of several FT tasks, each with its
own head (BackboneWithHead instances sharing the backbone). Every optimizer step trains
on one batch of one task; tasks are visited in a shuffled round-robin, so each task gets
the same number of steps whatever its train-set size (task-balanced sampling). No
validation data is read: the schedule is a fixed per-step cosine (linear warmup over
COSINE_WARMUP_FRACTION) and the final encoder is saved. The normal per-task FT then
starts from that encoder (DownstreamTaskConfig.ft_init_backbone_path) with fresh heads.
"""

from __future__ import annotations

import functools
import os
import random
from collections.abc import Iterator
from dataclasses import dataclass
from logging import getLogger
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from olmoearth_pretrain.evals.datasets.configs import EvalDatasetConfig, TaskType
from olmoearth_pretrain.evals.finetune.constants import COSINE_WARMUP_FRACTION
from olmoearth_pretrain.evals.finetune.evaluate import _seg_logits_to_pixel
from olmoearth_pretrain.evals.finetune.model import (
    BackboneWithHead,
    HeadType,
    snapshot_state_dict,
    to_device,
)
from olmoearth_pretrain.evals.finetune.train import (
    cosine_with_warmup,
    llrd_param_groups,
    random_flip,
)
from olmoearth_pretrain.evals.linear_probe import weighted_dice_loss

logger = getLogger(__name__)

# Steps between resumable checkpoints / loss log lines.
SAVE_INTERVAL_STEPS = 1000
LOG_INTERVAL_STEPS = 50


@dataclass
class MultiTaskSpec:
    """One task of the joint fine-tuning: its train loader and head geometry."""

    name: str
    task_config: EvalDatasetConfig
    train_loader: DataLoader
    patch_size: int
    pooling_type: str
    epochs: int
    use_pooled_tokens: bool = False
    eval_on_encoder_tokens: bool = False
    location_query_patch_size: int | None = None
    head_type: HeadType = "linear"
    linear_head_fix: bool = False
    use_center_token: bool = False
    use_dice_loss: bool = False
    random_flip_aug: bool = False


def multitask_total_steps(specs: list[MultiTaskSpec], step_fraction: float) -> int:
    """step_fraction of the summed per-task FT budgets (epochs x batches per epoch)."""
    budget = sum(s.epochs * len(s.train_loader) for s in specs)
    return max(1, round(step_fraction * budget))


def task_order(num_tasks: int, total_steps: int, seed: int) -> list[int]:
    """Task index of every step: shuffled round-robin cycles (equal steps per task)."""
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < total_steps:
        cycle = list(range(num_tasks))
        rng.shuffle(cycle)
        order.extend(cycle)
    return order[:total_steps]


def _cycle(loader: DataLoader) -> Iterator[Any]:
    """Iterate a loader forever (a new shuffled epoch each time it is exhausted)."""
    while True:
        yield from loader


def _loss_fn(spec: MultiTaskSpec) -> Any:
    task_type = spec.task_config.task_type
    if task_type == TaskType.CLASSIFICATION:
        return (
            nn.MultiLabelSoftMarginLoss()
            if spec.task_config.is_multilabel
            else nn.CrossEntropyLoss()
        )
    if task_type == TaskType.SEGMENTATION:
        if spec.use_dice_loss:
            return functools.partial(
                weighted_dice_loss, num_classes=spec.task_config.num_classes
            )
        return nn.CrossEntropyLoss(ignore_index=-1)
    raise NotImplementedError(
        f"multi-task FT supports classification and segmentation tasks, got "
        f"{task_type} for {spec.name}"
    )


def multitask_param_groups(
    fts: list[BackboneWithHead], lr: float, llrd_decay: float
) -> list[dict[str, Any]]:
    """LLRD groups of the shared backbone (+ the first head) and one group of other heads."""
    groups = llrd_param_groups(fts[0], lr, llrd_decay)
    seen = {id(p) for g in groups for p in g["params"]}
    rest: list[nn.Parameter] = []
    for ft in fts[1:]:
        for p in ft.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                rest.append(p)
    if rest:
        groups.append({"params": rest, "lr": lr})
    return groups


def run_multitask_finetune(
    specs: list[MultiTaskSpec],
    model: nn.Module,
    device: torch.device,
    lr: float,
    out_path: str,
    step_fraction: float = 1.0 / 3.0,
    llrd_decay: float = 0.65,
    seed: int = 42,
    total_steps: int | None = None,
    wandb_logger: Any | None = None,
) -> int:
    """Jointly fine-tune ``model`` on every spec's train split; save its state to out_path.

    Returns the number of optimizer steps. ``out_path`` gets ``model.state_dict()`` (the
    backbone only, loadable through ft_init_backbone_path); ``out_path + ".last"`` is the
    resumable checkpoint (removed at the end). If out_path exists nothing is trained.
    """
    if os.path.exists(out_path):
        logger.info(f"Multi-task FT encoder {out_path} already exists, skipping.")
        return 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    fts = [
        BackboneWithHead(
            model=model,
            task_type=s.task_config.task_type,
            patch_size=s.patch_size,
            pooling_type=s.pooling_type,
            num_classes=s.task_config.num_classes,
            use_pooled_tokens=s.use_pooled_tokens,
            location_query_patch_size=s.location_query_patch_size,
            eval_on_encoder_tokens=s.eval_on_encoder_tokens,
            head_type=s.head_type,
            linear_head_fix=s.linear_head_fix,
            use_center_token=s.use_center_token,
        ).to(device)
        for s in specs
    ]
    loss_fns = [_loss_fn(s) for s in specs]
    iters = [_cycle(s.train_loader) for s in specs]
    # Dry pass per task to size its head.
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        for ft, s in zip(fts, specs):
            sample_batch, label = next(iter(s.train_loader))
            ft(to_device(sample_batch, device), label.to(device))

    if total_steps is None:
        total_steps = multitask_total_steps(specs, step_fraction)
    order = task_order(len(specs), total_steps, seed)
    opt = torch.optim.AdamW(multitask_param_groups(fts, lr, llrd_decay))
    warmup_steps = max(1, round(COSINE_WARMUP_FRACTION * total_steps))
    scheduler = LambdaLR(opt, cosine_with_warmup(total_steps, warmup_steps))
    logger.info(
        f"Multi-task FT: {len(specs)} tasks, {total_steps} steps "
        f"({warmup_steps} warmup), lr {lr:g}, LLRD {llrd_decay:g}; per-task budgets "
        f"{ {s.name: s.epochs * len(s.train_loader) for s in specs} }"
    )

    start_step = 0
    last_path = out_path + ".last"
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        for ft, head_state in zip(fts, ckpt["heads"]):
            ft._head.load_state_dict(head_state)
        opt.load_state_dict(ckpt["opt"])
        scheduler.load_state_dict(ckpt["sched"])
        start_step = ckpt["step"]
        logger.info(f"Multi-task FT resumed from {last_path} at step {start_step}")

    for ft in fts:
        ft.train()
    running = [0.0] * len(specs)
    counts = [0] * len(specs)
    for step in range(start_step, total_steps):
        t = order[step]
        ft, spec = fts[t], specs[t]
        masked, label = next(iters[t])
        label = label.to(device=device)
        masked = to_device(masked, device)
        if spec.random_flip_aug:
            masked, label = random_flip(
                masked, label, keep_center=spec.use_center_token
            )
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits, label = ft(masked, label)
            if spec.task_config.task_type == TaskType.SEGMENTATION:
                logits = _seg_logits_to_pixel(
                    logits,
                    label,
                    ft.pixel_space_output,
                    spec.task_config.num_classes,
                    ft.logit_patch,
                )
            loss = loss_fns[t](logits, label)
        loss.backward()
        opt.step()
        opt.zero_grad()
        scheduler.step()
        running[t] += loss.item()
        counts[t] += 1
        if (step + 1) % LOG_INTERVAL_STEPS == 0 or step + 1 == total_steps:
            means = {
                s.name: running[i] / counts[i]
                for i, s in enumerate(specs)
                if counts[i] > 0
            }
            logger.info(
                f"Multi-task FT step [{step + 1}/{total_steps}] mean loss per task: "
                + ", ".join(f"{k}={v:.4f}" for k, v in means.items())
            )
            if wandb_logger is not None:
                wandb_logger.log(
                    {
                        "multitask_ft_step": step + 1,
                        **{f"multitask_ft/{k}_loss": v for k, v in means.items()},
                    }
                )
            running = [0.0] * len(specs)
            counts = [0] * len(specs)
        if (step + 1) % SAVE_INTERVAL_STEPS == 0 and step + 1 < total_steps:
            _atomic_save(
                {
                    "model": snapshot_state_dict(model),
                    "heads": [snapshot_state_dict(ft._head) for ft in fts],
                    "opt": opt.state_dict(),
                    "sched": scheduler.state_dict(),
                    "step": step + 1,
                },
                last_path,
            )

    _atomic_save(snapshot_state_dict(model), out_path)
    logger.info(f"Saved multi-task FT encoder to {out_path}")
    if os.path.exists(last_path):
        os.remove(last_path)
    return total_steps - start_step


def _atomic_save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
