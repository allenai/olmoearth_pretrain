"""Main finetuning training loop."""

from __future__ import annotations

import functools
import math
import os
import random
from logging import getLogger
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from olmo_core.train.trainer import Trainer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from olmoearth_pretrain.evals.datasets.configs import EvalDatasetConfig, TaskType
from olmoearth_pretrain.evals.finetune.checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from olmoearth_pretrain.evals.finetune.constants import (
    FREEZE_EPOCH_FRACTION,
    REG_STATS_MAX_BATCHES,
    SCHEDULER_COOLDOWN,
    SCHEDULER_FACTOR,
    SCHEDULER_MIN_LR,
    SCHEDULER_PATIENCE,
    UNFREEZE_LR_FACTOR,
)
from olmoearth_pretrain.evals.finetune.evaluate import (
    _reg_logits_to_pixel,
    _seg_logits_to_pixel,
    eval_cls,
    eval_reg,
    eval_seg,
)
from olmoearth_pretrain.evals.finetune.model import (
    DEFAULT_MULTILEVEL_BLOCKS,
    BackboneWithHead,
    HeadType,
    set_backbone_trainable,
    snapshot_state_dict,
    to_device,
)
from olmoearth_pretrain.evals.finetune.r4c_features import consistency_kl
from olmoearth_pretrain.evals.finetune.r4d_features import (
    L2SP,
    random_transpose,
    restore_drop_path,
    set_linear_drop_path,
    split_head_groups,
)
from olmoearth_pretrain.evals.linear_probe import (
    MaskedMSELoss,
    _compute_regression_target_stats,
    weighted_dice_loss,
)
from olmoearth_pretrain.evals.metrics import (
    EvalMetric,
    EvalResult,
    EvalTaskResult,
    metric_higher_is_better,
)
from olmoearth_pretrain.nn.token_merging import ToMeSettings
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample


def _primary_metric_higher_is_better(
    task_type: TaskType, primary_metric: EvalMetric | None
) -> bool:
    """Whether validation primary should be maximized (scheduler / best checkpoint)."""
    if task_type in (TaskType.PER_PIXEL_REGRESSION, TaskType.WINDOW_REGRESSION):
        # Regression defaults to NEG_RMSE (higher is better); respect explicit overrides.
        metric = primary_metric or EvalMetric.NEG_RMSE
        return metric_higher_is_better(metric)
    return True


logger = getLogger(__name__)

# Dense (per-pixel) and scalar (per-sample, one value from the pooled / center token)
# regression share target standardization, the masked MSE loss and eval_reg.
_REGRESSION_TYPES = (TaskType.PER_PIXEL_REGRESSION, TaskType.WINDOW_REGRESSION)


def random_flip(
    masked: MaskedOlmoEarthSample, label: torch.Tensor, keep_center: bool = False
) -> tuple[MaskedOlmoEarthSample, torch.Tensor]:
    """Per-sample random horizontal and vertical flips of the imagery and its label.

    Every (B, H, W, ...) tensor of the sample (spatial modalities and their masks) and a
    spatial label (B, H, W, ...) get the same flips; per-sample scalar labels, timestamps
    and non-spatial modalities are left as they are.

    keep_center: roll each flipped axis by one pixel so pixel (H // 2, W // 2) stays in
    place (a plain flip of an even-sized crop moves it to H // 2 - 1); for center-token
    tasks, whose label describes that pixel.
    """
    b = label.shape[0]
    hflip = torch.rand(b, device=label.device) < 0.5
    vflip = torch.rand(b, device=label.device) < 0.5

    shift = 1 if keep_center else 0

    def flip(x: torch.Tensor) -> torch.Tensor:
        shape = (b,) + (1,) * (x.dim() - 1)
        x = torch.where(hflip.to(x.device).view(shape), x.flip(2).roll(shift, 2), x)
        return torch.where(vflip.to(x.device).view(shape), x.flip(1).roll(shift, 1), x)

    d = masked.as_dict()
    for k, v in d.items():
        if k != "timestamps" and isinstance(v, torch.Tensor) and v.dim() >= 4:
            d[k] = flip(v)
    if label.dim() >= 3:
        label = flip(label)
    return MaskedOlmoEarthSample.from_dict(d), label


def llrd_param_groups(
    ft: BackboneWithHead, lr: float, decay: float
) -> list[dict[str, Any]]:
    """Layer-wise LR decay param groups, as rslearn's LayerDecayAdamW (Studio's FT default).

    With N encoder blocks: block i gets lr * decay ** (N - i), the patch embeddings and
    composite encodings get lr * decay ** N (layer 0, as block 0), and everything else
    (final norm, attention pooler, conv_skip, the FT head) gets lr.
    """
    num_layers = len(ft.backbone.blocks)
    groups: dict[int, list[nn.Parameter]] = {}
    for name, p in ft.named_parameters():
        layer = num_layers
        if name.startswith("backbone."):
            rel = name[len("backbone.") :]
            if rel.startswith("blocks."):
                layer = int(rel.split(".")[1])
            elif rel.startswith(("patch_embeddings.", "composite_encodings.")):
                layer = 0
        groups.setdefault(layer, []).append(p)
    out = []
    for layer in sorted(groups):
        group_lr = lr * decay ** (num_layers - layer)
        out.append({"params": groups[layer], "lr": group_lr})
        logger.info(
            f"LLRD group layer={layer} lr={group_lr:.3e} params={len(groups[layer])}"
        )
    return out


def _get_wandb_logger(trainer: Trainer) -> Any | None:
    """Return the wandb module from the OlmoEarth callback, if available."""
    from olmoearth_pretrain.train.callbacks.wandb import OlmoEarthWandBCallback

    for callback in trainer._iter_callbacks():
        if isinstance(callback, OlmoEarthWandBCallback) and callback.enabled:
            return callback.wandb
    return None


def _save_best_and_cleanup(
    best_state: dict[str, torch.Tensor],
    best_checkpoint_path: str | None,
    resume_checkpoint_path: str | None,
) -> None:
    """Save the best model checkpoint and remove the resume checkpoint."""
    if best_checkpoint_path is not None:
        dir_path = os.path.dirname(best_checkpoint_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        torch.save(best_state, best_checkpoint_path)
        logger.info(f"Saved best checkpoint to {best_checkpoint_path}")
    else:
        logger.info("No best checkpoint path provided, skipping saving best checkpoint")
    if resume_checkpoint_path and os.path.exists(resume_checkpoint_path):
        os.remove(resume_checkpoint_path)
        logger.info(f"Removed resume checkpoint {resume_checkpoint_path}")


def compute_eval_metrics(
    ft: nn.Module,
    task_config: EvalDatasetConfig,
    val_loader: DataLoader,
    test_loader: DataLoader | None,
    device: torch.device,
    patch_size: int,
    primary_metric: EvalMetric | None = None,
    primary_metric_class: int | None = None,
) -> EvalTaskResult:
    """Evaluate a finetuned model on val and test sets."""
    ft.eval()

    if task_config.task_type == TaskType.CLASSIFICATION:
        val_result = eval_cls(
            ft,
            val_loader,
            device,
            task_config.is_multilabel,
            primary_metric=primary_metric,
            primary_metric_class=primary_metric_class,
        )
    elif task_config.task_type in _REGRESSION_TYPES:
        val_result = eval_reg(
            ft,
            val_loader,
            device,
            primary_metric=primary_metric,
        )
    else:
        val_result = eval_seg(
            ft,
            val_loader,
            device,
            task_config.num_classes,
            patch_size,
            primary_metric=primary_metric,
            primary_metric_class=primary_metric_class,
        )

    test_result: EvalResult | None = None
    if test_loader is not None:
        if task_config.task_type == TaskType.CLASSIFICATION:
            test_result = eval_cls(
                ft,
                test_loader,
                device,
                task_config.is_multilabel,
                primary_metric=primary_metric,
                primary_metric_class=primary_metric_class,
            )
        elif task_config.task_type in _REGRESSION_TYPES:
            test_result = eval_reg(
                ft,
                test_loader,
                device,
                primary_metric=primary_metric,
            )
        else:
            test_result = eval_seg(
                ft,
                test_loader,
                device,
                task_config.num_classes,
                patch_size,
                primary_metric=primary_metric,
                primary_metric_class=primary_metric_class,
            )

    return EvalTaskResult(val_result=val_result, test_result=test_result)


def run_finetune_eval(
    *args: Any, drop_path: float | None = None, **kwargs: Any
) -> EvalTaskResult:
    """Finetune the model on a downstream task and evaluate (_run_finetune_eval).

    drop_path: linear-rule stochastic depth over the encoder blocks during this FT run
        (r4d_features.set_linear_drop_path); the encoder's own drop_path modules are put
        back afterwards (the encoder object is shared across tasks). None = keep them.
    """
    model = kwargs["model"]
    old = set_linear_drop_path(model, drop_path) if drop_path is not None else None
    try:
        return _run_finetune_eval(*args, **kwargs)
    finally:
        if old is not None:
            restore_drop_path(model, old)


def _run_finetune_eval(
    task_name: str,
    task_config: EvalDatasetConfig,
    trainer: Trainer,
    model: nn.Module,
    device: torch.device,
    lr: float,
    epochs: int,
    patch_size: int,
    pooling_type: str,
    use_pooled_tokens: bool,
    eval_on_encoder_tokens: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader | None,
    seed: int | None = None,
    best_checkpoint_path: str | None = None,
    resume_checkpoint_path: str | None = None,
    primary_metric: EvalMetric | None = None,
    primary_metric_class: int | None = None,
    ft_grad_accum_steps: int = 1,
    head_type: HeadType = "linear",
    use_dice_loss: bool = False,
    location_query_patch_size: int | None = None,
    linear_head_fix: bool = False,
    epoch_val_score_metrics: bool = True,
    random_flip_aug: bool = False,
    llrd_decay: float | None = None,
    llrd_head_warmup: bool = False,
    multilevel_blocks: tuple[int, ...] = DEFAULT_MULTILEVEL_BLOCKS,
    use_center_token: bool = False,
    tome_ratio: float = 0.0,
    tome_layers: int = 0,
    tome_proportional: bool = True,
    tome_pooler_merged: bool = False,
    mixres_fraction: float = 0.0,
    mixed_ps: int = 0,
    mixed_ps_prob: float = 0.5,
    mixed_ps_consistency_alpha: float = 0.0,
    mixed_ps_temperature: float = 2.0,
    timestep_pair_avg: str = "",
    random_transpose_aug: bool = False,
    head_lr_mult: float = 1.0,
    l2sp_alpha: float = 0.0,
    warmup_epochs: int = 0,
    label_smoothing: float = 0.0,
) -> EvalTaskResult:
    """Finetune the model on a downstream task and evaluate.

    random_flip_aug: per-sample random h/v flips of train batches (random_flip).
    llrd_decay: layer-wise LR decay (llrd_param_groups) with no frozen-backbone phase,
        as Studio's FT default (0.65); None = the frozen-then-unfrozen schedule.
    llrd_head_warmup: with llrd_decay, keep the frozen-backbone phase (first 20% of epochs,
        head only) and then unfreeze with the LLRD group LRs unchanged (no x0.1), as rslearn's
        SimpleFreeze composes with LayerDecayAdamW.
    use_center_token: per-sample tasks (classification, scalar regression) read the
        center cell of the token / location-token grid instead of pooling it (as the
        probe does); random flips then keep the center pixel in place.
    tome_ratio / tome_layers / tome_proportional: ToMe token merging in the encoder
        (nn/token_merging.py) for training and evaluation; ratio 0 = off.
    mixres_fraction: mixed-resolution tokens (nn/mixres.py) for training and
        evaluation; 0 = off.
    mixed_ps / mixed_ps_prob / mixed_ps_consistency_alpha / mixed_ps_temperature /
        timestep_pair_avg: the round-4 FTC options (DownstreamTaskConfig.ft_mixed_ps* /
        ft_timestep_pair_avg). Evaluation always runs at ``patch_size``.
    random_transpose_aug / head_lr_mult / l2sp_alpha / warmup_epochs / label_smoothing:
        the round-4 FTD knobs (DownstreamTaskConfig.ft_random_transpose / ft_head_lr_mult /
        ft_l2sp_alpha / ft_warmup_epochs / ft_label_smoothing; r4d_features.py). None of
        them changes evaluation.
    """
    if random_transpose_aug and not random_flip_aug:
        raise ValueError("ft_random_transpose needs ft_random_flip")
    if (head_lr_mult != 1.0 or l2sp_alpha > 0 or warmup_epochs) and (
        llrd_decay is None or llrd_head_warmup
    ):
        raise ValueError(
            "ft_head_lr_mult / ft_l2sp_alpha / ft_warmup_epochs need ft_llrd_decay "
            "without ft_llrd_head_warmup"
        )
    accum_steps = max(1, ft_grad_accum_steps)
    if seed is not None:
        logger.info(f"Setting finetune random seed to {seed}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    ft = BackboneWithHead(
        model=model,
        task_type=task_config.task_type,
        patch_size=patch_size,
        pooling_type=pooling_type,
        num_classes=task_config.num_classes,
        use_pooled_tokens=use_pooled_tokens,
        location_query_patch_size=location_query_patch_size,
        eval_on_encoder_tokens=eval_on_encoder_tokens,
        head_type=head_type,
        linear_head_fix=linear_head_fix,
        multilevel_blocks=multilevel_blocks,
        use_center_token=use_center_token,
        tome=(
            ToMeSettings(tome_ratio, tome_layers, tome_proportional, tome_pooler_merged)
            if tome_ratio > 0 and tome_layers > 0
            else None
        ),
        mixres_fraction=mixres_fraction,
        timestep_pair_avg=timestep_pair_avg,
    ).to(device)
    if mixed_ps:
        if mixed_ps_consistency_alpha > 0 and (
            task_config.task_type in _REGRESSION_TYPES or task_config.is_multilabel
        ):
            raise ValueError(
                "ft_mixed_ps_consistency_alpha supports single-label cls / segmentation"
            )
        if ft.pixel_space_output:
            raise ValueError("ft_mixed_ps needs the linear head")
        logger.info(
            f"Mixed-patch-size FT: train at ps {mixed_ps} "
            + (
                f"and {patch_size} (consistency alpha {mixed_ps_consistency_alpha}, "
                f"T {mixed_ps_temperature})"
                if mixed_ps_consistency_alpha > 0
                else f"(p={mixed_ps_prob}) or {patch_size}"
            )
            + f"; eval at ps {patch_size}"
        )
    # Own stream for the per-batch patch-size draw: flips etc. keep the baseline's RNG.
    ps_rng = random.Random(0 if seed is None else seed)

    # Trigger _init_head once with a tiny dry pass which initializes the head with the correct dimension.
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        sample_batch, label = next(iter(train_loader))
        _, _ = ft(to_device(sample_batch, device), label.to(device))

    if task_config.task_type in _REGRESSION_TYPES:
        # Standardize regression targets with train-label stats (as the linear probe
        # does). Without this the head starts near 0 against labels of order 100 (LFMC)
        # and AdamW cannot move it there in 50 epochs: constant predictions, R2 << 0.
        seen = []
        for j, (_, lab) in enumerate(train_loader):
            seen.append(lab.float().flatten())
            if j + 1 >= REG_STATS_MAX_BATCHES:
                break
        reg_mean, reg_std = _compute_regression_target_stats(torch.cat(seen))
        if reg_mean is not None and reg_std is not None:
            ft.reg_mean.fill_(reg_mean.item())
            ft.reg_std.fill_(reg_std.item())
            logger.info(
                f"Normalizing FT regression targets with mean={reg_mean.item():.4f}, "
                f"std={reg_std.item():.4f} (from {len(seen)} train batches)"
            )

    # If best checkpoint exists, load it and evaluate directly
    if best_checkpoint_path and os.path.exists(best_checkpoint_path):
        logger.info(f"Loading existing best checkpoint from {best_checkpoint_path}")
        state = torch.load(best_checkpoint_path, map_location=device)
        ft.load_state_dict(state)
        return compute_eval_metrics(
            ft,
            task_config,
            val_loader,
            test_loader,
            device,
            patch_size,
            primary_metric=primary_metric,
            primary_metric_class=primary_metric_class,
        )

    # Freeze the backbone for the first portion of epochs
    freeze_epochs = math.ceil(FREEZE_EPOCH_FRACTION * epochs) if epochs > 0 else 0
    if llrd_decay is not None and not llrd_head_warmup:
        freeze_epochs = 0
    backbone_unfrozen = freeze_epochs == 0
    if not backbone_unfrozen:
        set_backbone_trainable(ft.backbone, False)
        logger.info(
            f"Freezing backbone for the first {freeze_epochs} epoch(s) before unfreezing."
        )

    current_lr = lr
    if llrd_decay is not None:
        groups = llrd_param_groups(ft, current_lr, llrd_decay)
        if head_lr_mult != 1.0 or l2sp_alpha > 0:
            groups = split_head_groups(
                groups, ft, head_lr_mult, 0.0 if l2sp_alpha > 0 else None
            )
        opt = torch.optim.AdamW(groups)
    else:
        opt = torch.optim.AdamW(ft.parameters(), lr=current_lr)
    l2sp = L2SP(ft, l2sp_alpha) if l2sp_alpha > 0 else None
    # Target LR of every group (before any resume restores mid-warmup values).
    base_lrs = [group["lr"] for group in opt.param_groups]
    warmup_steps = warmup_epochs * math.ceil(len(train_loader) / accum_steps)
    if warmup_steps:
        logger.info(
            f"FT linear LR warmup over {warmup_epochs} epoch(s) = {warmup_steps} steps"
        )
    higher_is_better = _primary_metric_higher_is_better(
        task_config.task_type, primary_metric
    )
    scheduler = ReduceLROnPlateau(
        opt,
        mode="max" if higher_is_better else "min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=SCHEDULER_MIN_LR,
        cooldown=SCHEDULER_COOLDOWN,
    )
    if task_config.task_type == TaskType.CLASSIFICATION:
        loss_fn: Any = (
            nn.MultiLabelSoftMarginLoss()
            if task_config.is_multilabel
            else nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        )
        if label_smoothing:
            logger.info(f"FT label smoothing {label_smoothing}")
    elif task_config.task_type in _REGRESSION_TYPES:
        # Sparse labels (e.g. LFMC: NaN except at the labeled pixel), as in the probe.
        loss_fn = MaskedMSELoss()
    elif use_dice_loss:
        num_classes = task_config.num_classes
        loss_fn = functools.partial(weighted_dice_loss, num_classes=num_classes)
    else:
        loss_fn = nn.CrossEntropyLoss(ignore_index=-1)

    best_state = snapshot_state_dict(ft)
    best_val_metric = float("-inf") if higher_is_better else float("inf")
    start_epoch = 0

    # Resume from checkpoint if it exists
    if resume_checkpoint_path and os.path.exists(resume_checkpoint_path):
        ckpt = load_training_checkpoint(resume_checkpoint_path, device)
        start_epoch = ckpt["epoch"] + 1
        ft.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        best_state = ckpt["best_state"]
        best_val_metric = ckpt["best_val_metric"]
        backbone_unfrozen = ckpt["backbone_unfrozen"]
        # Handle backbone freeze state on resume
        set_backbone_trainable(ft.backbone, backbone_unfrozen)
        logger.info(
            f"Resumed from epoch {start_epoch}, best_val_metric={best_val_metric:.4f}, "
            f"backbone_unfrozen={backbone_unfrozen}"
        )

        # All epochs already completed in a previous run — save best, clean up, evaluate.
        if start_epoch >= epochs:
            logger.info(
                "All epochs already completed before preemption. "
                "Saving best checkpoint and evaluating."
            )
            ft.load_state_dict(best_state)
            _save_best_and_cleanup(
                best_state, best_checkpoint_path, resume_checkpoint_path
            )
            return compute_eval_metrics(
                ft,
                task_config,
                val_loader,
                test_loader,
                device,
                patch_size,
                primary_metric=primary_metric,
                primary_metric_class=primary_metric_class,
            )

    ft.train()
    wandb_logger = _get_wandb_logger(trainer)
    num_batches = len(train_loader)
    if accum_steps > 1:
        eff_bs = train_loader.batch_size
        if eff_bs is not None:
            logger.info(
                "Finetune grad accumulation: "
                f"batch_size={eff_bs}, accum_steps={accum_steps}, "
                f"effective batch_size={eff_bs * accum_steps}"
            )

    for epoch in range(start_epoch, epochs):
        # Reset epoch and global step
        trainer.global_step = epoch * len(train_loader)
        trainer.epoch = epoch + 1

        if not backbone_unfrozen and epoch >= freeze_epochs:
            set_backbone_trainable(ft.backbone, True)
            backbone_unfrozen = True
            if llrd_decay is not None:
                logger.info("Backbone unfrozen; keeping the LLRD group learning rates.")
            else:
                current_lr = lr * UNFREEZE_LR_FACTOR
                for group in opt.param_groups:
                    group["lr"] = current_lr
                logger.info(
                    "Backbone unfrozen; reducing optimizer learning rate to "
                    f"{current_lr:.3e} for remaining epochs."
                )

        for i, (masked, label) in enumerate(train_loader):
            if epoch < warmup_epochs and i % accum_steps == 0:
                opt_step = (
                    epoch * math.ceil(num_batches / accum_steps) + i // accum_steps
                )
                for group, base_lr in zip(opt.param_groups, base_lrs):
                    group["lr"] = base_lr * min(1.0, (opt_step + 1) / warmup_steps)
            label = label.to(device=device)
            masked = to_device(masked, device)
            if random_flip_aug:
                masked, label = random_flip(masked, label, keep_center=use_center_token)
                if random_transpose_aug:
                    masked, label = random_transpose(masked, label)
            teacher_logits = None
            if mixed_ps and mixed_ps_consistency_alpha > 0:
                # FT6b: the fine-patch pass first (task loss, own backward so only one
                # graph is alive at a time); its logits are the consistency target.
                ft.wrapper.patch_size = mixed_ps
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    fine_logits, fine_label = ft(masked, label)
                    if task_config.task_type == TaskType.SEGMENTATION:
                        fine_logits = _seg_logits_to_pixel(
                            fine_logits,
                            fine_label,
                            ft.pixel_space_output,
                            task_config.num_classes,
                            ft.logit_patch,
                        )
                    fine_loss = loss_fn(fine_logits, fine_label)
                (0.5 * fine_loss / accum_steps).backward()
                teacher_logits = fine_logits.detach()
                del fine_logits, fine_loss
                ft.wrapper.patch_size = patch_size
            elif mixed_ps:
                # FT6a: one patch size per batch.
                ft.wrapper.patch_size = (
                    mixed_ps if ps_rng.random() < mixed_ps_prob else patch_size
                )
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits, label = ft(masked, label)
                if task_config.task_type == TaskType.SEGMENTATION:
                    logits = _seg_logits_to_pixel(
                        logits,
                        label,
                        ft.pixel_space_output,
                        task_config.num_classes,
                        ft.logit_patch,
                    )
                if task_config.task_type in _REGRESSION_TYPES:
                    reg_logits = _reg_logits_to_pixel(
                        logits, label, ft.pixel_space_output
                    )
                    # Loss on standardized values (head output units).
                    raw_loss = loss_fn(
                        (reg_logits - ft.reg_mean) / ft.reg_std,
                        (label.float() - ft.reg_mean) / ft.reg_std,
                    )
                else:
                    raw_loss = loss_fn(logits, label)
                if teacher_logits is not None:
                    a = mixed_ps_consistency_alpha
                    raw_loss = 0.5 * (
                        (1 - a) * raw_loss
                        + a
                        * consistency_kl(
                            logits,
                            teacher_logits,
                            label,
                            task_config.task_type,
                            mixed_ps_temperature,
                        )
                    )
                loss = raw_loss / accum_steps
                if wandb_logger is not None:
                    wandb_logger.log(
                        {
                            f"{task_name}_step": epoch * num_batches + i,
                            f"{task_name}/train_loss": raw_loss.item(),
                        }
                    )
                logger.info(
                    f"Finetune Epoch [{epoch + 1}/{epochs}] Step [{i + 1}/{len(train_loader)}] Loss: {raw_loss.item():.4f}"
                )
            if mixed_ps:
                ft.wrapper.patch_size = patch_size
            loss.backward()
            if (i + 1) % accum_steps == 0 or (i + 1) == num_batches:
                if l2sp is not None:
                    l2sp.add_grad(
                        log=i == num_batches - 1
                        or (epoch == start_epoch and i < accum_steps * 3)
                    )
                opt.step()
                opt.zero_grad()

        if task_config.task_type == TaskType.CLASSIFICATION:
            val_result = eval_cls(
                ft,
                val_loader,
                device,
                task_config.is_multilabel,
                primary_metric=primary_metric,
                primary_metric_class=primary_metric_class,
            )
        elif task_config.task_type in _REGRESSION_TYPES:
            val_result = eval_reg(
                ft,
                val_loader,
                device,
                primary_metric=primary_metric,
            )
        else:
            val_result = eval_seg(
                ft,
                val_loader,
                device,
                task_config.num_classes,
                patch_size,
                primary_metric=primary_metric,
                primary_metric_class=primary_metric_class,
                score_metrics=epoch_val_score_metrics
                or primary_metric in (EvalMetric.AUROC, EvalMetric.PRAUC),
            )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        if wandb_logger is not None:
            log_dict: dict[str, float] = {
                f"{task_name}_step": (epoch + 1) * num_batches,
                f"{task_name}/val_metric": val_result.primary,
            }
            for metric_key, metric_val in val_result.metrics.items():
                if metric_key != val_result.primary_metric_key:
                    log_dict[f"{task_name}/val_{metric_key}"] = metric_val
            wandb_logger.log(log_dict)
        logger.info(
            f"Finetune Epoch [{epoch + 1}/{epochs}] Validation Metric: {val_result.primary:.4f}"
        )
        if epoch < warmup_epochs:
            if epoch + 1 == warmup_epochs:
                for group, base_lr in zip(opt.param_groups, base_lrs):
                    group["lr"] = base_lr
        else:
            scheduler.step(val_result.primary)

        improved = (
            val_result.primary > best_val_metric
            if higher_is_better
            else val_result.primary < best_val_metric
        )
        if improved:
            best_val_metric = val_result.primary
            best_state = snapshot_state_dict(ft)
            logger.info(
                f"New best validation metric {best_val_metric:.4f} at epoch {epoch + 1}"
            )

        # Save resumable checkpoint at end of each epoch
        if resume_checkpoint_path:
            save_training_checkpoint(
                path=resume_checkpoint_path,
                epoch=epoch,
                model_state=snapshot_state_dict(ft),
                optimizer_state=opt.state_dict(),
                scheduler_state=scheduler.state_dict(),
                best_state=best_state,
                best_val_metric=best_val_metric,
                backbone_unfrozen=backbone_unfrozen,
            )

        ft.train()

    ft.load_state_dict(best_state)
    _save_best_and_cleanup(best_state, best_checkpoint_path, resume_checkpoint_path)
    return compute_eval_metrics(
        ft,
        task_config,
        val_loader,
        test_loader,
        device,
        patch_size,
        primary_metric=primary_metric,
        primary_metric_class=primary_metric_class,
    )
