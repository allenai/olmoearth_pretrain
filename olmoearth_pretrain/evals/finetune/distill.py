"""Task-level knowledge distillation for fine-tuning (O2, 2026-12-10).

A fine-tuned teacher's train-set outputs are cached once per task
(dump_teacher_logits), then a student is fine-tuned with
(1 - alpha) * task loss + alpha * T^2 * KL(teacher || student) at temperature T.

Cache layout (one .npy per task, fp16, rows in train-pack order, unflipped):
    classification   (N, C)
    segmentation     (N, H, W, C)  at label resolution (channels last, so the
                     train-time random_flip flips it with the label)
plus <path>.json with the shape and provenance.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from olmoearth_pretrain.evals.datasets.configs import EvalDatasetConfig, TaskType
from olmoearth_pretrain.evals.datasets.utils import eval_collate_fn_variable_time
from olmoearth_pretrain.evals.finetune.evaluate import _seg_logits_to_pixel
from olmoearth_pretrain.evals.finetune.model import BackboneWithHead, to_device

logger = logging.getLogger(__name__)

KD_TASK_TYPES = (TaskType.CLASSIFICATION, TaskType.SEGMENTATION)


class WithTeacherLogits(Dataset):
    """Wrap a (sample, label) dataset to also return the cached teacher logits."""

    def __init__(self, base: Any, logits_path: str) -> None:
        """base: a PackedEvalDataset (its `indices`, if any, map to pack rows)."""
        self.base = base
        self.logits_path = logits_path
        n = np.load(logits_path, mmap_mode="r").shape[0]
        n_pack = base.meta["n"]
        if n != n_pack:
            raise ValueError(
                f"teacher logits {logits_path} have {n} rows, pack {n_pack}"
            )
        self._logits: np.ndarray | None = None

    def __len__(self) -> int:
        """Same length as the wrapped dataset."""
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[Any, torch.Tensor, torch.Tensor]:
        """(sample, label, teacher logits) for one row."""
        if self._logits is None:  # memory-map lazily, per worker
            self._logits = np.load(self.logits_path, mmap_mode="r")
        sample, label = self.base[idx]
        i = idx if self.base.indices is None else self.base.indices[idx]
        return sample, label, torch.from_numpy(np.array(self._logits[i]))


def collate_with_teacher(
    batch: list[tuple[Any, torch.Tensor, torch.Tensor]],
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """eval_collate_fn_variable_time plus stacked teacher logits."""
    masked, label = eval_collate_fn_variable_time([(s, lab) for s, lab, _ in batch])
    return masked, label, torch.stack([t for _, _, t in batch])


@torch.no_grad()
def dump_teacher_logits(
    ft: BackboneWithHead,
    loader: DataLoader,
    path: str,
    task_config: EvalDatasetConfig,
    device: torch.device,
    provenance: dict[str, Any],
) -> None:
    """Write the model's outputs on every row of an unshuffled, unflipped train loader."""
    if task_config.task_type not in KD_TASK_TYPES or task_config.is_multilabel:
        raise ValueError(
            f"teacher logits only for single-label cls / seg, not {task_config}"
        )
    ft.eval()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.npy"
    out: np.ndarray | None = None
    n_total = len(loader.dataset)  # type: ignore[arg-type]
    row = 0
    for masked, label in loader:
        label = label.to(device)
        masked = to_device(masked, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits, label = ft(masked, label, is_train=False)
            if task_config.task_type == TaskType.SEGMENTATION:
                logits = _seg_logits_to_pixel(
                    logits,
                    label,
                    ft.pixel_space_output,
                    task_config.num_classes,
                    ft.logit_patch,
                ).permute(0, 2, 3, 1)  # (B, H, W, C)
        a = logits.float().cpu().numpy().astype(np.float16)
        if out is None:
            out = np.lib.format.open_memmap(
                tmp, mode="w+", dtype=np.float16, shape=(n_total,) + a.shape[1:]
            )
        out[row : row + len(a)] = a
        row += len(a)
        if row % (50 * len(a)) < len(a):
            logger.info(f"teacher logits: {row}/{n_total}")
    assert out is not None and row == n_total, (row, n_total)
    out.flush()
    del out
    os.replace(tmp, path)
    meta = dict(provenance, n=n_total, path=path, task_type=str(task_config.task_type))
    meta["shape"] = list(np.load(path, mmap_mode="r").shape)
    with open(f"{path}.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    logger.info(f"wrote teacher logits {path} {meta['shape']}")
    ft.train()


def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    label: torch.Tensor,
    task_type: TaskType,
    temperature: float,
) -> torch.Tensor:
    """T^2 * KL(softmax(teacher / T) || softmax(student / T)).

    classification: student (B, C), teacher (B, C); mean over samples.
    segmentation: student (B, C, H, W), teacher (B, H, W, C); mean over labeled
    pixels (label != -1), the pixels the task loss sees.
    """
    t = temperature
    s = student_logits.float() / t
    te = teacher_logits.to(s.device).float() / t
    if task_type == TaskType.SEGMENTATION:
        s = s.permute(0, 2, 3, 1)  # (B, H, W, C), as the cache
    logp_s = F.log_softmax(s, dim=-1)
    logp_t = F.log_softmax(te, dim=-1)
    kl = (logp_t.exp() * (logp_t - logp_s)).sum(-1)  # (B,) or (B, H, W)
    if task_type == TaskType.SEGMENTATION:
        valid = label != -1
        kl = kl[valid] if valid.any() else kl.new_zeros(1)
    return kl.mean() * (t * t)
