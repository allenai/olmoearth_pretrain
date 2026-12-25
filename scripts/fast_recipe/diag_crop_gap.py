"""Crop-gap diagnostic eval module (lean ViT-S): dump embeddings, inputs and probe predictions.

For ``checkpoint_sweep_evals.py`` only (TRAIN_SCRIPT_PATH), launched with
``launch_final_evals.sh ... --bins crop_gap``. Model, train module and components are
``lean_v13_small.py``'s (``diag_crop_gap_ref.py``: ``base_final_evals.py``'s, the
reference). The trainer keeps the official 32 tasks and adds three diagnostic tasks
(``eval_bins.CROP_GAP_BINS``), each an unchanged copy of an official config:

* Canada crops coarse ps4 (kNN, centre pixel);
* PASTIS year-aligned ps4 and ps1 (linear probe, per-pixel grid).

For these tasks ``DownstreamEvaluator._val_embed_probe`` is replaced (the official tasks
take the normal path). Each split (train, valid) is embedded ONCE with a wrapper that
emits [teacher location tokens | student[:128]], and the job writes, under
``OUT_ROOT/<checkpoint dir name>_step<N>/<config>/``:

* ``<split>_student_int8.npy``: the official readout (student[:128], int8 power
  scheme), every sample (PASTIS: every window, [N, 16, 16, 128]);
* ``<split>_labels.npy`` (int8, -1 = ignore);
* for a fixed subset of samples (Canada: all; PASTIS: every 31st train / 11th val window,
  ``<split>_sel_idx.npy`` = global window index, base sample = idx // 64, tile = idx % 64):
  ``<split>_sel_teacher.npy`` (float16), ``<split>_sel_student.npy`` (float16, before
  int8), and the model inputs as the model saw them (normalized):
  ``<split>_sel_{sentinel2_l2a,sentinel1,landsat}.npy`` (float16, [n, h, w, T, C];
  Canada: the centre 9x9 pixels), ``<split>_sel_<modality>_mask.npy`` (int8),
  ``<split>_sel_timestamps.npy``;
* PASTIS: ``val_pred_{student,teacher}.npy`` (uint8 [N, 16, 16]) from the official linear
  probe (LINEAR, lr, epochs, batch from the task config) trained on the full train
  split, on the student int8 readout and on the full teacher tokens (no int8), plus
  ``summary.json`` with both metric sets;
* Canada: the full teacher (``<split>_teacher.npy``, float16) as well, and the official
  kNN score in ``summary.json``.

The task's logged score is the student readout's (official settings, so it should be
within probe-RNG noise of the checkpoint's official score).
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import lean_v13_small as _recipe  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from eval_bins import CROP_GAP_TASKS  # noqa: E402
from fast_recipe_evals import final_eval_tasks  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from olmoearth_pretrain.evals.embedding_transforms import (  # noqa: E402
    dequantize_embeddings,
    quantize_embeddings,
)
from olmoearth_pretrain.evals.eval_wrapper import OlmoEarthEvalWrapper  # noqa: E402
from olmoearth_pretrain.evals.knn import run_knn  # noqa: E402
from olmoearth_pretrain.evals.linear_probe import (  # noqa: E402
    PROBE_TYPE_TO_CLASS,
    ProbeType,
    compute_metric,
    get_probe_predictions,
    train_probe,
)
from olmoearth_pretrain.evals.metrics import EvalTaskResult  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.train.callbacks.evaluator_callback import (  # noqa: E402
    DownstreamEvaluator,
)
from olmoearth_pretrain.train.masking import MaskedOlmoEarthSample  # noqa: E402

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/fast_recipe/diag_crop_gap.py"
OUT_ROOT = Path(
    os.environ.get(
        "CROP_GAP_OUT",
        "/weka/dfive-default/josiah/fast_recipe/research/crop_gap_data/runs",
    )
)

build_common_components = _recipe.build_common_components
build_model_config = _recipe.build_model_config
build_train_module_config = _recipe.build_train_module_config
build_dataloader_config = _recipe.build_dataloader_config
build_dataset_config = lc.build_dataset_config

STUDENT_DIM = 128
MODALITIES = ("sentinel2_l2a", "sentinel1", "landsat")
# diagnostic task -> (official config, kind); "grid" = per-pixel linear probe, "center"
# = centre-pixel kNN.
CROP_GAP: dict[str, tuple[str, str]] = {
    "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_cropgap": (
        "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128",
        "center",
    ),
    "pastis_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_cropgap": (
        "pastis_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_proj128",
        "grid",
    ),
    "pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_cropgap": (
        "pastis_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_proj128",
        "grid",
    ),
}
assert tuple(CROP_GAP) == CROP_GAP_TASKS, "eval_bins.CROP_GAP_BINS is out of date"
# Window subset kept with inputs and full-width embeddings (grid tasks): every k-th
# window in loader order (k coprime with the 64 tiles of a PASTIS sample).
SELECT_EVERY = {"train": 31, "valid": 11}
CENTER_CROP = 4  # centre tasks keep the centre (2r+1)^2 pixels of the inputs


def crop_gap_tasks() -> dict:
    """The diagnostic tasks: unchanged copies of the official configs."""
    official = final_eval_tasks()
    return {name: official[base] for name, (base, _) in CROP_GAP.items()}


def add_crop_gap_tasks(config: Any, module_path: str) -> Any:
    """A recipe's trainer config (with the 32 official tasks) plus the diagnostic tasks."""
    evaluator = config.callbacks["downstream_evaluator"]
    evaluator.tasks = {**evaluator.tasks, **crop_gap_tasks()}
    evaluator.beaker_eval_module_path = module_path
    return config


def build_trainer_config(common: CommonComponents):
    """lean_v13_small's trainer (32 official tasks, evals off) plus the diagnostics."""
    return add_crop_gap_tasks(_recipe.build_trainer_config(common), MODULE_PATH)


class _BothWrapper(OlmoEarthEvalWrapper):
    """Emits [teacher location tokens | student[:128]] per cell (grid or centre)."""

    teacher_dim = 0

    def _pool_location_tokens(self, encoder_output: dict[str, Any]) -> torch.Tensor:
        teacher = encoder_output["location_tokens"]
        self.teacher_dim = teacher.shape[-1]
        student = encoder_output["student_location_tokens"][..., :STUDENT_DIM]
        # float32 so the student slice is bit-identical to the official readout's
        grid = torch.cat([teacher.float(), student.float()], dim=-1)
        if self.spatial_pool:
            return grid
        if self.use_center_token:
            return self._extract_center_token(grid)
        raise ValueError("crop-gap tasks are per-pixel grids or centre tokens")


def _run_tag() -> str:
    ckpt = os.environ.get("CHECKPOINT_DIR", "unknown").rstrip("/")
    steps = os.environ.get("CHECKPOINT_STEPS", "x").replace(",", "-")
    return os.environ.get("CROP_GAP_TAG", f"{Path(ckpt).name}_step{steps}")


def _save(path: Path, arr: torch.Tensor | np.ndarray) -> None:
    arr = arr.numpy() if isinstance(arr, torch.Tensor) else arr
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.rename(path)
    logger.info(f"cropgap: wrote {path} {arr.shape} {arr.dtype}")


def _embed_split(
    loader: DataLoader,
    wrapper: _BothWrapper,
    kind: str,
    split: str,
    is_train: bool,
    keep_full_teacher: bool,
) -> dict[str, Any]:
    """One encoder pass: full student int8 + labels, teacher (full if asked), selection."""
    n_total = len(loader.dataset)  # type: ignore[arg-type]
    every = 1 if kind == "center" else SELECT_EVERY[split]
    device = wrapper.device
    teacher_full: torch.Tensor | None = None
    student_q: torch.Tensor | None = None
    labels_all: torch.Tensor | None = None
    sel: dict[str, list[torch.Tensor]] = {}
    pos = 0
    t0 = time.time()
    wrapper.eval()
    with torch.no_grad():
        for i, (sample, label) in enumerate(loader):
            b = label.shape[0]
            gidx = torch.arange(pos, pos + b)
            keep = (gidx % every) == 0
            if keep.any():
                sel.setdefault("idx", []).append(gidx[keep])
                for m in MODALITIES:
                    x = getattr(sample, m, None)
                    mk = getattr(
                        sample, MaskedOlmoEarthSample.get_masked_modality_name(m), None
                    )
                    if x is None or mk is None:
                        continue
                    x, mk = x[keep], mk[keep]
                    if kind == "center":
                        h, w = x.shape[1], x.shape[2]
                        r = slice(h // 2 - CENTER_CROP, h // 2 + CENTER_CROP + 1)
                        c = slice(w // 2 - CENTER_CROP, w // 2 + CENTER_CROP + 1)
                        x, mk = x[:, r, c], mk[:, r, c]
                    sel.setdefault(m, []).append(x.to(torch.float16))
                    sel.setdefault(f"{m}_mask", []).append(mk.to(torch.int8))
                if getattr(sample, "timestamps", None) is not None:
                    sel.setdefault("timestamps", []).append(sample.timestamps[keep])
            d = sample.as_dict()
            for key, val in d.items():
                d[key] = val.to(device=device)
            sample = MaskedOlmoEarthSample.from_dict(d)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                emb, label = wrapper(
                    masked_olmoearth_sample=sample, labels=label, is_train=is_train
                )
            emb = emb.cpu()
            td = wrapper.teacher_dim
            teacher, student = emb[..., :td], emb[..., td:]
            if student_q is None:
                student_q = torch.empty((n_total, *student.shape[1:]), dtype=torch.int8)
                labels_all = torch.empty((n_total, *label.shape[1:]), dtype=torch.long)
                if keep_full_teacher:
                    teacher_full = torch.empty(
                        (n_total, *teacher.shape[1:]), dtype=torch.bfloat16
                    )
            student_q[pos : pos + b] = quantize_embeddings(student)
            labels_all[pos : pos + b] = label.cpu().long()  # type: ignore[index]
            if teacher_full is not None:
                teacher_full[pos : pos + b] = teacher.to(torch.bfloat16)
            if keep.any():
                sel.setdefault("teacher", []).append(teacher[keep].to(torch.float16))
                sel.setdefault("student", []).append(student[keep].to(torch.float16))
            pos += b
            if i % 200 == 0:
                logger.info(
                    f"cropgap: {split} batch {i} ({pos}/{n_total}) {time.time() - t0:.0f}s"
                )
    if pos != n_total:
        raise RuntimeError(f"cropgap: {split} got {pos} samples, expected {n_total}")
    logger.info(f"cropgap: embedded {split} ({n_total}) in {time.time() - t0:.0f}s")
    return {
        "student_q": student_q,
        "labels": labels_all,
        "teacher_full": teacher_full,
        "sel": {k: torch.cat(v) for k, v in sel.items()},
    }


def _linear_probe(
    self: DownstreamEvaluator,
    train_emb: torch.Tensor,
    train_labels: torch.Tensor,
    val_emb: torch.Tensor,
    val_labels: torch.Tensor,
) -> tuple[Any, torch.Tensor]:
    """The official linear probe (train_and_eval_probe's path), returning val predictions."""
    config = self.config
    device = self.device or self.trainer.device
    num_patches = train_emb.shape[1] * train_emb.shape[2]
    per_side = int((config.height_width**2 / num_patches) ** 0.5)
    probe = PROBE_TYPE_TO_CLASS[ProbeType(self.probe_type)](
        in_dim=train_emb.shape[-1],
        num_classes=config.num_classes,
        task_type=config.task_type,
        num_output_pixels_per_side_of_patch=per_side,
    ).to(device)
    bs = self.probe_batch_size
    loader = DataLoader(
        TensorDataset(train_emb, train_labels),
        batch_size=bs,
        shuffle=True,
        drop_last=len(train_emb) % bs == 1,
    )
    probe = train_probe(
        probe=probe,
        data_loader=loader,
        lr=self.probe_lr,
        epochs=self.epochs,
        total_epochs=self.epochs,
        current_epoch=0,
        device=device,
        task_type=config.task_type,
        num_classes=config.num_classes,
        use_dice_loss=self.use_dice_loss,
    )
    preds, labels, scores = get_probe_predictions(
        data_loader=DataLoader(
            TensorDataset(val_emb, val_labels), batch_size=bs, shuffle=False
        ),
        probe=probe,
        device=device,
        probe_type=ProbeType(self.probe_type),
        task_type=config.task_type,
    )
    result = compute_metric(
        preds,
        labels,
        config.num_classes,
        config.task_type,
        primary_metric=self.primary_metric,
        primary_metric_class=self.primary_metric_class,
        scores=scores,
    )
    return result, preds


def _crop_gap_val(self: DownstreamEvaluator) -> EvalTaskResult:
    base, kind = CROP_GAP[self.evaluation_name]
    out = OUT_ROOT / _run_tag() / base
    out.mkdir(parents=True, exist_ok=True)
    model = self.trainer.train_module.model
    model = getattr(model, "encoder", model)
    wrapper = _BothWrapper(
        model,
        task_type=self.config.task_type,
        patch_size=self.patch_size,
        pooling_type=self.pooling_type,
        use_center_token=self.use_center_token,
        location_query_patch_size=self.location_query_patch_size,
    )
    t0 = time.time()
    data = {}
    for split in ("train", "valid"):
        loader = self._get_data_loader(split, self.embedding_batch_size)
        d = _embed_split(
            loader,
            wrapper,
            kind,
            split,
            is_train=split == "train",
            keep_full_teacher=True,
        )
        _save(out / f"{split}_student_int8.npy", d["student_q"])
        _save(out / f"{split}_labels.npy", d["labels"].to(torch.int8))
        for k, v in d["sel"].items():
            _save(out / f"{split}_sel_{k}.npy", v)
        if kind == "center":
            _save(out / f"{split}_teacher.npy", d["teacher_full"].to(torch.float16))
        data[split] = d
    summary: dict[str, Any] = {
        "task": self.evaluation_name,
        "official": base,
        "tag": _run_tag(),
        "teacher_dim": wrapper.teacher_dim,
        "embed_seconds": time.time() - t0,
    }
    tr, va = data["train"], data["valid"]
    device = self.device or self.trainer.device
    if kind == "center":
        results = {}
        for name, (a, b) in {
            "student": (
                dequantize_embeddings(tr["student_q"]),
                dequantize_embeddings(va["student_q"]),
            ),
            "teacher": (tr["teacher_full"].float(), va["teacher_full"].float()),
        }.items():
            res = run_knn(
                config=self.config,
                train_embeddings=a,
                train_labels=tr["labels"],
                val_embeddings=b,
                val_labels=va["labels"],
                test_embeddings=None,
                test_labels=None,
                device=device,
                primary_metric=self.primary_metric,
                primary_metric_class=self.primary_metric_class,
            )
            results[name] = res.val_result
            summary[f"{name}_metrics"] = res.val_result.metrics
            logger.info(f"cropgap: {base} {name} kNN {res.val_result.primary:.4f}")
        main = results["student"]
    else:
        results = {}
        for name in ("student", "teacher"):
            if name == "student":
                a = dequantize_embeddings(tr["student_q"])
                b = dequantize_embeddings(va["student_q"])
            else:
                a, b = tr["teacher_full"], va["teacher_full"]
            t1 = time.time()
            res, preds = _linear_probe(self, a, tr["labels"], b, va["labels"])
            del a, b
            _save(out / f"val_pred_{name}.npy", preds.to(torch.uint8))
            results[name] = res
            summary[f"{name}_metrics"] = res.metrics
            summary[f"{name}_probe_seconds"] = time.time() - t1
            logger.info(f"cropgap: {base} {name} LP {res.primary:.4f}")
        main = results["student"]
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    del data, tr, va
    torch.cuda.empty_cache()
    return EvalTaskResult(val_result=main, test_result=None)


_original_val_embed_probe = DownstreamEvaluator._val_embed_probe


def _patched_val_embed_probe(self: DownstreamEvaluator) -> EvalTaskResult:
    if self.evaluation_name not in CROP_GAP:
        return _original_val_embed_probe(self)
    return _crop_gap_val(self)


DownstreamEvaluator._val_embed_probe = _patched_val_embed_probe  # type: ignore[method-assign]
