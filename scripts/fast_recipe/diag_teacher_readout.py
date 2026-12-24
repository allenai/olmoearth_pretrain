"""Diagnostic eval module (lean ViT-S): is the detached 128-d student a bottleneck?

For ``checkpoint_sweep_evals.py`` only (TRAIN_SCRIPT_PATH). Model, train module and
components are ``lean_v13_small.py``'s; the trainer carries the official 32 final-eval
tasks unchanged plus the diagnostic tasks below (``eval_bins.DIAG_TEACHER_BINS``,
launcher ``--bins diag_teacher``), which score one checkpoint's configs under several
readouts:

* ``*_diag_student128_int8``: the student's 128 dims with the int8 round trip -- the
  official readout, so it should match the checkpoint's official score;
* ``*_diag_student128_noq``: the same without the int8 round trip;
* ``*_diag_teacher_int8`` / ``*_diag_teacher_noq``: the teacher location tokens
  (``location_tokens``, the pooler width: 384 at ViT-S), with / without int8 (the int8
  power scheme clips above |x| = 0.99, which the teacher tokens are not scaled for);
* ``*_diag_teacher_pca128_noq``: the teacher tokens reduced to 128 dims by a PCA fit on
  the train split (``DownstreamTaskConfig.embedding_dim``).

Configs: africa_crop_mask ps1 and canada_crops_coarse ps4 (kNN, all five readouts) and
PASTIS year-aligned ps4 (linear probe; student128_noq, teacher_noq and teacher_pca128_noq:
each PASTIS readout costs a ~15 min probe; the int8 student is the checkpoint's official
``screen2`` PASTIS score). Every other setting (16x16 windows, per-pixel queries at ps4,
centre pixel, kNN k=20, balanced trials, probe) is the official config's.

Each config is embedded ONCE: the readouts of a config share one encoder pass (cached
for its train and val splits, one tensor per source), so the job costs about one
screen2 plus the probes. This is done by patching ``DownstreamEvaluator._get_embeddings``
when this module is loaded, for the diagnostic task names only; the official tasks take
the normal path.

Other recipes reuse this with :func:`add_diag_tasks` (``diag_teacher_readout_ref.py``:
the reference's ``base_final_evals.py``, ViT-B, 768-d teacher).
"""

import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lean_common as lc  # noqa: E402
import lean_v13_small as _recipe  # noqa: E402
import torch  # noqa: E402
from einops import reduce  # noqa: E402
from eval_bins import DIAG_TEACHER_TASKS  # noqa: E402
from fast_recipe_evals import final_eval_tasks  # noqa: E402

from olmoearth_pretrain.evals.embeddings import (  # noqa: E402
    get_embeddings,
    normalize_and_quantize,
)
from olmoearth_pretrain.evals.eval_wrapper import OlmoEarthEvalWrapper  # noqa: E402
from olmoearth_pretrain.internal.experiment import CommonComponents  # noqa: E402
from olmoearth_pretrain.train.callbacks.evaluator_callback import (  # noqa: E402
    DownstreamEvaluator,
    EvalMode,
)

logger = logging.getLogger(__name__)

MODULE_PATH = "scripts/fast_recipe/diag_teacher_readout.py"

build_common_components = _recipe.build_common_components
build_model_config = _recipe.build_model_config
build_train_module_config = _recipe.build_train_module_config
build_dataloader_config = _recipe.build_dataloader_config
build_dataset_config = lc.build_dataset_config

STUDENT_DIM = 128
# readout suffix -> (source, int8 round trip, PCA dims)
READOUTS: dict[str, tuple[str, bool, int | None]] = {
    "diag_student128_int8": ("student", True, None),
    "diag_student128_noq": ("student", False, None),
    "diag_teacher_int8": ("teacher", True, None),
    "diag_teacher_noq": ("teacher", False, None),
    "diag_teacher_pca128_noq": ("teacher", False, STUDENT_DIM),
}
# official config -> readouts scored on it
CONFIGS: dict[str, tuple[str, ...]] = {
    "africa_crop_mask_year_aligned_ws16_ps1_sentinel1_sentinel2_landsat_knn_proj128": tuple(
        READOUTS
    ),
    "canada_crops_coarse_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_knn_proj128": tuple(
        READOUTS
    ),
    "pastis_year_aligned_ws16_ps4_sentinel1_sentinel2_landsat_proj128": (
        "diag_student128_noq",
        "diag_teacher_noq",
        "diag_teacher_pca128_noq",
    ),
}


def _diag_name(official: str, readout: str) -> str:
    return official.removesuffix("_proj128") + "_" + readout


# diagnostic task name -> (official config it reads, source)
DIAG: dict[str, tuple[str, str]] = {
    _diag_name(official, r): (official, READOUTS[r][0])
    for official, readouts in CONFIGS.items()
    for r in readouts
}
assert tuple(DIAG) == DIAG_TEACHER_TASKS, "eval_bins.DIAG_TEACHER_BINS is out of date"


def diag_tasks() -> dict:
    """The diagnostic tasks: the official configs with the readout fields changed."""
    official = final_eval_tasks()
    tasks = {}
    for name, (base, source) in DIAG.items():
        _, int8, pca = READOUTS[name.removeprefix(base.removesuffix("_proj128") + "_")]
        tasks[name] = replace(
            official[base],
            quantize_embeddings=int8,
            embedding_dim=pca,
            eval_on_student_location_tokens=source == "student",
            eval_student_dim=STUDENT_DIM if source == "student" else None,
        )
    return tasks


def add_diag_tasks(config: Any, module_path: str) -> Any:
    """A recipe's trainer config (with the 32 official tasks) plus the diagnostic tasks."""
    evaluator = config.callbacks["downstream_evaluator"]
    evaluator.tasks = {**evaluator.tasks, **diag_tasks()}
    evaluator.beaker_eval_module_path = module_path
    return config


def build_trainer_config(common: CommonComponents):
    """lean_v13_small's trainer (32 official tasks, evals off) plus the diagnostic tasks."""
    return add_diag_tasks(_recipe.build_trainer_config(common), MODULE_PATH)


class _ReadoutWrapper(OlmoEarthEvalWrapper):
    """Emits [teacher location tokens | student[:128]] (the sources asked for) per cell."""

    def __init__(self, model: Any, sources: tuple[str, ...], **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self._sources = sources
        self.teacher_dim = 0

    def _pool_location_tokens(self, encoder_output: dict[str, Any]) -> torch.Tensor:
        parts = []
        if "teacher" in self._sources:
            parts.append(encoder_output["location_tokens"])
            self.teacher_dim = encoder_output["location_tokens"].shape[-1]
        if "student" in self._sources:
            parts.append(encoder_output["student_location_tokens"][..., :STUDENT_DIM])
        grid = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        if self.spatial_pool:
            return grid
        if self.use_center_token:
            return self._extract_center_token(grid)
        return reduce(grid, "b h w d -> b d", self.pooling_type)


# (official config, split, weights) -> ({source: its embeddings}, labels). One tensor per
# source, split once after the pass, so a readout takes its source as is: slicing it out
# of the [teacher | student] pass per readout would copy it (on PASTIS at ViT-B the
# 768-d teacher train split is ~73 GB of float32).
_CACHE: dict[tuple[str, str, float], tuple[dict[str, torch.Tensor], torch.Tensor]] = {}
_original_get_embeddings = DownstreamEvaluator._get_embeddings


def _diag_get_embeddings(
    self: DownstreamEvaluator,
    data_loader: Any,
    is_train: bool,
    sample_transform: Any | None = None,
    normalizer: Any | None = None,
    quantize: bool | None = None,
    diagnostics_out: dict[str, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if self.evaluation_name not in DIAG:
        return _original_get_embeddings(
            self,
            data_loader,
            is_train,
            sample_transform=sample_transform,
            normalizer=normalizer,
            quantize=quantize,
            diagnostics_out=diagnostics_out,
        )
    if sample_transform is not None or normalizer is not None:
        raise ValueError("diagnostic readouts support no transform or normalizer")
    base, source = DIAG[self.evaluation_name]
    model = self.trainer.train_module.model
    model = getattr(model, "encoder", model)
    # _val_embed_probe embeds train first, then valid (then test); a sweep over several
    # checkpoints reloads the weights in place, so the cache key carries a fingerprint.
    if is_train:
        split = "train"
        self._diag_eval_calls = 0
    else:
        n = self.__dict__.get("_diag_eval_calls", 0)
        self._diag_eval_calls = n + 1
        split = ("valid", "test")[n]
    weights = float(next(model.parameters()).detach().flatten()[:64].float().sum())
    key = (base, split, weights)
    if key not in _CACHE:
        if any(k[0] != base for k in _CACHE):
            _CACHE.clear()  # the diagnostic tasks run config by config
        sources = tuple(
            sorted({s for b, s in DIAG.values() if b == base}, reverse=True)
        )
        wrapper = _ReadoutWrapper(
            model,
            sources,
            task_type=self.config.task_type,
            patch_size=self.patch_size,
            pooling_type=self.pooling_type,
            use_center_token=self.use_center_token,
            location_query_patch_size=self.location_query_patch_size,
        )
        logger.info(f"diag: embedding {base} {split} once for readouts of {sources}")
        emb, labels = get_embeddings(
            data_loader=data_loader, model=wrapper, is_train=is_train, quantize=False
        )
        td = wrapper.teacher_dim
        bounds = {"teacher": (0, td), "student": (td, td + STUDENT_DIM)}
        parts = {s: emb[..., slice(*bounds[s])].contiguous() for s in sources}
        del emb  # the readouts never modify their embeddings in place
        _CACHE[key] = (parts, labels)
    parts, labels = _CACHE[key]
    emb = parts[source]
    int8 = self.quantize_embeddings if quantize is None else quantize
    emb = normalize_and_quantize(emb, quantize=int8)
    if not int8 and (self.eval_mode == EvalMode.KNN or self.embedding_dim is not None):
        emb = emb.float()  # balanced trials and PCA go through numpy (no bf16)
    logger.info(
        f"diag: {self.evaluation_name} {split} readout {source} "
        f"{tuple(emb.shape)} {emb.dtype}"
    )
    return emb, labels


DownstreamEvaluator._get_embeddings = _diag_get_embeddings  # type: ignore[method-assign]
