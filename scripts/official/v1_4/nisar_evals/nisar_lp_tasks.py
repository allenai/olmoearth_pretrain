"""NISAR linear-probe eval tasks for run C (``nisar_naip_c.py``) and its one-slot variant.

Ported from ``scripts/official/v1_3/nisar/nisar_osm_evals.py`` on
``favyen/20261104-nisar-osm-evals-run-c`` (0bc278bc7), where they scored run C at
667,200 steps (results: nisar_osm_evals/RESULTS.md in
/weka/dfive-default/agent/favyen/2026-10-27-favyen-nisar-naip-pretrain). Task names
are unchanged, so a task scores the same windows under the same protocol for every
model.

Protocol: the v1.3 student PASTIS LP convention (``_pastis_ps1_task``): ws16 tiles of
the stored 64x64 samples, student location tokens projected to d128, patch size 1,
and patch size 4 with per-pixel location queries.

Suites:

* OSM (``osm_eval_tasks``): registry ``nisar_osm_<task>``, NISAR ascending HH/HV
  mo09-mo12, fed through the model's NISAR slot (``_nisar_slot``), and
  ``nisar_osm_<task>_as_s1``, the same pixels through the Sentinel-1 vv/vh slot
  (``_nisar_as_s1``). wind_turbine / storage_tank / building are binary per-pixel
  labels (primary metric F1 of class 1; AUROC, PR-AUC and the rest are logged too),
  canopy_height is per-pixel regression (primary RMSE).
* S1 + NISAR (``s1nisar_eval_tasks`` and ``lfmc_eval_tasks``): registry
  ``nisar_osm_<task>_{s1nisar,s1}``, one window set per task with all four S1 months
  and NISAR asc and/or desc where present. ``s1nisar`` feeds S1 and NISAR, ``s1``
  only S1. LFMC (``nisar_osm_lfmc_*``) is labeled at the center pixel of a 63x63
  window that is center-cropped to 32x32, with two probe learning rates.

* S2 / S1 / NISAR (``s2sar_eval_tasks``, run C only): registry
  ``nisar_osm_<task>_s2sar`` and ``..._s2sar_asc``, one window set per task with all
  four months of S2, S1 (any orbit), ascending-only S1 and ascending NISAR. The two
  datasets differ only in which S1 layers the ``sentinel1`` input reads. Conditions
  (``S2SAR_CONDITIONS``) pick the inputs: ``s1asc`` / ``nisarasc`` / ``s2_s1asc`` /
  ``s2_nisarasc`` (ascending scenes of both radars), ``s1mix`` / ``nisarboth`` /
  ``s2_s1mix`` / ``s2_nisarboth`` (S1 as in pretraining; NISAR asc + desc, desc where
  the window has it) and ``s2``. S2 comes first, so paired conditions share timestamps.

How NISAR reaches the model (``NisarInputs``):

* run C (``RUN_C``): the ``nisar_asc`` slot, and ``nisar_asc`` + ``nisar_desc`` in
  their own slots.
* one slot (``ONE_SLOT``): the ``nisar`` slot. The eval loader builds it per window
  and timestep from the dataset's asc / desc inputs with pretraining's rule (the pass
  present; where both are, a fixed choice seeded by the window name; see
  ``RslearnToOlmoEarthDataset._merged_nisar``). For the OSM suite, whose datasets
  only carry the ascending pass, that is the ascending data run C gets.
"""

from dataclasses import dataclass, replace

from olmoearth_pretrain.data.constants import Modality
from olmoearth_pretrain.evals.metrics import EvalMetric
from olmoearth_pretrain.internal.all_evals import _pastis_ps1_task
from olmoearth_pretrain.train.callbacks.evaluator_callback import DownstreamTaskConfig

S1 = Modality.SENTINEL1.name
S2 = Modality.SENTINEL2_L2A.name
NISAR_ASC = Modality.NISAR_ASC.name
NISAR_DESC = Modality.NISAR_DESC.name
NISAR = Modality.NISAR.name

OSM_TASKS = ("wind_turbine", "storage_tank", "building", "canopy_height")
S1NISAR_TASKS = ("elevation", "building", "canopy_height", "wind_turbine")
REGRESSION_TASKS = ("canopy_height", "elevation")
CONDITIONS = ("s1nisar", "s1")
LFMC_PROBE_LRS = {"lr1e-1": 0.1, "lr1e-2": 0.01}


# S2 / S1 / NISAR conditions: (dataset suffix, input modalities), run C slots.
S2SAR_CONDITIONS: dict[str, tuple[str, list[str]]] = {
    "s2": ("s2sar", [S2]),
    "s1asc": ("s2sar_asc", [S1]),
    "nisarasc": ("s2sar_asc", [NISAR_ASC]),
    "s2_s1asc": ("s2sar_asc", [S2, S1]),
    "s2_nisarasc": ("s2sar_asc", [S2, NISAR_ASC]),
    "s1mix": ("s2sar", [S1]),
    "nisarboth": ("s2sar", [NISAR_ASC, NISAR_DESC]),
    "s2_s1mix": ("s2sar", [S2, S1]),
    "s2_nisarboth": ("s2sar", [S2, NISAR_ASC, NISAR_DESC]),
}
# One eval job per group.
S2SAR_SUITES = {
    "s2sar_s2": ("s2",),
    "s2sar_asc_single": ("s1asc", "nisarasc"),
    "s2sar_asc_s2": ("s2_s1asc", "s2_nisarasc"),
    "s2sar_mix_single": ("s1mix", "nisarboth"),
    "s2sar_mix_s2": ("s2_s1mix", "s2_nisarboth"),
}


@dataclass(frozen=True)
class NisarInputs:
    """The input modalities a model takes NISAR through."""

    # NISAR-only OSM datasets (ascending pass only).
    osm: tuple[str, ...]
    # S1 + NISAR datasets (condition s1nisar).
    s1nisar: tuple[str, ...]


RUN_C = NisarInputs(osm=(NISAR_ASC,), s1nisar=(S1, NISAR_ASC, NISAR_DESC))
ONE_SLOT = NisarInputs(osm=(NISAR,), s1nisar=(S1, NISAR))


def _lp_task(
    dataset: str, modalities: list[str], regression: bool
) -> DownstreamTaskConfig:
    """ws16 ps1 student (d128) LP task on a nisar_osm dataset."""
    return replace(
        _pastis_ps1_task(modalities, window_size=16),
        dataset=dataset,
        eval_on_student_location_tokens=True,
        eval_student_dim=128,
        primary_metric=EvalMetric.RMSE if regression else EvalMetric.CLASS_F1,
        primary_metric_class=None if regression else 1,
    )


def _ps4(task: DownstreamTaskConfig) -> DownstreamTaskConfig:
    """The patch size 4 twin, with per-pixel location queries."""
    return replace(task, patch_size=4, location_query_patch_size=1)


def osm_eval_tasks(
    nisar: NisarInputs, as_s1: bool = True, only: tuple[str, ...] = OSM_TASKS
) -> dict[str, DownstreamTaskConfig]:
    """NISAR-only OSM tasks: NISAR slot, and (as_s1) NISAR through the S1 slot."""
    slots = {"nisar_slot": ("", list(nisar.osm))}
    if as_s1:
        slots["nisar_as_s1"] = ("_as_s1", [S1])
    tasks = {}
    for task in only:
        for suffix, (ds_suffix, modalities) in slots.items():
            base = _lp_task(
                f"nisar_osm_{task}{ds_suffix}", modalities, task in REGRESSION_TASKS
            )
            tasks[f"nisar_osm_{task}_ws16_ps1_{suffix}_proj128"] = base
            tasks[f"nisar_osm_{task}_ws16_ps4_{suffix}_proj128"] = _ps4(base)
    return tasks


def _condition_modalities(nisar: NisarInputs, condition: str) -> list[str]:
    return list(nisar.s1nisar) if condition == "s1nisar" else [S1]


def s1nisar_eval_tasks(
    nisar: NisarInputs,
    conditions: tuple[str, ...] = CONDITIONS,
    only: tuple[str, ...] = S1NISAR_TASKS,
) -> dict[str, DownstreamTaskConfig]:
    """S1 + NISAR (s1nisar) and S1-only (s1) tasks on the shared window sets."""
    tasks = {}
    for task in only:
        for cond in conditions:
            base = _lp_task(
                f"nisar_osm_{task}_{cond}",
                _condition_modalities(nisar, cond),
                task in REGRESSION_TASKS,
            )
            tasks[f"nisar_osm_{task}_ws16_ps1_{cond}_proj128"] = base
            tasks[f"nisar_osm_{task}_ws16_ps4_{cond}_proj128"] = _ps4(base)
    return tasks


def lfmc_eval_tasks(
    nisar: NisarInputs, conditions: tuple[str, ...] = CONDITIONS
) -> dict[str, DownstreamTaskConfig]:
    """LFMC at the center pixel: ws32 center crop (no tiling), two probe LRs."""
    tasks = {}
    for cond in conditions:
        refs = s1nisar_eval_tasks(nisar, (cond,), only=("elevation",))
        for ps in (1, 4):
            ref = refs[f"nisar_osm_elevation_ws16_ps{ps}_{cond}_proj128"]
            for lr_name, lr in LFMC_PROBE_LRS.items():
                tasks[f"nisar_osm_lfmc_ws32_ps{ps}_{cond}_{lr_name}_proj128"] = replace(
                    ref,
                    dataset=f"nisar_osm_lfmc_{cond}",
                    window_size=32,
                    tile_samples=False,
                    embedding_batch_size=32,
                    probe_batch_size=8,
                    num_workers=8,
                    probe_lr=lr,
                )
    return tasks


def s2sar_eval_tasks(conditions: tuple[str, ...]) -> dict[str, DownstreamTaskConfig]:
    """S2 / S1 / NISAR conditions on the shared s2sar window sets (run C slots).

    Per condition: the four per-pixel tasks at ps1 + ps4, and LFMC at ps1 + ps4 with
    two probe learning rates (same task settings as ``lfmc_eval_tasks``).
    """
    tasks = {}
    for cond in conditions:
        ds_suffix, modalities = S2SAR_CONDITIONS[cond]
        for task in S1NISAR_TASKS:
            base = _lp_task(
                f"nisar_osm_{task}_{ds_suffix}", modalities, task in REGRESSION_TASKS
            )
            tasks[f"nisar_osm_{task}_ws16_ps1_{cond}_proj128"] = base
            tasks[f"nisar_osm_{task}_ws16_ps4_{cond}_proj128"] = _ps4(base)
        ref = _lp_task(f"nisar_osm_lfmc_{ds_suffix}", modalities, True)
        for ps, ps_ref in ((1, ref), (4, _ps4(ref))):
            for lr_name, lr in LFMC_PROBE_LRS.items():
                tasks[f"nisar_osm_lfmc_ws32_ps{ps}_{cond}_{lr_name}_proj128"] = replace(
                    ps_ref,
                    window_size=32,
                    tile_samples=False,
                    embedding_batch_size=32,
                    probe_batch_size=8,
                    num_workers=8,
                    probe_lr=lr,
                )
    return tasks


def suite_tasks(nisar: NisarInputs, suite: str) -> dict[str, DownstreamTaskConfig]:
    """All tasks of a suite: "osm" (16), "s1nisar" (24) or one of ``S2SAR_SUITES``."""
    if suite in S2SAR_SUITES:
        if nisar is not RUN_C:
            raise ValueError("the s2sar suites are defined for run C's NISAR slots")
        return s2sar_eval_tasks(S2SAR_SUITES[suite])
    if suite == "osm":
        return osm_eval_tasks(nisar)
    if suite == "s1nisar":
        return {**s1nisar_eval_tasks(nisar), **lfmc_eval_tasks(nisar)}
    raise ValueError(f"unknown suite {suite!r}")


def with_eval_tasks(trainer_config, tasks: dict[str, DownstreamTaskConfig]):  # type: ignore[no-untyped-def]
    """A training script's trainer config whose downstream evaluator runs only ``tasks``.

    checkpoint_sweep_evals.py (OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1) reads these tasks.
    """
    trainer_config.callbacks["downstream_evaluator"].tasks = tasks
    return trainer_config
