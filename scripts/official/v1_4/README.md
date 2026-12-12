# v1.4 candidate runs

| file | contents |
|---|---|
| `nisar_naip_c.py` | "run C": the released v1.3 recipe plus NISAR asc/desc and 2.5 m NAIP inputs, a random number of visible modalities, and an encoder-token shape budget |
| `nisar_naip_c_one_slot.py` | run C with one `nisar` modality in place of `nisar_asc` + `nisar_desc`: per month, one pass, fixed per (sample, month) by a seed |

## `nisar_naip_c.py`

This script rebuilds `v1_3_nisar_naip_c` on the current code. That run trained to 667,200 steps (2026-10-29..11-03) from
`favyen/20261028-nisar-naip-c` @ e4b625b58, W&B `2026_10_23_nisar_pretrain`. Its checkpoint is at
`/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/v1_3_nisar_naip_c/step667200`. The module
docstring describes the recipe.

It starts from `../v1_3/base.py` and sets the released OlmoEarth-v1_3-Base recipe (`v1_3_rc_ld1_pixtgt_pix512`):
pooler depth 1, `rope_mixed_base` 10000, `max_location_queries` 512 and pixel targets. `../v1_3/base.py`
itself is an earlier recipe: pooler depth 4, `rope_mixed_base` 10.0 inherited from v1.2, no pixel targets.

Checks against the trained run, all on CPU:

- The built config matches the trained `config.json`, except:
  - new defaults that change nothing (`mask_negatives=False`, `subpatch_offset_loss_weight=0`, `no_transform`);
  - the W&B project;
  - the in-loop eval set, which is `../v1_3/base.py`'s 18 student tasks instead of run C's 32.
- The model's 472 state-dict keys and shapes match the step667200 checkpoint exactly.
- On a fixed batch (S2, S1, Landsat, NISAR asc/desc, NAIP; patch sizes 1, 2, 4; location queries per patch
  and per pixel), the encoder outputs from this branch and from run C's branch are bit-identical in float64.
  In float32 they differ only by kernel rounding: the first difference is about 1e-5, in a patch-embedding
  `Linear` with identical inputs.

Launch like the v1.3 scripts (commit and push first; the Beaker job clones the ref):

```
python scripts/official/v1_4/nisar_naip_c.py launch <run_name> ai2/jupiter \
    --launch.num_gpus=8 "--launch.clusters=[ai2/jupiter,ai2/ceres]" \
    --launch.priority=urgent --launch.min_runtime=8h
```

## NISAR linear-probe evals (`nisar_evals/`)

These are run C's NISAR LP evals (`favyen/20261104-nisar-osm-evals-run-c`), ported so that run C and the one-slot run
can be scored at any checkpoint step. The task names are unchanged.

- `nisar_lp_tasks.py` defines the tasks.
  - `osm` suite (16 tasks): wind turbine, storage tank, building and canopy height, from NISAR ascending HH/HV mo09-mo12.
    Each task runs at ws16 ps1 and ps4 with student location tokens (d128). NISAR goes through the model's NISAR slot
    (`_nisar_slot`) and through the Sentinel-1 slot (`_nisar_as_s1`).
  - `s1nisar` suite (24 tasks): elevation, building, canopy height and wind turbine with S1 + NISAR (`_s1nisar`) and
    S1 only (`_s1`), plus LFMC at probe learning rates 1e-1 and 1e-2.
- Entry modules `eval_{run_c,one_slot}_{osm,s1nisar}.py` import the matching training script's builders, so the
  checkpoint loads. Their trainer config carries only the suite's tasks.
- How NISAR is fed:
  - Run C uses the `nisar_asc` slot, or `nisar_asc` + `nisar_desc`.
  - The one-slot model uses `nisar`. The eval loader (`RslearnToOlmoEarthDataset._merged_nisar`) builds it per
    timestep with pretraining's `merge_nisar_passes`: it takes the pass that is present. When both passes are
    present, it takes a fixed choice from `nisar_pass_choice`, seeded by the sha256 of the window's group/name.
  - A pass is absent at a timestep where pretraining would have dropped it (any NaN pixel, or all pixels blank).
- The datasets are the registry entries `nisar_osm_*`. Their model.yaml files are in
  `olmoearth_pretrain/evals/studio_ingest/dataset_configs/`.

Launch with `checkpoint_sweep_evals.py`, one job per (model, step, suite). The checkout must be clean and pushed.

```
PYTHONPATH=. TRAIN_SCRIPT_PATH=scripts/official/v1_4/nisar_evals/eval_one_slot_s1nisar.py \
CHECKPOINT_DIR=/weka/dfive-default/olmoearth_pretrain/checkpoints/favyen/v1_4_nisar_naip_c_one_slot \
CHECKPOINT_STEPS=240000 OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1 \
python olmoearth_pretrain/internal/checkpoint_sweep_evals.py launch_evaluate <run_name> ai2/jupiter \
    --launch.priority=urgent --launch.num_gpus=1 --launch.task_name=eval \
    "--launch.clusters=[ai2/jupiter,ai2/ceres]" --launch.min_runtime=8h \
    --trainer.callbacks.wandb.project=<project>
```

If the entry module's trainer config fails to build, `checkpoint_sweep_evals.py` falls back to the full eval catalog,
and it logs this only as a warning. Before launching, check that a `dry_run_evaluate` logs
"using 16 tasks" (osm) or "using 24 tasks" (s1nisar). The job also logs every metric of each split
(`<task> val_metrics={...}`), so MAE, AUROC and PR-AUC can be read from the logs.
