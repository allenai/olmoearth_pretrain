# GeoSelect pretraining-data experiments (Dec 2026)

Beaker job scripts behind the GeoSelect data experiments on the v1.3 Base (`ctrl_s1`) recipe.
All jobs ran on Beaker (CPU-only jobs pinned to a jupiter host; training on 8 GPUs). Training
arms live in `scripts/official/v1_3/ablations/` (`rc_ld1_pixtgt_pix512_s2_global_*.py`,
`geoselect_select_arms.py`). Data lives under `/weka/dfive-default/gabrielt/geoselect/`.

## Pipeline

1. **Selection** (`selection/`): `20261203_geoselect_world.py` runs GeoSelect over 2,560 m candidate
   windows x years (2017-2025) from an embedding store (OlmoEarth v1.3; Tessera v1.1 and the joined
   OlmoEarth + Tessera features used the same stages with a GPU duplicate-removal step). Outputs:
   `global/geoselect_windows.parquet` (OlmoEarth 285k), `tessera_select/{tessera,joint}_b284684/`.
2. **Export** (`export/`): `geoselect_windows.py` creates one rslearn window per selected window-year
   from an export manifest (each export skips window-years an earlier export already has; repeat
   years of a location go to separate passes). `run_s2s1.sh` is the per-part S2 + S1 job; maps and
   OSM/canopy-height parts ran the same way with their configs. Roots: `export/geoselect285k`,
   `geoselect_extra*`, `geoselect_joint285k`, `geoselect_tes285k`.
3. **h5** (`h5/`): `gen_h5.py` writes one Beaker experiment per export pass: `root.sh` converts each
   export part to OlmoEarth tiles, then `group.sh` (or `shard.sh`, 8-way, for large passes) builds the
   h5 folder `olmoearth/<group>/h5py_data_w_missing_timesteps_zstd_3_128_x_4/<modalities>/<N>`.
   `root_wait.sh` waits for a part still writing S1.
4. **Filters** (`filters/`): `arm_filters.py` matches each selection's window-years to h5 samples
   across all folders (window-centre lat/lon + year) and writes
   `arm_filters/<arm>/<folder>.npy` (all 4 quadrant tiles, each window-year once).
   `arm_filters_osm_oe.py` does the same for the OlmoEarth selection minus the current pool.
5. **Launch** (`launch/`): 0-GPU watcher jobs that wait for the filter summary, check that >90% of
   the selection was found, clone this branch at a fixed commit and run the arms' `launch`.
6. **Evals** (`evals/`): final 24-task paper-table kNN/LP submitters (`sel_*`, `RUNS` substituted)
   and AEF balanced-trial + PASTIS LP embedding-eval submitters; `fe_pull.py` / `emb_pull.py` score
   them from W&B (best validation score per task).
7. **Monitoring** (`monitor/`): export progress scan, in-loop eval pull, small inspection jobs.

## Training arms

| Run | Data | Sampling |
|---|---|---|
| `v1_3_s2_global_GS285k` | OlmoEarth export (315k window-years) | random quadrant per window |
| `v1_3_s2_global_GS285k_tiles` | same | per tile |
| `v1_3_s2_global_joint` | joined OlmoEarth + Tessera selection | per tile |
| `v1_3_s2_global_tes` | Tessera selection | per tile |
| `v1_3_s2_global_tes_oe` | union of Tessera and OlmoEarth selections | per tile |
| `v1_3_s2_global_tes_oe_2x` | same, 2x steps | per tile |
| `v1_3_s2_global_osm_oe` | current osm_sampling pool + OlmoEarth selection | per tile |
