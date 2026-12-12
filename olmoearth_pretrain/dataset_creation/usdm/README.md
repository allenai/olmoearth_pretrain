# USDM drought eval from ERA5-Land daily

Turns the weekly U.S. Drought Monitor maps (2000-01-04 onward, D0-D4) into an
rslearn dataset for the ERA5 daily encoder evals (`scripts/era5_supervised/v0`,
tasks `usdm_*`).

The question each sample asks: given the 448 days of ERA5-Land daily weather
at a CONUS 0.1 deg cell ending the day before a weekly map's valid date, what
is the cell's drought state on that map, how has it evolved over the previous
weeks, and how will it evolve over the next weeks? USDM maps are an expert
synthesis of precipitation, soil moisture, streamflow, vegetation and impact
indicators over time scales from weeks to years, so the state is not a
function of the input: the encoder sees one year of local weather and no
location or climatology, while the USDM's indices are percentiles against
each place's own record. Changes over the next weeks depend on weather the
encoder never sees (a forecast); changes over the previous weeks are inside
the input window (the trajectory).

Root on weka: `/weka/dfive-default/rslearn-eai/datasets/usdm/`.

## Stages

| Stage | Module | Output |
|---|---|---|
| 1 | `download` | `raw/maps/USDM_<YYYYMMDD>_M.zip`, `raw/cb_2018_us_state_20m.zip`, `raw/download_status.csv` |
| 2 | `rasterize` | `meta/usdm_sum.npy`, `meta/usdm_inside.npy`, `meta/usdm_dates.npy`, `meta/grid.json`, `meta/usdm_national.csv` |
| 3 | `cells` | `meta/cells.parquet`, `meta/era5/<cell_id>.npy`, `meta/era5_dates.npy` |
| 4 | `write_windows candidates` | `meta/cells_split.parquet`, `meta/candidates.parquet` |
| 5 | `write_windows windows` | `meta/eval_keys.parquet`, `meta/windows_{all,eval}.parquet`, `meta/label_stats.json`, `rslearn_dataset/` |
| - | `fluxnet_labels` | `fluxnet_drought.parquet` (USDM state at the FLUXNET eval's US tower-anchors) |

`scripts/era5_supervised/v0/usdm/launch_build.sh` runs stages 1-4 (or any
subset, `STEPS=...`) in one CPU-only Beaker job; every stage is resumable or
idempotent.

### Labels (stages 1-2)

Each weekly map is one zipped shapefile (EPSG:4326, one multipolygon per
category, categories mutually exclusive; land outside every polygon is "no
drought"). Maps are rasterized onto a grid of 0.1 deg cells centred on the
ERA5-Land cells over CONUS (50 N to 24 N, 125 W to 66.5 W), each split into
4 x 4 sub-cells. A sub-cell inside CONUS (Census 1:20M state boundaries, lower
48 + DC) takes the category of its centre, as severity 0 (none), 1 (D0), ...,
5 (D4); a cell's severity is the mean over its inside sub-cells, i.e. the
cell's DSCI / 100 (USDM's Drought Severity and Coverage Index weights the
cumulative D0-D4 areas equally, which is category + 1 per unit area). Cells
with fewer than 12 of 16 sub-cells inside CONUS are outside the domain.

Check against the official CONUS DSCI (USDM data services API, integer
values): over all 1,399 weekly maps (2000-01-04 to 2026-10-20, no missing
week) r = 0.99997, mean difference -0.42, max |difference| 1.43 (e.g.
2012-08-14: 214.6 vs 215).

Check against in-situ fluxes: at the FLUXNET eval's 266 CONUS towers
(`fluxnet_labels`), the mean May-September 8-day GPP anomaly (FLUXNET
`gpp_anom`, gC m-2 d-1) falls monotonically with the USDM class of the week:
none +0.19, D0 +0.07, D1 -0.07, D2 -0.26, D3-D4 -0.53 (SE 0.03-0.06, n 1,213
to 7,381 tower-anchors per class).

### Cells and ERA5-Land series (stage 3)

USDM polygons are hundreds of km across, so neighbouring cells carry nearly
the same label and weather: one cell per 0.5 deg block (a random domain cell
that is land in ERA5-Land, seeded) keeps the label field's spatial detail.
Series come from the weka ERA5-Land mirror (`datasets/era5_land_global.zarr`,
the store the pretraining corpus and the other ERA5 evals were ingested from),
one read per 10 x 10 cell chunk column, with the band order, no-data value and
29 February filling of `fluxnet.era5.Era5Mirror` (the mirror has no 29
February; those days are the mean of 28 February and 1 March).

### Targets and splits (stage 4)

Anchors are the map dates (Tuesdays). The ERA5 window is `[d - 448, d)`; the
map valid on `d` is drawn from data up to that morning. Per (cell, anchor):

| Property | Target |
|---|---|
| `sev` | severity at the anchor, 0-5 |
| `sev_m{4,8,13,26}`, `sev_p{4,8,13}` | severity 4-26 weeks before / 4-13 weeks after |
| `dpast{4,8,13,26}` | `sev - sev_m<L>`: recent evolution (inside the input window) |
| `dfut{4,8,13}` | `sev_p<L> - sev`: coming evolution (a forecast) |
| `tpast8`, `tfut8` | `dpast8` / `dfut8` as improve / stable / worsen (`|change| >= 0.5`) |
| `drought` | `sev >= 2` (D1 or worse) |

Every candidate has every lag defined (no gap in the weekly record).

Splits cross space and time, so no test window shares a cell, a landscape or a
season with training: 3 deg blocks go to train / val / test (70 / 15 / 15 % of
cells within west / central / east CONUS), water years (October-September) by
`WY % 5` (2 test, 4 val, else train), and a window's split is its block's when
its water year has the same split, else `none` (unused). Test water years:
2002, 2007, 2012, 2017, 2022; val: 2004, 2009, 2014, 2019, 2024.

### Windows (stage 5)

- `all`: every candidate of the train / val / test splits on a 12-week anchor
  grid (random phase per cell), for supervised training (registry `usdm_sev`,
  `usdm_dpast8`, `usdm_dpast26`). Supervised ceiling
  (`scripts/era5_supervised/v0/usdm/launch_sup_ceiling.sh`: the 1601 recipe
  trained from scratch on heads for `sev`, `dpast8`, `dpast26`; one seed,
  30k steps). `era5enc_1104_sup_usdm_r3` (trainable heads), on `evalu`
  val / test: `sev` (pooled) 0.462 / 0.555 vs 0.226 / 0.301 for the
  self-supervised 1601 and 0.150 / 0.254 at random init, so the drought state
  is learnable from the window but not linear in self-supervised embeddings;
  `dpast26` (last4) 0.076 / 0.263 vs 0.131 / 0.226 (pooled 0.130 / 0.281),
  so supervision sets no clear ceiling above self-supervision on the
  headline. Training R² on `dpast26` is about 0.65 against 0.1-0.3 held out:
  the 162k windows hold few independent drought events. `r2` had its heads
  frozen at their random init (created after the optimizer; fixed in
  `SupervisedHeadRegistry.materialize`) and lands close on `sev`
  (0.423 / 0.550), better on `dpast26` (0.127 / 0.311, pooled 0.164 / 0.312;
  one seed each). Final checkpoints of both runs probed offline on both
  groups and poolings: `probe_results_sup/{u0,eval}_{mean,last4}/`
  (embeddings `embeddings_sup{,_u0}/`, queue `queues/sup_ceiling.json`).
- `evalu`: the in-loop eval group (registry `usdm_*_eval`): 4000 train / 1500
  val / 1500 test windows, an unstratified draw (round-robin over cells and
  water years within each split, so the natural mix of drought states; keys
  `meta/windows_eval_u0.parquet`, from `scripts/era5_supervised/v0/usdm/alt_eval_tables.py`).
- `eval`: the first eval group, same sizes, stratified by drought state x
  8-week dynamics (`write_windows.STRATUM_SHARES`), fixed by
  `meta/eval_keys.parquet`. Kept for reproducibility of the first read-out.
  On the 26-week change (last4 probe) two unstratified draws separated the 20
  arms about twice as well on val as two stratified draws (F 10.2 / 8.1 vs
  4.9 / 5.5) and as well on test (12.0 / 8.1 vs 9.2 / 8.0), so the registry
  moved to `evalu`. Other independent draws (`windows_eval_s1`, `_u1`) exist as
  tables only (no windows), for replication with dumped embeddings.

Window layout as in the FLUXNET eval: WGS84 0.1 deg/px, 1x1 bounds whose
north-west corner is the cell centre, `era5_daily` raster `(14, 448, 1, 1)`
float32 `NumpyRasterFormat` with per-day timestamps and nodata -9999 in raw
ECMWF units, and a `label` point (at the pixel centre) with every target as a
property.

### Eval-design study (2026-12-09)

Two questions, answered with offline probes of the 20 step-50k arms (three
seeds each) and three random-init encoders; tables only, no new window group
(`scripts/era5_supervised/v0/usdm/run_design.sh`, compared with
`compare_designs.py`).

- **Draw with fewer zero-change windows.** `windows_eval_c0` / `_c1`
  (`alt_eval_tables.py --mode class5`, seeds 0 / 1, excluding `s1`, `u0`, `u1`
  and each other): 4000 / 1500 / 1500 windows, 20 % in each class of the
  26-week change rounded half away from zero and clipped to +-2, every class
  drawn round-robin over cells and water years. Exact zeros fall from 41 % to
  19 %; 300 distinct cells per class in val and test; 44 % of the val
  `>= +2` class comes from water year 2024.
- **Longer lags.** `windows_eval_u0_lags` / `_u1_lags`: the `u0` / `u1` rows
  with `sev_m39`, `dpast39`, `sev_m52`, `dpast52` added from the rasterized
  maps (undefined before 2001-01-02 for 52 weeks: about 120 train windows per
  draw, left out of that target by `emb_probe.py`). Registry entries
  `usdm_dpast39_eval` and `usdm_dpast52_eval` are offline only.

Terms of the table below (they also hold for the follow-up study):

- **Models.** No encoder is trained. The 60 pretrained encoders are 20
  pretraining recipes ("arms", v1.4 to v1.6) x 3 pretraining seeds at step
  50,000; the 3 untrained encoders are the reference recipe at random init.
  What is trained is one linear probe per encoder, draw and target (4000 train
  windows, 50 epochs, LR 0.003), scored by R2 on the 1500 val and 1500 test
  windows. Every number in the table is such an R2 or is derived from it.
- **Readout.** `last4`: mean of the last 4 tokens (the final 35 days), the
  registry setting of the 26-week target. `pooled`: mean of all 63 tokens (the
  whole 448-day window).
- **Draw.** One random sample of 7000 windows (4000 / 1500 / 1500) under a
  sampling rule and a sampling seed; not a model seed. Draws share no window.
  `u0` (= `evalu`) and `u1`: natural mix (random, every cell the same number
  of windows give or take one, no two windows of a cell in one water year).
  `c0` and `c1`: five-class balance on the 26-week change. `eval` and `s1`:
  stratified by drought state x 8-week dynamics.
- **Zeros.** Share of windows whose target is exactly 0.
- **Floor, ref, gain.** Val R2 of the untrained encoders (mean of 3), of the
  reference recipe `1601_doyc` (mean of its 3 seeds), and their difference.
- **Seed SD.** SD of val R2 between the 3 seeds of a recipe, pooled over the
  recipes.
- **F.** Variance of R2 between the recipe means over the variance between
  seeds of one recipe (one-way ANOVA), on val / test. About 1: recipes cannot
  be told apart; 5 % chance threshold about 1.9; seed noise alone moves an F
  of 10 between 6 and 15. Given with all 20 recipes and without
  `1501_ln_d128` (the 128-wide encoder, far below the others, which carries
  more than half of F everywhere).

| Target, readout | Draw | Zeros | F val / test | F without 1501 | Floor | Ref | Gain | Seed SD |
|---|---|---|---|---|---|---|---|---|
| 26 wk, last4 | `u0` (`evalu`) | 41 % | 10.2 / 12.0 | 3.6 / 4.4 | 0.046 | 0.131 | 0.085 | 0.015 |
| | `u1` | 42 % | 8.1 / 8.1 | 4.4 / 2.8 | 0.031 | 0.089 | 0.059 | 0.016 |
| | `c0` | 19 % | 15.0 / 12.9 | 7.5 / 4.7 | 0.206 | 0.291 | 0.084 | 0.013 |
| | `c1` | 19 % | 7.8 / 10.3 | 3.9 / 3.6 | 0.182 | 0.252 | 0.070 | 0.017 |
| | `eval` (stratified) | 31 % | 4.9 / 9.2 | 2.4 / 4.6 | 0.106 | 0.168 | 0.062 | 0.018 |
| | `s1` (stratified) | 31 % | 5.5 / 8.0 | 3.3 / 3.4 | 0.094 | 0.146 | 0.052 | 0.018 |
| 26 wk, pooled | `u0` | 41 % | 1.7 / 2.5 | 1.5 / 2.0 | 0.023 | 0.054 | 0.031 | 0.020 |
| | `u1` | 42 % | 1.5 / 2.5 | 1.0 / 1.5 | 0.000 | 0.013 | 0.013 | 0.021 |
| | `c0` | 19 % | 1.9 / 2.0 | 1.4 / 1.3 | 0.148 | 0.183 | 0.035 | 0.024 |
| | `c1` | 19 % | 1.3 / 2.7 | 0.9 / 1.6 | 0.140 | 0.169 | 0.029 | 0.026 |
| 39 wk, last4 | `u0` | 38 % | 6.8 / 18.2 | 2.4 / 6.8 | 0.012 | 0.130 | 0.117 | 0.024 |
| | `u1` | 40 % | 3.4 / 12.0 | 2.1 / 4.5 | -0.017 | 0.065 | 0.082 | 0.027 |
| 39 wk, pooled | `u0` | 38 % | 4.4 / 3.0 | 2.9 / 2.1 | -0.017 | 0.050 | 0.068 | 0.022 |
| | `u1` | 40 % | 3.1 / 3.3 | 2.3 / 1.8 | -0.036 | -0.008 | 0.028 | 0.023 |
| 52 wk, last4 | `u0` | 37 % | 2.7 / 8.0 | 1.4 / 3.2 | -0.092 | 0.026 | 0.119 | 0.036 |
| | `u1` | 38 % | 1.7 / 8.9 | 1.0 / 3.4 | -0.114 | -0.016 | 0.098 | 0.044 |
| | `c0` | 28 % | 4.3 / 9.0 | 1.9 / 2.6 | 0.030 | 0.129 | 0.099 | 0.029 |
| | `c1` | 28 % | 3.5 / 7.4 | 1.8 / 2.2 | 0.021 | 0.113 | 0.092 | 0.035 |
| 52 wk, pooled | `u0` | 37 % | 2.9 / 2.8 | 1.7 / 1.6 | -0.075 | 0.024 | 0.099 | 0.033 |
| | `u1` | 38 % | 2.0 / 7.4 | 1.3 / 3.0 | -0.087 | -0.037 | 0.050 | 0.034 |
| | `c0` | 28 % | 3.7 / 5.5 | 1.3 / 2.3 | 0.036 | 0.128 | 0.091 | 0.024 |
| | `c1` | 28 % | 4.1 / 2.7 | 2.1 / 1.1 | 0.049 | 0.105 | 0.056 | 0.028 |

- The five-class draw is a modestly better eval than the natural mix: same
  gain on val, larger on test (0.146 / 0.138 against 0.094 / 0.108), and
  against the seed SD of the same split the gain is 6.4 / 4.1 (val) and
  7.6 / 7.1 (test) seed SDs for `c0` / `c1` against 5.6 / 3.7 and 6.0 / 6.8
  for `u0` / `u1`; F is equal or higher (two draws of one design differ as
  much as the two designs). It was adopted on 2026-12-10. It raises the floor
  to 0.18-0.21: read the gain, not the score. Arm means correlate 0.78
  between `c0` and `c1` (0.88 between `u0` and `u1`), 0.48-0.83 across the two
  designs; rank agreement with the snow melt evals is 0.51 / 0.31 (`c0` /
  `c1`) against 0.54 / 0.65 (`u0` / `u1`) and 0.03 / 0.33 (stratified).
- The 52-week change is the lag at which the pooled vector gains most from
  pretraining (0.05-0.10 against 0.01-0.035 at 26 weeks) and reads as well as
  `last4`, but its seed SD is twice that of the 26-week target and without
  the 128-wide arm no pooled target separates the recipes (F 0.9-2.9). On the
  natural draws its val R2 sits near zero: the val water years lean to
  recovery (mean -0.38, water year 2014 -1.0) and a probe that learns nothing
  scores -0.07 to -0.10.
- The 84 days of weather before the start of a 52-week change are not what
  limits it: ridge on window summaries reaches 0.25 / 0.22 val and 0.38 / 0.38
  test (`u0` / `u1`), as for 26 weeks (0.24 / 0.19 and 0.35 / 0.34), because
  the summaries hold the same days one year earlier. Start-date anomalies
  (needing history before the window) add 0.08-0.10 on top of the window and
  end-date anomalies at 52 weeks, 0.02-0.03 at 26 weeks
  (`meta/baselines_windows_eval_{u0,u1}_lags.json`).

### Eval-design follow-up (2026-12-10)

Which change length to score (26, 39 or 52 weeks), and whether seven classes
beat five. Twelve eval sets: 2 balance rules x 3 change lengths x 2
independent sets (A = seed 0, B = seed 1, no window in common). Each set is
balanced on the change it is scored on (`run_design.sh classes <5|7> <lag>
<seed>`; tables `windows_eval_k<5|7>w<lag>_<0|1>`, with `c0` / `c1` standing
for `k5w26_0` / `_1`).

- **Five-class balance**: 20 % of each split in each class of the rounded
  change (<= -2, -1, 0, +1, >= +2). **Seven-class balance**
  (`alt_eval_tables.py --mode class7`): one seventh in each of <= -3, ..., >=
  +3, so 3997 / 1498 / 1498 windows.
- **Ridge**: an encoder-free ridge regression on 100 summaries of the same
  448-day window (mean of each of the 14 variables over the last 8, 30, 90
  and 365 days and over the same 8, 30 and 83 days one year earlier, plus the
  day of year), fitted on the same train windows (`baselines.py`,
  `window/linear`). What a simple model reaches on that set and target.
- **Gain / seed SD**: gain over the SD of R2 between seeds on the same split.
- Other terms as in the first study. Cells give set A / set B.

The +-3 classes are not short of candidates: every class is filled in every
split, from 214 distinct cells in val and test, and the smallest pool is 2,400
candidates for 214 wanted (val, >= +3, 26 weeks). Their weakness is the spread
over years: 47-62 % of the val >= +3 class comes from water year 2024 (25-28 %
for the unchanged class), and sets A and B share 176-190 of its 214 cells. For
map dates from 2018 on (the Sentinel era) it would be 97 % from 2024 at 26
weeks and 75 % at 52 weeks, from 174 and 196 cells.

Readout `last4` (final 35 days):

| Target | Balance | Floor -> ref, val | Ridge, val | Floor -> ref, test | Ridge, test | Gain / seed SD, val | Gain / seed SD, test | F val | F test | F without 1501, val | F without 1501, test |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 26 wk | five | 0.21 -> 0.29 / 0.18 -> 0.25 | 0.36 / 0.36 | 0.18 -> 0.33 / 0.19 -> 0.33 | 0.45 / 0.44 | 6.4 / 4.1 | 7.6 / 7.1 | 15.0 / 7.8 | 12.9 / 10.3 | 7.5 / 3.9 | 4.7 / 3.6 |
| 26 wk | seven | 0.28 -> 0.36 / 0.27 -> 0.35 | 0.44 / 0.44 | 0.27 -> 0.41 / 0.27 -> 0.40 | 0.55 / 0.53 | 4.2 / 3.8 | 6.3 / 6.0 | 9.6 / 7.9 | 12.3 / 10.5 | 4.2 / 3.9 | 4.4 / 3.0 |
| 39 wk | five | 0.13 -> 0.20 / 0.12 -> 0.18 | 0.32 / 0.32 | 0.13 -> 0.31 / 0.14 -> 0.32 | 0.44 / 0.42 | 2.9 / 2.4 | 8.9 / 7.6 | 3.8 / 2.7 | 13.3 / 9.0 | 1.5 / 1.3 | 3.9 / 3.3 |
| 39 wk | seven | 0.15 -> 0.27 / 0.17 -> 0.29 | 0.39 / 0.43 | 0.18 -> 0.39 / 0.16 -> 0.37 | 0.52 / 0.49 | 3.7 / 4.2 | 9.9 / 9.8 | 3.7 / 8.0 | 18.0 / 16.2 | 1.6 / 3.1 | 4.9 / 4.9 |
| 52 wk | five | 0.03 -> 0.14 / 0.04 -> 0.15 | 0.34 / 0.36 | 0.08 -> 0.25 / 0.07 -> 0.25 | 0.43 / 0.43 | 3.3 / 3.4 | 6.9 / 7.6 | 3.2 / 3.1 | 7.4 / 7.3 | 1.7 / 1.6 | 2.5 / 2.5 |
| 52 wk | seven | 0.08 -> 0.22 / 0.07 -> 0.19 | 0.45 / 0.46 | 0.11 -> 0.29 / 0.10 -> 0.31 | 0.49 / 0.50 | 3.7 / 3.1 | 6.6 / 7.6 | 3.8 / 4.1 | 6.9 / 9.8 | 1.5 / 1.9 | 2.2 / 2.9 |

Readout `pooled` (whole window; ridge as above):

| Target | Balance | Floor -> ref, val | Floor -> ref, test | Gain / seed SD, val | Gain / seed SD, test | F val | F test | F without 1501, val | F without 1501, test |
|---|---|---|---|---|---|---|---|---|---|
| 26 wk | five | 0.15 -> 0.18 / 0.14 -> 0.17 | 0.11 -> 0.15 / 0.12 -> 0.16 | 1.5 / 1.1 | 1.7 / 1.6 | 1.9 / 1.3 | 2.0 / 2.7 | 1.4 / 0.9 | 1.3 / 1.6 |
| 26 wk | seven | 0.21 -> 0.24 / 0.20 -> 0.22 | 0.17 -> 0.20 / 0.17 -> 0.22 | 1.0 / 0.7 | 1.1 / 1.6 | 1.5 / 1.2 | 3.2 / 2.3 | 1.1 / 1.0 | 2.5 / 1.6 |
| 39 wk | five | 0.10 -> 0.13 / 0.08 -> 0.13 | 0.09 -> 0.16 / 0.11 -> 0.19 | 1.1 / 2.2 | 2.5 / 2.2 | 2.6 / 3.6 | 3.5 / 2.3 | 1.5 / 2.4 | 2.4 / 1.6 |
| 39 wk | seven | 0.12 -> 0.18 / 0.13 -> 0.20 | 0.14 -> 0.24 / 0.13 -> 0.22 | 2.3 / 2.2 | 2.7 / 2.3 | 2.6 / 3.6 | 3.0 / 2.6 | 1.6 / 2.0 | 1.6 / 1.6 |
| 52 wk | five | 0.06 -> 0.12 / 0.07 -> 0.12 | 0.08 -> 0.18 / 0.08 -> 0.19 | 2.1 / 1.9 | 3.6 / 4.5 | 2.8 / 2.2 | 3.2 / 4.3 | 1.2 / 0.8 | 1.7 / 1.8 |
| 52 wk | seven | 0.10 -> 0.19 / 0.10 -> 0.19 | 0.12 -> 0.25 / 0.12 -> 0.25 | 3.2 / 2.9 | 4.6 / 4.2 | 5.5 / 5.2 | 5.1 / 4.8 | 2.4 / 2.3 | 2.3 / 2.3 |

- The ridge explains about as much of the three targets (0.32-0.36 val on
  five-class sets, 0.39-0.46 on seven-class sets; 0.42-0.55 test) and no
  encoder reaches it on any set. The reference recipe gets 71-81 % of the
  ridge's val R2 at 26 weeks (`last4`), 57-70 % at 39 weeks and 41-49 % at 52
  weeks (33-43 % `pooled`): the long changes are as predictable from the
  window, but linear readouts of the embeddings expose less of them.
- `last4`: the 26-week change separates the recipes best on val (F 7.8-15.0);
  39 weeks matches or beats it on test (9.0-18.0) but not on val (2.7-8.0);
  52 weeks is the weakest (3.1-4.1 val, 6.9-9.8 test).
- `pooled`: the 26-week change cannot be read (F 1.2-1.9 val, gain about one
  seed SD). The 52-week change on seven-class sets is the only design that
  separates the recipes on both splits of both sets (F 4.8-5.5; 2.3-2.4
  without the 128-wide encoder, against a chance threshold of 1.9).
- The two rules rank the recipes alike for one target and readout (Spearman
  0.90-0.94 on recipe means averaged over A and B). Seven classes bring
  nothing at 26 weeks (gain / seed SD 4.2 / 3.8 against 6.4 / 4.1 on val) and
  help at 39 and 52 weeks, most on `pooled`.
- 26 weeks on `last4` and 52 weeks on `pooled` rank the recipes differently
  (Spearman 0.2-0.3, under 0.2 without the 128-wide encoder): two
  measurements, not substitutes. Rankings replicate between sets A and B at
  0.75-0.90 for every design.
- Balancing on the scored change matters: the 52-week change read on `pooled`
  has F 5.3 / 4.9 (val / test, mean of A and B) on seven-class sets balanced
  on 52 weeks, 3.7 / 4.1 on sets balanced on 39 weeks and 3.2 / 3.1 on sets
  balanced on 26 weeks; the 26-week change on `last4` has 11.4 / 11.6 on
  five-class sets balanced on 26 weeks against 6.2 / 9.7 on sets balanced on
  52 weeks.

### Supervised from scratch (2026-12-11)

What the reference encoder reaches when it is trained on the eval set itself:
the 1601 recipe's encoder from random init, trained end to end with a linear
head on one readout, on the train windows of each of the twelve follow-up
sets, against the change the set is balanced on (`sup_scratch.py`, run by
`run_design.sh scratch`; records in `sup_scratch/<table>__dpast<lag>.jsonl`,
table from `sup_scratch_summary.py`). It sees the same train windows as the
probes and the ridge, and nothing else.

- **Training**: AdamW (weight decay 0.02, gradient clipping 1.0), batch 32,
  MSE on the z-scored target, warmup over the first 5 % of a 40-epoch cosine
  schedule, stopped after 12 epochs without val improvement (20 epochs on
  average).
- **Scores**: val and test R2 after every epoch. A run reports its best val
  R2 and the test R2 of that same epoch (the checkpoint a selection on val
  keeps). Three learning rates (1e-4, 3e-4, 1e-3) and three seeds (the inits
  of the three untrained encoders of the probe queue): 216 runs. The table
  gives, at the learning rate with the best mean val R2, the mean over the
  three seeds. Test plays no part in any choice.
- The val score is a maximum over epochs and learning rates, which the probe
  and ridge scores are not: the test column is the like-for-like one.
- **Ref probe**: the pretrained reference recipe (mean of 3 seeds) under the
  linear probe, as in the tables above. Cells give set A / set B.

Readout `last4` (final 35 days):

| Target | Balance | From scratch, val | From scratch, test | Ref probe, val | Ref probe, test | Ridge, val | Ridge, test |
|---|---|---|---|---|---|---|---|
| 26 wk | five | 0.33 / 0.33 | 0.38 / 0.36 | 0.29 / 0.25 | 0.33 / 0.33 | 0.36 / 0.36 | 0.45 / 0.44 |
| 26 wk | seven | 0.44 / 0.40 | 0.51 / 0.51 | 0.36 / 0.35 | 0.41 / 0.40 | 0.44 / 0.44 | 0.55 / 0.53 |
| 39 wk | five | 0.28 / 0.26 | 0.41 / 0.43 | 0.20 / 0.18 | 0.31 / 0.32 | 0.32 / 0.32 | 0.44 / 0.42 |
| 39 wk | seven | 0.33 / 0.41 | 0.47 / 0.51 | 0.27 / 0.29 | 0.39 / 0.37 | 0.39 / 0.43 | 0.52 / 0.49 |
| 52 wk | five | 0.20 / 0.22 | 0.36 / 0.36 | 0.14 / 0.15 | 0.25 / 0.25 | 0.34 / 0.36 | 0.43 / 0.43 |
| 52 wk | seven | 0.26 / 0.29 | 0.47 / 0.42 | 0.22 / 0.19 | 0.29 / 0.31 | 0.45 / 0.46 | 0.49 / 0.50 |

Readout `pooled` (whole window):

| Target | Balance | From scratch, val | From scratch, test | Ref probe, val | Ref probe, test | Ridge, val | Ridge, test |
|---|---|---|---|---|---|---|---|
| 26 wk | five | 0.21 / 0.19 | 0.18 / 0.17 | 0.18 / 0.17 | 0.15 / 0.16 | 0.36 / 0.36 | 0.45 / 0.44 |
| 26 wk | seven | 0.32 / 0.30 | 0.24 / 0.25 | 0.24 / 0.22 | 0.20 / 0.22 | 0.44 / 0.44 | 0.55 / 0.53 |
| 39 wk | five | 0.13 / 0.13 | 0.17 / 0.20 | 0.13 / 0.13 | 0.16 / 0.19 | 0.32 / 0.32 | 0.44 / 0.42 |
| 39 wk | seven | 0.11 / 0.20 | 0.22 / 0.30 | 0.18 / 0.20 | 0.24 / 0.22 | 0.39 / 0.43 | 0.52 / 0.49 |
| 52 wk | five | 0.12 / 0.11 | 0.11 / 0.25 | 0.12 / 0.12 | 0.18 / 0.19 | 0.34 / 0.36 | 0.43 / 0.43 |
| 52 wk | seven | 0.16 / 0.19 | 0.42 / 0.38 | 0.19 / 0.19 | 0.25 / 0.25 | 0.45 / 0.46 | 0.49 / 0.50 |

- `last4`: training from scratch beats the probe of the pretrained reference
  on every set (+0.04 to +0.12 val, +0.03 to +0.18 test); the probe reaches
  66-88 % of it on val and 62-91 % on test. It stays under the ridge on val on
  every set (by 0.01-0.19) and on test on 10 of 12.
- `pooled`: from scratch is above the reference's probe on val at 26 weeks
  (+0.02 to +0.08) and level with it at 39 and 52 weeks (-0.07 to +0.01), and
  far under the ridge on every set (by 0.12-0.29 on val). Its test scores are
  noisy (seed SD 0.05 on average, against 0.03 for `last4`); on the 52-week
  seven-class sets it scores 0.42 / 0.38 on test against 0.16 / 0.19 on val.
- These are lower bounds for the architecture. The lowest learning rate tried
  (1e-4) was the best in 23 of the 24 cases, and the best epoch came early
  (epoch 8 on average), while the learning rate was still near its peak.
  Lower learning rates and shorter schedules were not tried.

## Provenance: how the dataset on weka was built (2026-10-27)

CPU-only Beaker jobs on one Jupiter node each (48 workers), from
`scripts/era5_supervised/v0/usdm/launch_build.sh`.

| Step | Beaker experiment | Commit | What it did |
|---|---|---|---|
| Build | 01M5ZNKXJG2465H95B9XFNWR3J | 706bf8e1a | Download (1,399 maps 2000-01-04..2026-10-20; 2026-10-27 not yet published), rasterize (81,751 domain cells), cells (3,457 sampled, 912 mirror chunk columns), candidates (4.63M: train 1.95M / val 125k / test 154k / none 2.40M). 15 min. |
| Eval windows | 01M5ZPMFDSC04V1Z13FCBJHKE9 | 8ce5917e8 | `eval` group: 4000 / 1500 / 1500 windows over 3,137 cells, keys in `meta/eval_keys.parquet`. |
| All windows | 01M5ZPTZXP9KFG803Y3V811XYH | 8ce5917e8 | `all` group: 185,772 windows (train 162,526 / val 10,417 / test 12,829). |
| Eval windows (unstratified) | 01M5ZV0YJ38TTRZT1A5MFB0F9V | d0adc7d77 | `evalu` group: 7,000 windows from `windows_eval_u0` (alt_eval_tables, uniform, seed 0, excluding `eval`). |
| Tower labels | (weka session) | 4670fdcb1 | `fluxnet_drought.parquet`: 33,098 FLUXNET windows at 266 CONUS towers. |
| Ceiling probes | 01M60VBS6WQ7GAVHGTDHQ19S5J | dfe91bd35 | Supervised-ceiling checkpoints (r2@29250, r3@27000, r3@30000) embedded on `eval` and `evalu` and probed with both poolings: `embeddings_sup{,_u0}/`, `probe_results_sup/`. |
| Design study: long lags | 01M9ETTR24N4S80E74TM9DHWS3 | fa7a66d3c | `windows_eval_u{0,1}_lags` (39- and 52-week targets), probes of `embeddings_u{0,1}` with both readouts (`probe_results_u{0,1}_lags{,_last4}/`), baselines with the lag oracle. 22 min. |
| Design study: five-class draws | 01M9ETZS64PNA6DMQ4T7TXNZFX, 01M9EV00DTP1SRN1C8J9H3FRRM | fa7a66d3c | `windows_eval_c0` / `_c1`, the 64 arm sets embedded on each (`embeddings_c{0,1}/`), probes with both readouts (`probe_results_c{0,1}{,_last4}/`), baselines. 27 and 36 min. |
| Design follow-up: sets balanced on the scored change | 01M9HRNW37X8YPE30F0RP2D3J0, 01M9HRQHCRZF8VDBMR7QB7G004 (five-class, 39 wk); 01M9HRQV8DS6HJMJT889J41YJK, 01M9HRR4ZWVS7BQC6TYEVZJNJ3 (five-class, 52 wk); 01M9HRRFM0HKDJ0AMTB3SRZNAT, 01M9HRRRP2JASAVZY9DEGJE4QP (seven-class, 26 wk); 01M9HRS2Y6MJFVNN3HG72VAAMH, 01M9HRSBV4W80YY9Q3EFYQW3YF (seven-class, 39 wk); 01M9HRSN3WYZGSTV5FRGMCPYET, 01M9HRSYKH06JZKBPWQ0GKRWW8 (seven-class, 52 wk) | 5c09ef0db | Per job: `windows_eval_k<K>w<L>_<seed>`, the 64 arm sets embedded on it (`embeddings_k<K>w<L>_<seed>/`), probes of the 26-, 39- and 52-week changes with both readouts (`probe_results_k<K>w<L>_<seed>{,_last4}/`), baselines. 13-39 min each. |
| From-scratch supervised runs | 01M9KWVT2W6ZN5RKJJ4DPFT2ZB (five-class: 26 wk A and B, 39 wk A); 01M9KWWC4HRNE1KBZQEPVJ8MF7 (five-class: 39 wk B, 52 wk A and B); 01M9KWWN3Z2E3QEYAS5B8DGMA5 (seven-class: 26 wk A and B, 39 wk A); 01M9KWWYCR837PD7PT7S9WYAK3 (seven-class: 39 wk B, 52 wk A and B) | 56d90e02a | One GPU each on saturn (`launch_gpu.sh`, not CPU-only), three sets side by side per job: `sup_scratch/`, 216 runs of about 2 min. 36-42 min each. |

Final state: 3,457 cells, `evalu` 7,000 windows (registry), `eval` 7,000 windows (first, stratified), `all` 185,772 windows;
`meta/label_stats.json` holds the per-split target statistics (registry
`target_mean` / `target_std`), `meta/baselines_windows_eval.json` the reference
baselines.
