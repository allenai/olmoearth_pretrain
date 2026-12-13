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

## Imagery version (10 m windows with Sentinel-1 and Sentinel-2)

To score the eval with OlmoEarth's imagery inputs as well, a new eval subset is
written as 32 x 32 px UTM windows at 10 m on the cell centre, with the same
`era5_daily` series and a `label` point carrying every target, plus
`sentinel2` and `sentinel1`: up to 12 mosaics of 30 days before the anchor
from Planetary Computer, most recent first.

A 320 m window cannot carry a severity averaged over a 9 km cell, so only
cell-weeks where the whole cell holds one USDM class, on the anchor map and 26
weeks earlier, are kept. The headline target `dpast26` (class change over 26
weeks) is then the same whole number for the window and the cell. The draw is
the seven-class design of the USDM design study:

- anchors from 2018 on (Sentinel era), same cell and water-year splits;
- the change clipped to +-3 gives seven classes, each 1/7 of every split
  (142 per class, 994 per split);
- the unchanged class has the same severity mix in every split: half
  drought-free, 1/8 each at D0, D1, D2 and D3 (71 / 18 / 18 / 18 / 17 of 142).
  Without it, unchanged samples are mostly drought-free in train and
  validation but mostly in drought in test (2022, a persistent-drought year);
- a cell gives at most one sample per class, and two samples of the same cell
  are at least 26 weeks apart;
- each class is spread over US states: the samples of a split are chosen in
  one exact assignment (a small integer program, scipy `milp`, seconds per
  split) that minimises the samples above an even share per (class, state).
  Drawing class by class can leave test short; the joint assignment does not;
- if a class comes up short, every class of that split is cut to the largest
  size that can be met.

Dry run (2026-12-12, seed 0): 142 per class in every split; train 790 cells
over 48 states (largest state 2.8%), validation 447 cells over 24 states
(Colorado 10.9%), test 568 cells over 36 states (Texas 9.6%).

Window options add `us_state` and `change_class`; `n750` and `n500` tag the
smaller balanced subsets inside the draw, which keep each class's severity
mix. `--dry-run` draws and logs the summary (windows, cells, US states and
severity mix per class, smallest gap per cell) without writing windows.

| File | Role |
|---|---|
| `imagery_windows.py` | draws the samples and writes the windows (ERA5 series and label) with rslearn |
| `imagery_dataset.json` | the rslearn dataset config, copied to `config.json`; rslearn's own Planetary Computer sources |
| `fetch_imagery.sh` | `prepare` (writes the windows if needed, then searches the scenes), `materialize` (writes the mosaics), `check` |
| `../check_layers.py` | per layer: windows prepared, windows materialized, windows per mosaic count; exits 1 if a window is undone |

Run as CPU-only Beaker jobs from a pushed commit: one `prepare` job, then two
`materialize` jobs on two different nodes, each over the whole dataset (rslearn
shuffles the windows and skips what is done, so the two share the work):

```bash
gantry run --name usdm_imagery_prepare --priority urgent --gpus 0 \
  --hostname <node> --min-runtime 45m --retries 3 \
  --workspace ai2/earth-systems --budget ai2/atec-olmoearth \
  --beaker-image tylerr/olmo-core-tch291cu128-2025-11-25 \
  --weka dfive-default:/weka/dfive-default --ref <full sha> --branch <branch> \
  --gh-token-secret <account>_GITHUB_TOKEN --env OMP_NUM_THREADS=1 \
  --install "uv sync --locked --all-extras" \
  --post-setup "uv pip install planetary-computer==1.0.0 pystac==1.13.0 pystac-client==0.8.6" \
  -- bash olmoearth_pretrain/dataset_creation/usdm/fetch_imagery.sh prepare <root>
# then the same command twice, on two other nodes, with "materialize"
```

The Planetary Computer client is not in the lock; pystac is pinned below 1.16,
which the client cannot import. No `--cpus` / `--memory`: either puts a CPU job
on a GPU slot.

**Why two materialize jobs, not ten.** The downloads need a Planetary Computer
access key, and its endpoint is rate-limited per network address, which all of
AI2's clusters share. Eight jobs of 64 workers blocked it for every AI2 job for
about 20 minutes and ran no faster than one. The scene search is rate-limited
the same way, hence 16 search workers with rslearn's retries.

**Reading the check.** `bash fetch_imagery.sh check <root>` prints one line
per layer: `prepared` and `materialized` should equal the window count, and the
histogram gives how many windows got 0, 1, ..., 12 mosaics (0 means no image in
any period, not an error). If a count falls short once every job has ended,
rerun that stage; it only does the windows left.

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

Final state: 3,457 cells, `evalu` 7,000 windows (registry), `eval` 7,000 windows (first, stratified), `all` 185,772 windows;
`meta/label_stats.json` holds the per-split target statistics (registry
`target_mean` / `target_std`), `meta/baselines_windows_eval.json` the reference
baselines.
