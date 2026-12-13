# FLUXNET flux-tower eval from ERA5-Land daily

Turns the eddy-covariance flux tower archives of the FLUXNET network
(ONEFlux v1.3 FLUXNET-format products from AmeriFlux, the ICOS Carbon Portal
and TERN, plus older FLUXNET2015-style FULLSET archives some sites still use)
into an rslearn dataset for the ERA5 daily encoder evals
(`scripts/era5_supervised/v0`, tasks `fluxnet_*_eval`).

The question each sample asks: given the 448 days of ERA5-Land daily weather
at a tower's 0.1 deg cell, what were the tower's mean fluxes over the last 8
days? GPP needs the phenological state (temperature and moisture history) as
well as the current radiation and VPD, so it exercises the whole history, and
it is continuous, global and has real headroom. The encoder sees only
meteorology, so the targets are not functions of the input: GPP is not an
ERA5-Land variable. LE is partly circular (ERA5-Land's `e` is modelled
evaporation); it is kept as a secondary eval.

Root on weka: `/weka/dfive-default/rslearn-eai/datasets/fluxnet/`.

## Stages

| Stage | Module | Output |
|---|---|---|
| 1 | `download` | `raw/catalog.csv`, `raw/<hub>/*.zip`, `raw/download_status.csv` |
| 2 | `targets` | `meta/daily/<site>__<hub>.parquet`, `meta/sites.parquet` |
| 3 | `era5` | `meta/era5/<site>.npy`, `meta/era5_dates.npy`, `meta/era5_cells.parquet` |
| 4 | `write_windows` | `meta/candidates.parquet`, `meta/sites_split.parquet`, `meta/windows_{all,eval}.parquet`, `meta/label_stats.json`, `rslearn_dataset/` |

`scripts/era5_supervised/v0/fluxnet/launch_build.sh` runs all four in one
CPU-only Beaker job; every stage is resumable or idempotent.

### Download (stage 1)

Does what the FLUXNET Shuttle (github.com/fluxnet/shuttle, announced May 2026)
does, with plain HTTP calls: AmeriFlux `amfcdn.lbl.gov/api/v2` (downloads are
logged with the Shuttle's anonymous `fluxnetshuttle` id, no personal
information), the ICOS SPARQL endpoint (`miscFluxnetArchiveProduct`: ICOS,
European Fluxes Database, JapanFlux, ChinaFlux, KoFlux, SAEON and the FLUXNET
legacy collection; the `licence_accept` link accepts CC-BY-4.0 per object) and
TERN's THREDDS catalogue. No account is needed. All data are CC-BY-4.0:
`raw/catalog.csv` keeps every product's citation, and any publication must
cite each site's product.

### Targets (stage 2)

From each archive's daily file (`*_FLUXMET_DD_*`, or `*_FULLSET_DD_*` in
legacy archives) and BIF site metadata. A day is valid for GPP when either
partitioning (`GPP_NT_VUT_REF`, `GPP_DT_VUT_REF`) is present and
`NEE_VUT_REF_QC` (the daily fraction of measured or good-quality gap-filled
half-hours) is >= 0.5; for LE likewise with `LE_F_MDS_QC`.

### ERA5-Land series (stage 3)

From the weka mirror `datasets/era5_land_global.zarr` of the EarthDataHub
ERA5-Land daily UTC store that the pretraining corpus and the other ERA5 evals
were ingested from (rechunked to 10x10 cells x 3650 days, so a site is five
chunk reads). `era5 validate` compares it with the remote store value by value:
identical, except that **the mirror has no 29 February** (12 days over
1980-2026); those days are filled with the mean of 28 February and 1 March, so
at most one day of a window is synthetic.

Each site takes the nearest ERA5-Land land cell (up to 3 cells away for coastal
towers; the offset is recorded) and its own values, not interpolated ones.
rslearn-materialized windows from UTM projections (DFMC, the pretraining
corpus) carry resampled values instead; they correlate > 0.99 with the nearest
cell in flat terrain and less in mountains.

### Windows (stage 4)

Anchor dates `d` sit on a global 8-day grid, so target periods never overlap.
The ERA5 window is `[d - 448, d)` (as for DFMC: it ends the day before the
anchor) and the targets are means over its last 8 days `[d - 8, d)`, with at
least 6 valid days:

| Property | Target |
|---|---|
| `gpp` | GPP, gC m-2 d-1: per day the mean of the night- and day-time partitionings (`GPP_NT_VUT_REF`, `GPP_DT_VUT_REF`), or the one that exists (about 115 sites have no night-time GPP) |
| `rgpp` | relative GPP: `gpp` divided by the tower's 95th percentile of `gpp` (undefined below 0.5 gC m-2 d-1; capped at 1.5: dryland towers with a tiny 95th percentile reach 3-14 on rare spikes); the headline eval target |
| `le` | latent heat `LE_F_MDS`, W m-2 |
| `nee` | `NEE_VUT_REF` on the GPP days |
| `gpp_anom` | `gpp` minus the site's leave-one-year-out climatology at the same day of year (8-day GPP within +-7 days in every other year; >= 2 other years) |

Splits are spatial: towers within 50 km of each other (single linkage) form a
group, and groups go to train / val / test (70 / 15 / 15 % of sites) within
each coarse region (North and South America, Europe, Africa, Asia, Oceania).
Towers sharing a landscape or an ERA5 cell never straddle splits.

Two window groups, one window per (site, anchor):

- `all`: every candidate with `gpp`, on a 16-day grid, for supervised training
  (registry `fluxnet_gpp`, `fluxnet_le`, `fluxnet_gpp_anom`; tags `has_le`,
  `has_anom` select the windows defining each target).
- `eval`: a site-balanced subset (4000 train / 1500 val / 1500 test; sites are
  visited round-robin, so every site contributes before any contributes twice)
  of the candidates where `gpp`, `le` and `nee` are all defined; the
  registry `fluxnet_*_eval` tasks. A separate group so the in-loop evaluator does
  not scan the full set.

Window layout: WGS84 0.1 deg/px, 1x1 bounds on the pixel holding the tower
(rslearn only reads label features inside the window), `era5_daily` raster
`(14, 448, 1, 1)` float32 `NumpyRasterFormat` with per-day timestamps and
nodata -9999 in raw ECMWF units (normalization happens in the eval loader), and
a `label` point with the defined targets as properties. The task configs read
one property each with `allow_invalid: false`, so a missing target fails
instead of reading as 0.

## Imagery version (10 m windows with Sentinel-1 and Sentinel-2)

To score the eval with OlmoEarth's imagery inputs as well, the eval samples are
written again as 32 x 32 px UTM windows at 10 m centred on the tower, in
`/weka/dfive-default/rslearn-eai/datasets/fluxnet/rslearn_dataset_10m`:
1,000 windows per split, anchors from 2017 on (Sentinel era), same towers and
tower splits, round-robin over towers (`n750`, `n500` tag the smaller balanced
subsets inside the draw). Each window holds the same `era5_daily` series and
`label` point as the ERA5-only eval, plus `sentinel2` and `sentinel1`: up to 12
mosaics of 30 days before the anchor from Planetary Computer, most recent first.
A window keeps a Sentinel layer as soon as one period holds an image, so towers
above about 60 N still get Sentinel-2 outside midwinter.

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
gantry run --name fluxnet_imagery_prepare --priority urgent --gpus 0 \
  --hostname <node> --min-runtime 45m --retries 3 \
  --workspace ai2/earth-systems --budget ai2/atec-olmoearth \
  --beaker-image tylerr/olmo-core-tch291cu128-2025-11-25 \
  --weka dfive-default:/weka/dfive-default --ref <full sha> --branch <branch> \
  --gh-token-secret <account>_GITHUB_TOKEN --env OMP_NUM_THREADS=1 \
  --install "uv sync --locked --all-extras" \
  --post-setup "uv pip install planetary-computer==1.0.0 pystac==1.13.0 pystac-client==0.8.6" \
  -- bash olmoearth_pretrain/dataset_creation/fluxnet/fetch_imagery.sh prepare <root>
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

**Known gap.** Six Sentinel-1 scenes of 2021 and 2023 in Planetary Computer
have invalid footprints, and rslearn 0.1.5 fails the scene search of a window
whose candidates include one. 26 of the 3,000 windows are affected, all at
European towers (IT-Bsn, IT-BsB, AT-Zoe, IT-Tor, IT-NiG, ES-Pzb, IT-TrF,
DE-RuS, IT-Niv). The dataset on weka was prepared with a footprint repair
since removed, so those windows have their Sentinel-1; a rebuild with plain
rslearn would leave them without it.

## Provenance: how the dataset on weka was built (2026-10-26/27)

All builds are CPU-only Beaker jobs from `scripts/era5_supervised/v0/fluxnet/launch_build.sh`
on one Jupiter node each (48 workers).

| Step | Beaker experiment | Commit | What it did |
|---|---|---|---|
| Download | 01M5X5RTBQRZHCJCS7BJA3SPZV | 581175b81 | First 700 of 814 archives; stopped to add the FULLSET (legacy) archive layout. |
| Build 1 | 01M5XB4MFHK5MZK3WANNM4QJ54 | c38a497c7 | Catalogue + remaining downloads (814 / 814), targets, ERA5 series (813 sites; 790 on their own cell, 23 one cell away). Stopped before the windows: GPP was night-time partitioning only, and ~115 sites have none. |
| Build 2 | 01M5XE5JDWD1K60GMM5VX9MJ06 | 6a22dc212 | Targets with GPP = NT / DT mean, windows: `all` 106,320, `eval` 7,000. |
| rgpp | 01M5XVGTAJW3W9BBHMTER413FV | 003c042e4 | Added `rgpp`. Exposed a bug: candidate order came from `imap_unordered`, so the seeded eval draw changed and stale eval windows stayed behind (12,837). |
| Eval keys | 01M5XW5FDKXB95TANA2VQMX6T5 | 967791867 | `eval` group deleted and rewritten from the original 7,000 keys (now `meta/eval_keys.parquet`); candidates sorted. |
| rgpp cap | 01M5XWH4N222S60VP0Y46K0362 | 41c0b5e6a | `rgpp` capped at 1.5 (one dryland tower reached 13.6). Final state. |

Final state: 813 sites parsed, 757 with windows (524 train / 113 val / 120 test towers),
212,718 candidate anchors, `all` 106,320 windows, `eval` 4,000 / 1,500 / 1,500 windows over
513 / 111 / 113 towers. `meta/label_stats.json` holds the per-split target statistics (the
registry `target_mean` / `target_std`), `meta/baselines.json` the reference baselines.
