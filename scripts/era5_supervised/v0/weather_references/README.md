# Weather references for the ERA5 integration eval table

What can be read from the 448-day daily ERA5-Land series alone, on each
weather eval, without OlmoEarth. Four references per eval, all on the same
windows, the same series and the same labels:

| Reference | What it is | Script |
|---|---|---|
| Pretrained | Our stand-alone ERA5 encoder after self-supervised pretraining, frozen, with a linear probe | `probe.py` |
| Random init | The same encoder with untrained weights, frozen, with the same probe: the floor pretraining has to beat | `probe.py` |
| Ridge on weather summaries | Ridge regression on 100 summary statistics of the series; no learned encoder | `ridge.py` |
| From scratch | The same encoder trained end to end on the eval's train windows, from random init | `scratch.py` |

## Files

- `tasks.json`: the evals (rows of the table), in the format of
  `../direct_registry.json`: where the windows are, which groups and tags make
  the train, val and test splits, the label, and which encoder output is read.
- `checkpoints.json`: the pretraining recipes that are probed, the reference
  recipe, and the seeds.
- `eval_data.py`: reads every eval's windows once, with the encoder's own
  loader, and stores them as tensors. The three scripts below start from these.
- `probe.py`, `ridge.py`, `scratch.py`: one reference each (two for `probe.py`).
- `summarize.py`: builds the table from the result files.
- `launch.sh`: runs one of the steps as a Beaker job.

## Evals

Every eval gives one label per window. Regression evals are scored with R2,
the classification eval (burn risk) with the PRAUC of the burned class: the
area under the precision-recall curve with "burned" as the positive class
(`prauc_class_1` in `olmoearth_pretrain/evals/metrics.py`). A random scorer
gets the share of burned windows, 0.33 on val and on test.

| Eval (`tasks.json`) | Label | Train / val / test windows |
|---|---|---|
| `lfmc_woody` | Live fuel moisture of woody vegetation (%) | 3,000 / 1,000 / 1,000 |
| `dfmc_1000h` | 1000-hour dead fuel moisture (%), gravimetric samples | 1,549 / 599 / 604 |
| `burn_risk` | Window burns or not (Canada NBAC) | 1,000 / 500 / 1,000 |
| `fluxnet_rgpp` | Relative GPP at flux towers | 1,000 / 1,000 / 1,000 |
| `usdm_change_last35d` | Change of US Drought Monitor class over 26 weeks, read from the last 35 days | 994 / 994 / 994 |
| `usdm_change_whole_window` | The same windows and label, read from the whole series | 994 / 994 / 994 |
| `snow_covered_days` | Snow-covered days of the water year | 8,000 / 3,000 / 3,000 |
| `crop_yield_maize` | CY-Bench maize yield (t/ha) | 3,000 / 1,000 / 1,000 |
| `crop_yield_wheat` | CY-Bench wheat yield (t/ha) | 3,000 / 1,000 / 1,000 |

The two USDM rows differ only in the readout. The encoder turns the series into
63 tokens of 14 days. "Whole series" is the encoder's pooled vector (the mean of
all tokens), used by every other eval. "Last 35 days" is the mean of the last 4
tokens. The ridge has no readout, so its two USDM rows are identical.

## Protocol

Nothing is chosen on test. Every choice below is made on val, and the test
score is the one that comes with that choice.

**Pretrained and random init.** The encoder is frozen and embeds every window.
A linear probe (`olmoearth_pretrain.evals.linear_probe`, the probe of the
OlmoEarth evals: 50 epochs, batch 256) is trained on the train embeddings at 8
learning rates from 1e-4 to 3e-1. For each encoder the learning rate with the
best val score is kept.

- A *recipe* is one pretraining configuration. Each recipe was pretrained
  three times with different seeds, for 50,000 steps.
- *Reference recipe*: `era5enc_1601_doyc`. The table gives the mean and standard
  deviation of test over its three runs.
- *Recipe picked on val*: among the recipes of `checkpoints.json`, the one
  whose three runs have the best mean val score on that eval; the table gives
  its test mean and standard deviation.
- *Random init*: the reference recipe's architecture with untrained weights,
  three seeds.

Of the 20 recipes pretrained in the v1.4 to v1.6 batches, `checkpoints.json`
keeps the 8 that no read-out found worse than the reference. Left out: the
128- and 256-wide encoders, the three changed token lengths, the four recipes
with a learned position embedding, the two that mask the warm-up buffer, and
the one that gates the pressure loss.

**Ridge on weather summaries.** The features are computed in `ridge.py` from
the stored series: per band, the mean over the last 8, 30, 90 and 365 days and
over the same 8, 30 and 83 days one year earlier (14 bands x 7 spans), plus the
day of year of the last day as sine and cosine. Features are standardised on
train. Ridge regression (logistic regression for burn risk) is fitted at 13
regularisation strengths; the one with the best val score is kept.

**From scratch.** The reference recipe's encoder starts from random init (the
three seeds of the random-init reference) with a linear head on the eval's
readout, and all weights are trained on the train windows: AdamW, batch 32,
up to 40 epochs, 7 learning rates from 1e-6 to 1e-3. The model is scored on
val after every epoch; training stops after 12 epochs without improvement and
the best val epoch is kept. The learning rate with the best mean val score over
the three seeds is kept; the table gives the mean and standard deviation of
test at that rate.

## Run

Each step is one script, run from the repo root. The first three need no GPU:

```bash
W=scripts/era5_supervised/v0/weather_references
python $W/eval_data.py              # once, first: about 45 minutes
python $W/ridge.py                  # seconds
python $W/probe.py                  # about 3 minutes per encoder on 32 CPU threads
python $W/scratch.py                # needs a GPU; --tasks <eval,...> to split
python $W/summarize.py
```

`launch.sh` runs a step as a Beaker job on a pushed commit (`GANTRY=` names the
gantry executable when the repo has no `.venv`):

```bash
STEP=data    CLUSTER=ai2/jupiter HOST=<node> bash $W/launch.sh
STEP=ridge   CLUSTER=ai2/jupiter HOST=<node> bash $W/launch.sh
STEP=probe   CLUSTER=ai2/jupiter HOST=<node> bash $W/launch.sh    # or --shard 0/3, 1/3, 2/3
STEP=scratch CLUSTER=<gpu cluster> bash $W/launch.sh --tasks <eval,...>
```

Results go to `/weka/dfive-default/hadriens/era5_weather_references/`:
`data/` (tensors and `counts.json`), `probe/<encoder>.jsonl`, `ridge.jsonl`,
`scratch/<eval>.jsonl`, `table.md` and `table.json`. `probe.py` and
`scratch.py` skip what is already in their result files, so a retried job
resumes.

## Results

Run on 2026-12-18. The data read, the ridge, the probes and the from-scratch
runs at learning rates 1e-5 to 1e-3 ran at commit `4779d631f`; the from-scratch
runs at 1e-6 and 3e-6 at `3c70bd99d`.

Burn risk was rescored on 2026-12-25 at commit `089873f57`, when its metric
changed from the F1 to the PRAUC of the burned class: its probes, ridge and
from-scratch runs were redone and selected on the new metric. The results
selected on F1 are kept in the results folder under
`checks/2026-12-25_selected_on_f1/`.

A cell is the test mean ± standard deviation over the three runs, then the val
mean in brackets. The ridge is a single fit. After the picked recipe comes its
name (without the `era5enc_` prefix), after the from-scratch score the learning
rate kept.

| Eval | Metric | Pretrained, reference recipe | Pretrained, recipe picked on val | From scratch | Ridge on weather summaries | Random init |
|---|---|---|---|---|---|---|
| `lfmc_woody` | R2 | 0.311 ± 0.008 (0.314) | 0.307 ± 0.015 (0.314), `1504_ln_shd1536` | 0.384 ± 0.007 (0.305), lr 1e-5 | 0.316 (0.296) | 0.338 ± 0.022 (0.279) |
| `dfmc_1000h` | R2 | 0.259 ± 0.049 (0.090) | 0.268 ± 0.039 (0.177), `1607_doyc_d512` | 0.228 ± 0.038 (0.236), lr 1e-5 | 0.237 (0.029) | 0.260 ± 0.004 (0.043) |
| `burn_risk` | PRAUC, burned class | 0.452 ± 0.037 (0.591) | 0.464 ± 0.028 (0.616), `1503_ln_shd768` | 0.432 ± 0.016 (0.607), lr 3e-5 | 0.376 (0.616) | 0.402 ± 0.035 (0.554) |
| `fluxnet_rgpp` | R2 | 0.506 ± 0.021 (0.438) | 0.532 ± 0.010 (0.475), `1505_ln_shd768_sd2` | 0.480 ± 0.005 (0.479), lr 1e-5 | 0.546 (0.510) | 0.465 ± 0.027 (0.452) |
| `usdm_change_last35d` | R2 | 0.235 ± 0.024 (0.227) | 0.239 ± 0.066 (0.255), `1606_doyc_kpe` | 0.330 ± 0.028 (0.298), lr 1e-4 | 0.353 (0.308) | 0.060 ± 0.021 (0.211) |
| `usdm_change_whole_window` | R2 | -0.013 ± 0.022 (0.133) | 0.028 ± 0.118 (0.144), `1407_halo75_nogate_ln` | 0.053 ± 0.052 (0.227), lr 1e-5 | 0.353 (0.308) | 0.018 ± 0.035 (0.163) |
| `snow_covered_days` | R2 | 0.914 ± 0.004 (0.904) | 0.917 ± 0.002 (0.906), `1607_doyc_d512` | 0.923 ± 0.001 (0.912), lr 3e-5 | 0.908 (0.883) | 0.858 ± 0.005 (0.842) |
| `crop_yield_maize` | R2 | 0.587 ± 0.003 (0.583) | 0.582 ± 0.015 (0.583), `1504_ln_shd1536` | 0.675 ± 0.013 (0.654), lr 1e-5 | 0.559 (0.517) | 0.535 ± 0.011 (0.479) |
| `crop_yield_wheat` | R2 | 0.513 ± 0.014 (0.652) | 0.513 ± 0.018 (0.658), `1504_ln_shd1536` | 0.596 ± 0.012 (0.692), lr 3e-5 | 0.551 (0.622) | 0.447 ± 0.018 (0.574) |

- From scratch gives the best weather-only test score on four rows: maize,
  wheat, LFMC and snow. The ridge is best on FLUXNET and on both USDM rows. On
  DFMC the four references are within one standard deviation. On burn risk
  the pretrained encoder is first (0.452), then from scratch (0.432), random
  init (0.402) and the ridge (0.376); a random scorer gets 0.33.
- Pretraining lifts the frozen encoder above random init on snow, maize,
  wheat, FLUXNET, USDM read from the last 35 days and burn risk (0.452
  against 0.402, with a standard deviation near 0.035 on each; the eight
  recipes are between 0.449 and 0.466). On DFMC the two are level on test. On
  LFMC pretraining is ahead on val and behind on test.
- The frozen pretrained encoder is 0.07 to 0.10 below the same encoder trained
  from scratch on maize, wheat, LFMC and USDM read from the last 35 days.
  Fine-tuning the pretrained encoder was not run.
- USDM read from the whole series does not carry over to test for any encoder
  reference (test between -0.01 and 0.05, val between 0.13 and 0.23).
- The recipe picked on val is within 0.05 of the reference recipe on test on
  every row.
- DFMC val and test do not move together (test 0.23 to 0.27, val 0.03 to
  0.24), so choices made on val are weak for this eval.

Windows with no ERA5 data at all are kept: 19 of 2,500 for burn risk and 30 of
5,000 for LFMC. The encoder sees them as missing and the ridge fills in the
train mean.

`table.json` in the results folder holds val and test for every recipe.

### Check against the in-loop evals (2026-12-22)

The pretraining runs score their encoder every 1,000 steps on the val windows
only, at one fixed probe learning rate per eval, with RMSE for regression and
accuracy for burn risk; step 0 is the untrained encoder. Those curves show a
clear gain from pretraining on LFMC, DFMC and burn risk. Scored the same way,
the probe results of this folder give the same numbers as the in-loop evals of
the same runs (means of the three seeds of `era5enc_1601_doyc`):

| Eval, scored the in-loop way | Untrained, val: in-loop (step 0) | Untrained, val: here | Pretrained, val: in-loop (step 50,000) | Pretrained, val: here | Untrained, test | Pretrained, test |
|---|---|---|---|---|---|---|
| LFMC: RMSE, probe learning rate 0.01 | 30.75 | 30.75 | 29.94 | 29.94 | 28.06 | 28.45 |
| Burn risk: accuracy, probe learning rate 0.003 | 0.693 | 0.691 | 0.749 | 0.750 | 0.570 | 0.573 |
| DFMC, old split (1,845 train / 907 val): RMSE, probe learning rate 0.03 | 11.47 | 11.46 | 10.71 | 10.72 | no test split | no test split |
| DFMC, split of 2026-12-12 (the one used here): RMSE, probe learning rate 0.03 | not run | 12.83 | not run | 12.55 | 9.01 | 8.95 |

Where the table of results above shows less gain, there is one reason per
eval:

- LFMC: the gain is on val (RMSE lower by 0.81), not on test (higher by 0.39,
  inside the untrained encoder's seed spread of 0.43). The in-loop evals never
  scored test. Val and test also rank the four references differently, so
  neither 1,000-window split settles which reference is best.
- DFMC: the in-loop evals used the old split (`dfmc1000h_grav_eval` in
  `../direct_registry.json`), which has no test windows. On the split of
  2026-12-12 the same encoders gain 0.28 on val and 0.06 on test, against
  0.75 on the old val.
- Burn risk: the metric, changed on 2026-12-25. The table first used the F1
  of the burned class, which cannot rank the references: one third of the
  windows are burned, so answering "burned" for every window gives an F1 of
  0.50 on test, and every reference scored between 0.37 and 0.52. The PRAUC of
  the burned class shows the gain from pretraining on both splits: 0.591
  against 0.554 on val, 0.452 against 0.402 on test. AUROC of the same runs
  agrees: on test, pretrained 0.640, from scratch 0.613, ridge 0.602, random
  init 0.600.

The first two rows and the new-split row come from the stored
`probe/*.jsonl` files, which hold every metric at every learning rate. The
old-split row was read and probed with `eval_data.read_split` and
`probe.probe`; the script and its output are in the results folder under
`checks/`.
