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
the classification eval (burn risk) with the F1 of the burned class.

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
up to 40 epochs, 5 learning rates from 1e-5 to 1e-3. The model is scored on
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

Not run yet.
