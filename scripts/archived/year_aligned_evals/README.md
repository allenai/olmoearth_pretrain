# Year-aligned eval datasets

Scripts that build the `*_year_aligned` eval datasets: copies of nine existing
eval datasets (africa_crop_mask, canada_crops_coarse, canada_crops_fine,
descals, ethiopia_crops, glance, lcmap_lu, us_trees, pastis) whose windows are
re-anchored to the calendar year of their label, with imagery re-fetched as
twelve ascending 30-day Sentinel-1 + Sentinel-2 layers. This gives OlmoEarth
the same Jan-Dec support that AEF and Tessera are built over, so all three are
read over the same year. The original datasets are left untouched, so numbers
recorded against them stay comparable.

All nine are built and registered. These scripts are kept to rebuild a dataset,
re-run a failed stage, or add a layer set. Each script's docstring has its full
runbook and flags; this file is the order to run them in.

## Two trees

- **Staging**: `/weka/dfive-default/rslearn-eai/datasets/olmoearth_evals/<name>_year_aligned`.
  Everything below is built here.
- **Registered**: `/weka/dfive-default/olmoearth/eval_datasets/<name>_year_aligned`.
  Ingest copies staging here, and evals read this one.

## Pipeline

Run on a weka-mounted machine from the repo root, one dataset at a time or all
at once (most scripts take `--only` / `ONLY=`).

| # | Step | Script |
|---|------|--------|
| 1 | Copy each eval dataset into staging, without the imagery that gets replaced (keeps the materialized AEF/Tessera layers) | `copy_year_aligned_seeds.sh` |
| 2 | Re-anchor windows to their label year and write the 24 monthly S1/S2 layers into `config.json`. Run `plan` first: windows it moves off the midpoint year need AEF/Tessera re-materialized. | `reanchor_year_aligned_dataset.py plan` / `apply` |
| 3 | Copy the original train/val/test split onto the copy. **Must run before ingest**, or ingest reshuffles val/test. | `copy_split_tags.py` |
| 4 | Prepare the monthly imagery (Beaker jobs; `plan` shows progress) | `setup_year_aligned_layers.py run --layer_set monthly` |
| 5 | Verify the prepared imagery: calendar-anchored windows, all layers present, dates ascending within the year | `check_year_aligned_imagery.py` |
| 6 | Materialize: re-run step 4's command, which advances to materialize once prepare reads complete | `setup_year_aligned_layers.py run --layer_set monthly` |
| 7 | Generate the packaged `model.yaml` per dataset (`--check` verifies the committed copies are current) | `build_year_aligned_eval_configs.py` |
| 8 | Ingest and register: `python -m olmoearth_pretrain.evals.studio_ingest.cli ingest ... --register` (exact command in the reanchor docstring) | - |

Optional layer sets, after the dataset exists:

- **Landsat** (input parity with AEF): `setup_year_aligned_layers.py run --layer_set landsat`,
  then `../../tools/backfill_eval_registry_provenance.py` (the edited `config.json`
  has a new hash) and step 7 again. The eval tasks are the
  `*_sentinel1_sentinel2_landsat` ones in `olmoearth_pretrain/internal/all_evals.py`.
- **Tessera v2** (our own run of the released student): `setup_year_aligned_layers.py run --layer_set tessera_v2`
  for the year-of-scenes fetch. It then prints the GPU `infer` command and the
  `../../tools/register_embedding_products.py` command to run. If a few fetch
  windows never materialize because of a scene that 404s at the source,
  `repair_tessera_v2_stragglers.sh` drops the dead scenes and re-materializes
  just those windows.

## Notes

- `setup_year_aligned_layers.py` and `check_year_aligned_imagery.py` are dry-run
  or read-only by default. Beaker jobs only go out with `--go`.
- prepare is bound by the Planetary Computer rate limit, which is per account:
  parallelize across datasets, never by stacking jobs on one dataset. See
  the `setup_year_aligned_layers.py` docstring.
- The registry pins each dataset's `config.json` by sha256. Any `config.json`
  edit needs `backfill_eval_registry_provenance.py`, or evals on that dataset
  fail loudly.
