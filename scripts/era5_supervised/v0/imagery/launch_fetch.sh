#!/usr/bin/env bash
#
# Build one imagery version of a weather eval in a CPU-only Beaker job: write
# the 10 m windows (ERA5 series + label, olmoearth_pretrain/dataset_creation/
# <dataset>/imagery_windows.py), then fetch their Sentinel-2 and Sentinel-1
# mosaics from Planetary Computer (rslearn dataset prepare + materialize).
# Every stage is resumable: the windows are written once (skipped when
# meta/windows_eval.parquet exists), and rslearn skips what is already done.
#
# Usage (from a checkout of the repo; the commit must be pushed):
#   DATASET=fluxnet OUT=/weka/dfive-default/rslearn-eai/datasets/fluxnet/rslearn_dataset_10m \
#     HOST=<jupiter host> bash scripts/era5_supervised/v0/imagery/launch_fetch.sh
#   DRY_RUN=1 ...                 # print the gantry command only
#   REF=<full sha> BRANCH=<branch> ...   # submit another commit than the checkout's HEAD
#
# CPU-only: no --cpus / --memory (either would land the job on a GPU slot);
# one job per node, at most 64 workers.

set -euo pipefail

DATASET="${DATASET:?set DATASET to fluxnet or usdm}"
OUT="${OUT:?set OUT to the root of the new dataset}"
HOST="${HOST:?set HOST to a hostname (pick_nodes.sh ai2/jupiter 1)}"
WORKERS="${WORKERS:-64}"
NAME="${NAME:-${DATASET}_imagery_fetch}"
BUILD_ARGS="${BUILD_ARGS:-}"
REF="${REF:-$(git rev-parse HEAD)}"
BRANCH="${BRANCH:-$(git branch --show-current)}"
ACCOUNT=$(beaker account whoami --format text | awk 'NR==2{print $2}')
MOD="olmoearth_pretrain.dataset_creation.${DATASET}.imagery_windows"

STAGES="set -e; "
STAGES+="[ -f ${OUT}/meta/windows_eval.parquet ] || python -m ${MOD} --out ${OUT} --workers 32 ${BUILD_ARGS}; "
STAGES+="python -m rslearn.main dataset prepare --root ${OUT} --workers ${WORKERS}; "
STAGES+="python -m rslearn.main dataset materialize --root ${OUT} --workers ${WORKERS}; "
STAGES+="echo FETCH_DONE"

cmd=(
  "${GANTRY:-.venv/bin/gantry}" run
  --name "${NAME}"
  --description "Imagery windows of the ${DATASET} weather eval: 32 px chips at 10 m, 12 S2 + 12 S1 mosaics of 30 days from Planetary Computer, into ${OUT}; 0 GPU, ${WORKERS} workers; commit ${REF:0:9}"
  --beaker-image tylerr/olmo-core-tch291cu128-2025-11-25
  --ref "${REF}" --branch "${BRANCH}"
  --workspace ai2/earth-systems --budget ai2/atec-olmoearth
  --gh-token-secret "${ACCOUNT}_GITHUB_TOKEN"
  --priority urgent --gpus 0 --hostname "${HOST}"
  --min-runtime 45m --retries 3
  --weka dfive-default:/weka/dfive-default
  --env UV_CACHE_DIR=/weka/dfive-default/olmoearth_pretrain/uv-cache
  --env OMP_NUM_THREADS=1
  --install "uv sync --locked --all-extras"
  # Not in the lock: the Planetary Computer client rslearn's data sources need.
  # pystac is pinned below 1.16, which became a split package the client
  # cannot import from.
  --post-setup "uv pip install planetary-computer==1.0.0 pystac==1.13.0 pystac-client==0.8.6"
  --yes
  -- bash -c "${STAGES}"
)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi
GANTRY_CHECK_FOR_UPGRADES=0 "${cmd[@]}"
