#!/usr/bin/env bash
#
# Launch one step of the weather-reference table as a Beaker job, in the
# environment of the ERA5 training runs (same image, uv lock and secrets).
#
#   STEP=data    bash launch.sh           # CPU: read the evals' windows once
#   STEP=ridge   bash launch.sh           # CPU: ridge on weather summaries
#   STEP=probe   bash launch.sh --shard 0/3   # CPU: pretrained and random init
#   STEP=scratch bash launch.sh --tasks snow_covered_days   # 1 GPU: from scratch
#
# Arguments after the script name go to the step's Python script. Run from the
# repo root, on a pushed commit.
#
# CLUSTER   cluster of the job (required)
# HOST      CPU steps: the node to run on (required; one job per node)
# NAME      Beaker job name (default weather_references_<step>)
# GANTRY    gantry executable (default .venv/bin/gantry)
# DRY_RUN=1 print the gantry command only

set -euo pipefail

STEP="${STEP:?set STEP to data, ridge, probe or scratch}"
CLUSTER="${CLUSTER:?set CLUSTER}"
NAME="${NAME:-weather_references_${STEP}}"
GANTRY="${GANTRY:-.venv/bin/gantry}"
FOLDER=scripts/era5_supervised/v0/weather_references
ACCOUNT=$(beaker account whoami --format text | awk 'NR==2{print $2}')

case "${STEP}" in
  data) SCRIPT=eval_data.py ;;
  ridge) SCRIPT=ridge.py ;;
  probe | scratch) SCRIPT="${STEP}.py" ;;
  *) echo "unknown STEP=${STEP}" >&2; exit 1 ;;
esac
case "${STEP}" in
  scratch) PLACEMENT=(--gpus 1 --shared-memory 96GiB --env OMP_NUM_THREADS=8) ;;
  # CPU-only: no CPU or memory request, so the job sees the whole node.
  *) PLACEMENT=(--gpus 0 --hostname "${HOST:?CPU steps need HOST}" --env OMP_NUM_THREADS=32) ;;
esac

cmd=(
  "${GANTRY}" run
  --name "${NAME}"
  --beaker-image tylerr/olmo-core-tch291cu128-2025-11-25
  --ref "$(git rev-parse HEAD)" --branch "$(git branch --show-current)"
  --workspace ai2/earth-systems --budget ai2/atec-olmoearth
  --gh-token-secret "${ACCOUNT}_GITHUB_TOKEN"
  --priority urgent --cluster "${CLUSTER}" "${PLACEMENT[@]}"
  --min-runtime 90m --retries 3
  --weka dfive-default:/weka/dfive-default
  --env UV_CACHE_DIR=/weka/dfive-default/olmoearth_pretrain/uv-cache
  --install "uv sync --locked --all-extras"
  --post-setup "uv pip install breizhcrops==0.0.4.1"
  --yes
  -- python "${FOLDER}/${SCRIPT}" "$@"
)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi
GANTRY_CHECK_FOR_UPGRADES=0 "${cmd[@]}"
