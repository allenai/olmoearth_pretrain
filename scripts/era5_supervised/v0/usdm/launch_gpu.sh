#!/usr/bin/env bash
#
# Run one command of the USDM eval tooling as a single-GPU Beaker job (the
# from-scratch supervised runs of run_design.sh). Same environment as
# launch_cpu.sh.
#
# Usage (repo root; the commit must be pushed):
#   NAME=usdm_scratch_a CMD="bash scripts/era5_supervised/v0/usdm/run_design.sh scratch 5:26:0 5:26:1 5:39:0" \
#     bash scripts/era5_supervised/v0/usdm/launch_gpu.sh
#   DRY_RUN=1 ...    # print the gantry command only
#
# The commands skip what is already written, so a retried or preempted job
# resumes.

set -euo pipefail

NAME="${NAME:?set NAME}"
CMD="${CMD:?set CMD to the command to run from the repo root}"
CLUSTER="${CLUSTER:-ai2/saturn}"
MIN_RUNTIME="${MIN_RUNTIME:-2h}"
ACCOUNT=$(beaker account whoami --format text | awk 'NR==2{print $2}')
REF=$(git rev-parse HEAD)

cmd=(
  "${GANTRY:-.venv/bin/gantry}" run
  --name "${NAME}"
  --description "USDM eval GPU job: ${CMD}; 1 GPU on ${CLUSTER}; commit ${REF:0:9}"
  --beaker-image tylerr/olmo-core-tch291cu128-2025-11-25
  --ref "${REF}" --branch "$(git branch --show-current)"
  --workspace ai2/earth-systems --budget ai2/atec-olmoearth
  --gh-token-secret "${ACCOUNT}_GITHUB_TOKEN"
  --priority urgent --gpus 1 --cluster "${CLUSTER}" --shared-memory 96GiB
  --min-runtime "${MIN_RUNTIME}" --retries 2
  --weka dfive-default:/weka/dfive-default
  --env UV_CACHE_DIR=/weka/dfive-default/olmoearth_pretrain/uv-cache
  --env OMP_NUM_THREADS=4
  --install "uv sync --locked --all-extras"
  --post-setup "uv pip install zarr breizhcrops==0.0.4.1"
  --yes
  -- bash -c "${CMD}"
)
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi
GANTRY_CHECK_FOR_UPGRADES=0 "${cmd[@]}" 2>&1 | grep -E 'beaker.org/ex|rror' || true
