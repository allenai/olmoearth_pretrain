#!/usr/bin/env bash
#
# Build one imagery version of a weather eval in CPU-only Beaker jobs, in two
# stages that each submit one job:
#
#   STAGE=prepare      write the 10 m windows (ERA5 series + label,
#                      olmoearth_pretrain/dataset_creation/<dataset>/imagery_windows.py)
#                      unless meta/windows_eval.parquet exists, then search
#                      Planetary Computer for their Sentinel-2 and Sentinel-1
#                      scenes (rslearn dataset prepare). One job for the dataset.
#   STAGE=materialize  write the mosaics of one share of the windows (rslearn
#                      dataset materialize). Run once per share, each on its own
#                      node, after the prepare job has ended with PREPARE_DONE.
#
# Both stages are resumable (rslearn skips what is already done) and both end
# with a completeness check (imagery_coverage.py report --require ...): rslearn
# logs a failed search or download and moves on, so the check is what makes a
# rate-limited job fail and be retried instead of ending as if it had succeeded.
#
# The scene search is limited by Planetary Computer's request rate, not by CPUs:
# AI2's clusters share one outgoing address, and a first run with 64 search
# workers had 91% of its searches refused (HTTP 429) within 30 s. Hence few
# search workers, rslearn's retry with back-off, and up to three passes. With
# 16 workers about 3% of the searches are refused once and pass on a retry. The
# back-off is kept short because a search that fails for another reason holds
# its worker for the whole retry sequence.
#
# Usage (from a checkout of the repo; the commit must be pushed):
#   OUT=/weka/dfive-default/rslearn-eai/datasets/fluxnet/rslearn_dataset_10m
#   DATASET=fluxnet OUT=$OUT STAGE=prepare HOST=<jupiter host> \
#     bash scripts/era5_supervised/v0/imagery/launch_fetch.sh
#   # then, with one host per share (pick_nodes.sh ai2/jupiter <SHARDS>):
#   DATASET=fluxnet OUT=$OUT STAGE=materialize SHARD=0 SHARDS=6 HOST=<host 0> \
#     bash scripts/era5_supervised/v0/imagery/launch_fetch.sh
#   DRY_RUN=1 ...                 # print the gantry command only
#   REF=<full sha> BRANCH=<branch> ...   # submit another commit than the checkout's HEAD
#
# The downloads need an access token per storage container, from an endpoint
# that is rate-limited the same way. The workers of a job share one token
# (dataset_creation/imagery_sources.py); without that, eight jobs of 64 workers
# blocked the endpoint for every AI2 job and ran no faster than one.
#
# CPU-only: no --cpus / --memory (either would land the job on a GPU slot);
# one job per node, at most 64 download workers per job.

set -euo pipefail

DATASET="${DATASET:?set DATASET to fluxnet or usdm}"
OUT="${OUT:?set OUT to the root of the new dataset}"
STAGE="${STAGE:?set STAGE to prepare or materialize}"
HOST="${HOST:?set HOST to a hostname (pick_nodes.sh ai2/jupiter 1)}"
BUILD_ARGS="${BUILD_ARGS:-}"
REF="${REF:-$(git rev-parse HEAD)}"
BRANCH="${BRANCH:-$(git branch --show-current)}"
ACCOUNT=$(beaker account whoami --format text | awk 'NR==2{print $2}')
MOD="olmoearth_pretrain.dataset_creation.${DATASET}.imagery_windows"
COVER="python -m olmoearth_pretrain.dataset_creation.imagery_coverage"
RSLEARN="python -m rslearn.main dataset"

case "${STAGE}" in
  prepare)
    WORKERS="${WORKERS:-16}"
    NAME="${NAME:-${DATASET}_imagery_prepare}"
    WHAT="window writing and scene search, ${WORKERS} search workers with retries"
    STAGES="set -e; "
    STAGES+="[ -f ${OUT}/meta/windows_eval.parquet ] || python -m ${MOD} --out ${OUT} --workers 32 ${BUILD_ARGS}; "
    STAGES+="for attempt in 1 2 3; do "
    STAGES+="${RSLEARN} prepare --root ${OUT} --workers ${WORKERS} --retry-max-attempts 6 --retry-backoff-seconds 10; "
    STAGES+="if ${COVER} report --root ${OUT} --require prepared; then echo PREPARE_DONE; exit 0; fi; "
    STAGES+="sleep 120; "
    STAGES+="done; "
    STAGES+="exit 1"
    ;;
  materialize)
    WORKERS="${WORKERS:-64}"
    SHARD="${SHARD:?set SHARD to the share this job takes (from 0)}"
    SHARDS="${SHARDS:?set SHARDS to the number of shares}"
    NAME="${NAME:-${DATASET}_imagery_mat_s${SHARD}of${SHARDS}}"
    WHAT="mosaics of share ${SHARD} of ${SHARDS}, ${WORKERS} workers"
    STAGES="set -e; "
    STAGES+="${COVER} shard --root ${OUT} --index ${SHARD} --count ${SHARDS} --out /tmp/shard.txt; "
    STAGES+="${RSLEARN} materialize --root ${OUT} --workers ${WORKERS} --retry-max-attempts 4 --retry-backoff-seconds 15 --window \$(cat /tmp/shard.txt); "
    STAGES+="${COVER} report --root ${OUT} --index ${SHARD} --count ${SHARDS} --require materialized; "
    STAGES+="echo MATERIALIZE_DONE"
    ;;
  *)
    echo "STAGE must be prepare or materialize, not ${STAGE}" >&2
    exit 1
    ;;
esac

cmd=(
  "${GANTRY:-.venv/bin/gantry}" run
  --name "${NAME}"
  --description "Imagery windows of the ${DATASET} weather eval (32 px chips at 10 m, 12 S2 + 12 S1 mosaics of 30 days from Planetary Computer) in ${OUT}: ${WHAT}; 0 GPU; commit ${REF:0:9}"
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
