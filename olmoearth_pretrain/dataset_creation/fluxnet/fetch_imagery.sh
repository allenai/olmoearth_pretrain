#!/usr/bin/env bash
#
# Fill the Sentinel-2 and Sentinel-1 layers of the FLUXNET imagery windows with
# rslearn, then check that every window has them (see README.md).
#
#   bash fetch_imagery.sh prepare DIR       write the windows if meta/windows_eval.parquet
#                                           is missing, then search the scenes (one job)
#   bash fetch_imagery.sh materialize DIR   write the mosaics (two jobs on two nodes,
#                                           each over the whole dataset)
#   bash fetch_imagery.sh check DIR         report only
#
# rslearn skips the layers a window already has and takes the windows in random
# order, so a rerun only does what is left and two materialize jobs share the
# work. Both stages end with the check. After prepare it exits 1 if a window is
# left undone, so a Beaker job with --retries reruns the search. After
# materialize it only reports, since the other job may still be running: once
# both have ended, rerun materialize if the check still shows windows left.
set -euo pipefail

STAGE="${1:?stage: prepare, materialize or check}"
ROOT="${2:?root of the imagery dataset}"
CHECK="python -m olmoearth_pretrain.dataset_creation.check_layers --root ${ROOT}"

case "${STAGE}" in
  prepare)
    # windows_eval.parquet is written after the last window.
    [ -f "${ROOT}/meta/windows_eval.parquet" ] ||
      python -m olmoearth_pretrain.dataset_creation.fluxnet.imagery_windows --out "${ROOT}" --workers 32
    rslearn dataset prepare --root "${ROOT}" --workers 16 \
      --retry-max-attempts 6 --retry-backoff-seconds 10
    ${CHECK} --stage prepare
    ;;
  materialize)
    rslearn dataset materialize --root "${ROOT}" --workers 64 \
      --retry-max-attempts 4 --retry-backoff-seconds 15
    ${CHECK} --stage materialize || echo "Windows left: rerun materialize once both jobs have ended."
    ;;
  check)
    ${CHECK}
    ;;
  *)
    echo "unknown stage: ${STAGE}" >&2
    exit 2
    ;;
esac
