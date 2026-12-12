#!/usr/bin/env bash
#
# Pipelines of the USDM eval-design study (does a draw with fewer zero-change
# windows make a better eval; is a 52-week change a sensible target). Each one
# is the command of one CPU job (launch_cpu.sh, CMD="bash <this file> ..."):
#
#   class5 <seed>   five-class draw windows_eval_c<seed> (alt_eval_tables.py
#                   --mode class5 on dpast26) -> embeddings_c<seed> for the arm
#                   queue -> probes with both readouts -> reference baselines
#   classes <5|7> <26|39|52> <seed>
#                   class-balanced set windows_eval_k<K>w<L>_<seed>: K classes
#                   of the L-week change, the change the set is scored on
#                   (alt_eval_tables.py --mode class<K> --balance-target
#                   dpast<L>) -> embeddings_k<K>w<L>_<seed> -> probes of the
#                   26-, 39- and 52-week changes with both readouts -> reference
#                   baselines (ridge on the window summaries among them).
#                   k5w26_0 / k5w26_1 are the c0 / c1 draws of `class5`.
#   scratch <K>:<L>:<seed> ...
#                   the reference encoder trained from scratch on each named
#                   class-balanced set against the change it is balanced on
#                   (sup_scratch.py: both readouts, 3 learning rates, 3 seeds;
#                   best validation R2 and the test R2 of that epoch) ->
#                   sup_scratch/<table>__dpast<L>.jsonl. The sets run side by
#                   side on the job's GPU (launch_gpu.sh).
#   lags            long-lag targets (39, 52 weeks) on the u0 / u1 draws
#                   (windows_eval_u<k>_lags) -> probes on their existing
#                   embeddings with both readouts -> reference baselines with
#                   the lag oracle
#
# Every step skips what exists, so a retried job resumes. Only new tables,
# embedding and result directories are written; compare with
# compare_designs.py.

set -euo pipefail

U=scripts/era5_supervised/v0/usdm
ROOT="${ROOT:-/weka/dfive-default/rslearn-eai/datasets/usdm}"
WORKERS="${WORKERS:-28}"
# Draws made before this study; the new ones exclude their windows.
PRIOR=windows_eval_s1,windows_eval_u0,windows_eval_u1

probe() {  # probe <emb dir> <table> <results prefix> <tasks>
  python "${U}/emb_probe.py" --root "${ROOT}" --tasks "$4" --emb-dir "$1" --table "$2" \
    --pooling last4 --results-dir "${ROOT}/$3_last4" --workers "${WORKERS}" --threads 2
  python "${U}/emb_probe.py" --root "${ROOT}" --tasks "$4" --emb-dir "$1" --table "$2" \
    --pooling mean --results-dir "${ROOT}/$3" --workers "${WORKERS}" --threads 2
}

case "${1:?class5 <seed> | classes <5|7> <lag> <seed> | scratch <K>:<L>:<seed> ... | lags}" in
  scratch)
    shift
    pids=()
    for spec in "$@"; do
      IFS=: read -r k lag seed <<< "${spec}"
      # The five-class 26-week sets predate the k<K>w<L> names.
      table="windows_eval_k${k}w${lag}_${seed}"
      if [[ "${k}:${lag}" == "5:26" ]]; then table="windows_eval_c${seed}"; fi
      python "${U}/sup_scratch.py" --root "${ROOT}" --table "${table}" --target "dpast${lag}" &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
    if [[ "${status}" != "0" ]]; then echo "a from-scratch run failed" >&2; exit 1; fi
    ;;
  classes)
    k="${2:?5 or 7 classes}"; lag="${3:?26, 39 or 52 weeks}"; seed="${4:?seed 0 or 1}"
    name="k${k}w${lag}"
    # Seed 1 excludes seed 0's windows, so it needs that table (deterministic;
    # built here too if the seed-0 job has not written it yet).
    python "${U}/alt_eval_tables.py" --root "${ROOT}" --name "windows_eval_${name}_0" --mode "class${k}" \
      --balance-target "dpast${lag}" --seed 0 --exclude "${PRIOR}"
    if [[ "${seed}" != "0" ]]; then
      python "${U}/alt_eval_tables.py" --root "${ROOT}" --name "windows_eval_${name}_${seed}" --mode "class${k}" \
        --balance-target "dpast${lag}" --seed "${seed}" --exclude "${PRIOR},windows_eval_${name}_0"
    fi
    python "${U}/dump_embeddings.py" --root "${ROOT}" --queue "${U}/queues/arms.json" \
      --table "windows_eval_${name}_${seed}" --out "embeddings_${name}_${seed}"
    probe "embeddings_${name}_${seed}" "windows_eval_${name}_${seed}" "probe_results_${name}_${seed}" \
      "[usdm_dpast26_eval,usdm_dpast39_eval,usdm_dpast52_eval]"
    python "${U}/baselines.py" --root "${ROOT}" --table "windows_eval_${name}_${seed}" \
      --targets dpast26,dpast39,dpast52 --lag-oracle 26,39,52
    ;;
  class5)
    seed="${2:?seed 0 or 1}"
    # c1 excludes c0, so it needs c0's table (deterministic; built here too if
    # the c0 job has not written it yet).
    python "${U}/alt_eval_tables.py" --root "${ROOT}" --name windows_eval_c0 --mode class5 --seed 0 \
      --exclude "${PRIOR}"
    if [[ "${seed}" != "0" ]]; then
      python "${U}/alt_eval_tables.py" --root "${ROOT}" --name "windows_eval_c${seed}" --mode class5 \
        --seed "${seed}" --exclude "${PRIOR},windows_eval_c0"
    fi
    python "${U}/dump_embeddings.py" --root "${ROOT}" --queue "${U}/queues/arms.json" \
      --table "windows_eval_c${seed}" --out "embeddings_c${seed}"
    probe "embeddings_c${seed}" "windows_eval_c${seed}" "probe_results_c${seed}" \
      "[usdm_dpast26_eval,usdm_dpast13_eval,usdm_dpast52_eval,usdm_sev_eval]"
    python "${U}/baselines.py" --root "${ROOT}" --table "windows_eval_c${seed}" \
      --targets sev,dpast13,dpast26,dpast52 --lag-oracle 26,52
    ;;
  lags)
    for draw in u0 u1; do
      python "${U}/alt_eval_tables.py" --root "${ROOT}" --name "windows_eval_${draw}_lags" --mode copy \
        --source "windows_eval_${draw}"
      probe "embeddings_${draw}" "windows_eval_${draw}_lags" "probe_results_${draw}_lags" \
        "[usdm_dpast26_eval,usdm_dpast39_eval,usdm_dpast52_eval]"
    done
    for draw in u0 u1; do
      python "${U}/baselines.py" --root "${ROOT}" --table "windows_eval_${draw}_lags" \
        --targets sev,sev_m26,sev_m39,sev_m52,dpast13,dpast26,dpast39,dpast52 --lag-oracle 26,39,52
    done
    ;;
  *) echo "unknown pipeline $1" >&2; exit 1 ;;
esac
echo DONE
