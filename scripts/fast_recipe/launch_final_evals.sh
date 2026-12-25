#!/bin/bash
# Launch the 32-config final evals (6 x 1-GPU jobs) or the 1-job screening eval for one
# checkpoint, with the flags the reference's final_stack10b_p0..p5 ran with
# (checkpoint_sweep_evals.py, OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1, run_on_test=false).
#
# Usage:
#   scripts/fast_recipe/launch_final_evals.sh <checkpoint_dir> <step> <module_path> <name_prefix> \
#       [--test] [--bins all|one|pixel|screen|screen2|screen2x|screen3|pastis|diag_teacher] [--only I,J,...] [--dry]
#
#   <checkpoint_dir>  run folder holding step<step>/ (model_and_optim/ or weights.pth)
#   <module_path>     repo-relative recipe module the eval job rebuilds the model from; its
#                     build_trainer_config must carry the 32 tasks (fast_recipe_evals.
#                     set_final_eval_tasks), checked here before anything launches
#   <name_prefix>     W&B/Beaker names: <prefix>_p0..p5 (all), else <prefix>_<bins>
#                     (_one, _pixel, _screen, _screen2, _screen2x)
#   --test            also score the test split (run_on_test=true): adds eval/test/<config>;
#                     the headline eval/<config> stays the val split. Names get _test.
#   --bins            all (default): the six final_bins jobs; one: all 32 in one job (cheap
#                     models); pixel: the 20 configs a per-pixel model does not repeat
#                     (eval_bins.PIXEL_BIN); screen: one ~37 min job; screen2: one ~50 min
#                     job (screen with year-aligned PASTIS instead of catalog PASTIS);
#                     screen2x: one ~27 min job with screen2's configs that screen lacks
#                     (completes screen2 next to an existing screen run). Times are at the
#                     tasks' own loader workers; see EVAL_NUM_WORKERS. diag_teacher: the
#                     student-vs-teacher readout diagnostic (module
#                     scripts/fast_recipe/diag_teacher_readout.py, or
#                     diag_teacher_readout_ref.py for base.py checkpoints such as the
#                     reference; W&B group diag_evals).
#   --only            launch only these bins (0-based indices into --bins, e.g. 0,1); names
#                     keep their index (<prefix>_p<i>), so a set launched a few bins at a
#                     time still scores as one arm (to cap the GPUs in use)
#   --dry             dry_run_evaluate for every job (no launch; prints the resolved config)
#
# Environment (defaults):
#   REPO=<repo holding this script>  checkout to launch from: must be clean, and HEAD pushed
#                                    (gantry checks out the pushed commit)
#   PY=$REPO/.venv/bin/python   PRIORITY=urgent   CLUSTERS=[ai2/jupiter]
#   WANDB_PROJECT=josiahs_fast_recipe   WANDB_GROUP=final_evals (screen*: screen_evals)
#   LOG_DIR=/weka/dfive-default/josiah/fast_recipe/runs/evals/<name_prefix>
#   EXTRA_OVERRIDES=""  extra CLI overrides for every job (e.g.
#                       "--train_module.compile_model=false"); none by default, like the
#                       reference's finals
#   EVAL_NUM_WORKERS=16 raise the DataLoader workers of every task that uses any (8 for
#                       the AEF tasks, 2 for PASTIS) to at least this many; m-eurosat (0)
#                       is left alone. Eval time is loading the eval data (~1 CPU-s per
#                       year-aligned sample, single-threaded; a 1-GPU job has ~18 CPUs),
#                       and embedding loaders read in order, so scores do not change
#                       (~2x faster PASTIS year-aligned, ~25% faster big kNN configs).
#                       EVAL_NUM_WORKERS=0 keeps the tasks' own workers, like the reference.
set -u -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
PY=${PY:-$REPO/.venv/bin/python}

if [ $# -lt 4 ]; then sed -n '2,/^set -u/p' "$0" | sed '$d'; exit 2; fi
CKDIR=$1; STEP=$2; MODULE=$3; PREFIX=$4; shift 4
TEST=false; BINS=all; MODE=launch; ONLY=
while [ $# -gt 0 ]; do
  case $1 in
    --test) TEST=true ;;
    --bins) BINS=$2; shift ;;
    --bins=*) BINS=${1#--bins=} ;;
    --only) ONLY=$2; shift ;;
    --only=*) ONLY=${1#--only=} ;;
    --dry) MODE=dry ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
case $BINS in all|one|pixel|screen|screen2|screen2x|screen3|pastis|diag_teacher|crop_gap) ;; *) echo "--bins must be all, one, pixel, screen, screen2, screen2x, screen3, pastis, diag_teacher or crop_gap"; exit 2 ;; esac

PRIORITY=${PRIORITY:-urgent}
CLUSTERS=${CLUSTERS:-[ai2/jupiter]}
CLUSTER1=$(echo "$CLUSTERS" | tr -d '[]' | cut -d, -f1)
WANDB_PROJECT=${WANDB_PROJECT:-josiahs_fast_recipe}
case $BINS in
  screen*|pastis) WANDB_GROUP=${WANDB_GROUP:-screen_evals} ;;
  diag*|crop_gap) WANDB_GROUP=${WANDB_GROUP:-diag_evals} ;;
  *) WANDB_GROUP=${WANDB_GROUP:-final_evals} ;;
esac
SUFFIX=""; [ "$TEST" = true ] && SUFFIX=_test
LOG_DIR=${LOG_DIR:-/weka/dfive-default/josiah/fast_recipe/runs/evals/$PREFIX}
EXTRA_OVERRIDES=${EXTRA_OVERRIDES:-}
EVAL_NUM_WORKERS=${EVAL_NUM_WORKERS-16}
[ "$EVAL_NUM_WORKERS" = 0 ] && EVAL_NUM_WORKERS=

cd "$REPO" || exit 1
[ -f "$MODULE" ] || { echo "no module $REPO/$MODULE"; exit 1; }
[ -d "$CKDIR/step$STEP" ] || { echo "no checkpoint $CKDIR/step$STEP"; exit 1; }
[ -d "$CKDIR/step$STEP/model_and_optim" ] || [ -f "$CKDIR/step$STEP/weights.pth" ] \
  || { echo "step$STEP has neither model_and_optim/ nor weights.pth (save not finished?)"; exit 1; }

# Gantry launches the pushed HEAD commit: refuse a dirty tree or an unpushed HEAD.
G="git -c safe.directory=*"
HEAD=$($G rev-parse HEAD)
DIRTY=$($G status --porcelain | head -5)
PUSHED=$($G branch -r --contains "$HEAD" 2>/dev/null | head -1)
if [ -n "$DIRTY" ] || [ -z "$PUSHED" ]; then
  msg="REPO=$REPO: $( [ -n "$DIRTY" ] && echo "dirty tree ($(echo "$DIRTY" | wc -l)+ paths)") $( [ -z "$PUSHED" ] && echo "HEAD ${HEAD:0:9} not on any remote branch")"
  if [ "$MODE" = launch ]; then
    echo "refusing to launch: $msg"
    echo "use a clean checkout at a pushed commit, e.g. git worktree add .claude/worktrees/eval-<sha> <sha>; REPO=... $0 ..."
    exit 1
  fi
  echo "WARNING (dry run only): $msg"
  [ -z "$PUSHED" ] && echo "WARNING: gantry also refuses dry_run_evaluate for an unpushed HEAD (UnpushedChangesError); push first to validate the launch config"
fi

mkdir -p "$LOG_DIR"
mapfile -t LINES < <(PYTHONPATH="$HERE" "$PY" "$HERE/eval_bins.py" "$BINS")
[ ${#LINES[@]} -gt 0 ] || { echo "no bins from eval_bins.py $BINS"; exit 1; }

# The module must carry every task we are about to request (checkpoint_sweep_evals
# raises on an unknown OE_EVAL_TASK_SUBSET name, but only inside the launched job).
ALL_TASKS=$(IFS=,; echo "${LINES[*]}")
WORKERS_FILE=$(mktemp)
PYTHONPATH="$REPO" "$PY" -W ignore - "$MODULE" "$ALL_TASKS" "$WORKERS_FILE" <<'EOF' || exit 1
import sys
from olmoearth_pretrain.internal.all_evals import load_user_module
from olmoearth_pretrain.internal.checkpoint_sweep_evals import get_train_run_eval_tasks
from olmoearth_pretrain.internal.common import build_common_components as default_common
module, wanted = sys.argv[1], set(sys.argv[2].split(","))
mod = load_user_module(module)
common = getattr(mod, "build_common_components", default_common)(module, "evaluate", "task_check", "local", [])
tasks = get_train_run_eval_tasks(mod, common) or {}
missing = sorted(wanted - set(tasks))
if missing:
    sys.exit(f"{module} lacks {len(missing)} requested tasks (use fast_recipe_evals.set_final_eval_tasks): {missing}")
print(f"{module}: has all {len(wanted)} requested tasks")
with open(sys.argv[3], "w") as f:  # each task's own DataLoader workers, for EVAL_NUM_WORKERS
    for name in sorted(wanted):
        f.write(f"{name} {tasks[name].num_workers}\n")
EOF

cmd=launch_evaluate; [ "$MODE" = dry ] && cmd=dry_run_evaluate
echo "$(date -u +%FT%TZ) $MODE $PREFIX bins=$BINS${ONLY:+ only=$ONLY}${EVAL_NUM_WORKERS:+ workers>=$EVAL_NUM_WORKERS} test=$TEST step=$STEP ckpt=$CKDIR module=$MODULE commit=${HEAD:0:9} priority=$PRIORITY clusters=$CLUSTERS wandb=$WANDB_PROJECT/$WANDB_GROUP" >> "$LOG_DIR/launches.txt"
i=0
for tasks in "${LINES[@]}"; do
  if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$i,"* ]]; then i=$((i + 1)); continue; fi
  if [ "$BINS" = all ]; then name=${PREFIX}_p$i$SUFFIX
  elif [ ${#LINES[@]} -gt 1 ]; then name=${PREFIX}_${BINS}_p$i$SUFFIX
  else name=${PREFIX}_$BINS$SUFFIX; fi
  log=$LOG_DIR/$name.$MODE.log
  worker_overrides=""
  if [ -n "$EVAL_NUM_WORKERS" ]; then
    for t in ${tasks//,/ }; do
      nw=$(awk -v t="$t" '$1 == t {print $2}' "$WORKERS_FILE")
      if [ "${nw:-0}" -gt 0 ] && [ "$nw" -lt "$EVAL_NUM_WORKERS" ]; then
        worker_overrides+=" --trainer.callbacks.downstream_evaluator.tasks.$t.num_workers=$EVAL_NUM_WORKERS"
      fi
    done
  fi
  # shellcheck disable=SC2086
  OE_EVAL_TASK_SUBSET="$tasks" TRAIN_SCRIPT_PATH="$MODULE" CHECKPOINT_DIR="$CKDIR" \
  CHECKPOINT_STEPS="$STEP" OE_LOOP_EVAL_FROM_TRAIN_CONFIG=1 PYTHONPATH="$REPO" \
  timeout -s KILL 600 "$PY" -W ignore olmoearth_pretrain/internal/checkpoint_sweep_evals.py \
    $cmd "$name" "$CLUSTER1" "--launch.clusters=$CLUSTERS" "--launch.priority=$PRIORITY" \
    --launch.follow=false --launch.num_gpus=1 --launch.task_name=eval \
    "--trainer.callbacks.downstream_evaluator.run_on_test=$TEST" \
    "--trainer.callbacks.wandb.project=$WANDB_PROJECT" \
    "--trainer.callbacks.wandb.group=$WANDB_GROUP" \
    "--trainer.callbacks.wandb.name=$name" $worker_overrides $EXTRA_OVERRIDES > "$log" 2>&1
  rc=$?
  url=$(grep -oE 'beaker.org/ex/[A-Z0-9]+' "$log" | head -1)
  extra=""
  [ "$MODE" = dry ] && extra=$(grep -oE "Would evaluate [0-9]+ checkpoints: \[[0-9, ]*\]" "$log" | head -1)
  echo "$name exit=$rc ${url:-} $extra  (log $log)" | tee -a "$LOG_DIR/launches.txt"
  i=$((i + 1))
done
rm -f "$WORKERS_FILE"
[ "$MODE" = launch ] && echo "Check each job's log tail until it is past model load: beaker experiment logs <id> | tail"
