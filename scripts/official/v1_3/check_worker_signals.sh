#!/bin/bash
# Dataloader workers under a real 2-GPU torchrun (workers in their own process group,
# killed by the kernel when their rank dies).
#  0: the dataloader unit tests on Linux, including the parent-death-signal test.
#  A: SIGTERM to torchrun mid-training, as on a Beaker preemption. No worker may die
#     before its rank does, and none may outlive the ranks.
#  B: SIGKILL one rank. Its workers must die with it, and none may be left once
#     torchrun has torn the job down.
set -u
cd "$(dirname "$0")/../../.."
PY=$PWD/.venv/bin/python
TR=$PWD/.venv/bin/torchrun

echo "== phase 0: dataloader unit tests"
$PY -m pytest -q -p no:cacheprovider -rs tests/unit/data/test_dataloader.py 2>&1 | tail -6

start_run() {  # $1: run name. Starts torchrun in the background; log in /tmp/$1.log.
  $TR --nproc-per-node=2 --no-python $PY scripts/official/v1_2/base.py train "$1" local \
    --trainer.callbacks.wandb.enabled=false --trainer.callbacks.beaker.enabled=false \
    --dataset.dataset_percentage=0.2 --data_loader.num_workers=4 \
    '--trainer.hard_stop={"unit":"steps","value":100000}' > "/tmp/$1.log" 2>&1 &
  TORCHRUN_PID=$!
}
wait_step() {  # $1: log, $2: step. Fails if torchrun exits first.
  for _ in $(seq 1 1200); do
    grep -q "\[step=$2/" "$1" && return 0
    kill -0 "$TORCHRUN_PID" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}
ranks() { ps -o pid=,args= --ppid "$TORCHRUN_PID" | grep "base.py train" | awk '{print $1}'; }
workers_of() { for r in "$@"; do ps -o pid=,args= --ppid "$r" | grep spawn_main | grep -v resource_tracker | awk '{print $1}'; done; }
alive() {  # number of the given pids that are live (not zombie) processes
  local n=0 st
  for p in "$@"; do
    st=$(awk '/^State:/{print $2}' "/proc/$p/status" 2>/dev/null)
    [ -n "$st" ] && [ "$st" != Z ] && n=$((n + 1))
  done
  echo $n
}
wait_torchrun() {  # $1: label
  local i
  for i in $(seq 1 600); do kill -0 "$TORCHRUN_PID" 2>/dev/null || break; sleep 1; done
  wait "$TORCHRUN_PID"
  echo "$1: torchrun exited with code $? after ${i}s"
}
errors() { grep -c -E "DataLoader worker \(pid|killed by signal|exited unexpectedly" "$1"; }

echo "== phase A: SIGTERM to torchrun"
start_run sigcheck_a
if wait_step /tmp/sigcheck_a.log 30; then
  R=$(ranks); W=$(workers_of $R); NW=$(echo $W | wc -w)
  echo "A: ranks $(echo $R), $NW workers"
  kill -TERM "$TORCHRUN_PID"
  sleep 3
  echo "A: workers alive 3 s after the SIGTERM: $(alive $W)/$NW"
  wait_torchrun A
  sleep 5
  echo "A: workers alive after torchrun exited: $(alive $W)/$NW"
  echo "A: worker-death errors in the log: $(errors /tmp/sigcheck_a.log)"
else
  echo "A: training never reached step 30"
fi
grep -E "Traceback|Error|SIGTERM|anceled|ancelled" /tmp/sigcheck_a.log | grep -v -i warn | tail -8

echo "== phase B: SIGKILL one rank"
start_run sigcheck_b
if wait_step /tmp/sigcheck_b.log 30; then
  R=$(ranks); R0=$(echo $R | awk '{print $1}')
  W0=$(workers_of $R0); WALL=$(workers_of $R); N0=$(echo $W0 | wc -w); NALL=$(echo $WALL | wc -w)
  echo "B: killing rank $R0 ($N0 workers; $NALL workers in all)"
  kill -KILL "$R0"
  for i in $(seq 1 30); do [ "$(alive $W0)" = 0 ] && break; sleep 1; done
  echo "B: the killed rank's workers alive ${i}s later: $(alive $W0)/$N0"
  wait_torchrun B
  sleep 5
  echo "B: workers alive after torchrun exited: $(alive $WALL)/$NALL"
else
  echo "B: training never reached step 30"
fi
grep -E "Traceback|Error" /tmp/sigcheck_b.log | grep -v -i warn | tail -5
echo "== processes left (spawn workers in the container):"
ps -eo pid,ppid,pgid,stat,args | grep spawn_main | grep -v grep | head
echo "== done"
