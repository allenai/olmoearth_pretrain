#!/usr/bin/env bash
# One-node data-supply benchmark (bench_data_supply.py), run from the repository root on
# an 8-GPU node. Copies a subset of the training samples to local disk, writes 32x32-
# and 16x16-chunked copies, checks read_crop_only against the full read on them, then
# measures supply for each reader and file layout with every read from disk ("disk")
# and with the subset in the page cache ("ram").
set -uo pipefail
ROOT=${ROOT:-/tmp/bench_data_supply}
N_SAMPLES=${N_SAMPLES:-80000}
OUT=${OUT:-/weka/dfive-default/josiah/profiles/bench_data_supply_$(date -u +%Y%m%d)}
SCRIPT=scripts/official/v1_3/bench_data_supply.py
mkdir -p "$OUT"

echo "=== node $(hostname) $(git rev-parse --short HEAD) $(date -u +%FT%TZ)"
nproc
free -g
df -h /tmp
cat /proc/mdstat 2>/dev/null
lsblk -d -o NAME,SIZE,ROTA,MODEL 2>/dev/null

echo "=== prepare $(date -u +%FT%TZ)"
python "$SCRIPT" prepare --root "$ROOT" --n-samples "$N_SAMPLES" --chunk-px 32 16 || exit 1
# Write back the new files, so evicting them from the page cache works.
sync

echo "=== check $(date -u +%FT%TZ)"
python "$SCRIPT" check --root "$ROOT" --n-samples 4096 --chunk-px 32 16 || exit 1

run() {
  echo "=== supply $* $(date -u +%FT%TZ)"
  torchrun --nproc-per-node=8 --master-port=29500 "$SCRIPT" supply --root "$ROOT" "$@"
  echo "=== rc=$? $(date -u +%FT%TZ)"
  # Workers (spawned, so their command line is spawn_main) exit a few seconds after
  # their rank; wait so runs do not overlap, and kill any left after a minute.
  for _ in $(seq 30); do
    pgrep -f "spawn_main|$SCRIPT supply" >/dev/null || break
    sleep 2
  done
  pkill -9 -f "spawn_main|$SCRIPT supply" && echo "=== killed leftover workers"
  cp "$ROOT/results.jsonl" "$OUT/"
}

for cache in disk ram; do
  run --files orig --reader full --cache "$cache"
  run --files orig --reader crop --cache "$cache"
  run --files c32 --reader crop --cache "$cache"
  run --files c16 --reader crop --cache "$cache"
done
# The baseline again, to see drift over the job.
run --files orig --reader full --cache disk

cp -r "$ROOT"/timing_* "$ROOT/results.jsonl" "$OUT/"
echo "=== done $(date -u +%FT%TZ)"
cat "$ROOT/results.jsonl"
