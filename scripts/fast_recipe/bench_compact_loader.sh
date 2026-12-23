#!/usr/bin/env bash
# Loader throughput sweep: H5 read_crop_only vs the compact crop set (cold from Weka,
# and a 200k-row prefix held in the page cache), at 8/16/22 workers, v1.3 sampler with
# crops <= 32 px. Run from the repository root. Results append to $OUT.
set -uo pipefail
COMPACT=${COMPACT:-/weka/dfive-default/josiah/fast_recipe/datasets/fr_c32}
OUT=${OUT:-$COMPACT/bench/loader.jsonl}
WORK=${WORK:?set WORK to a scratch directory}
BATCH=${BATCH:-128}
SECONDS_MEASURE=${SECONDS_MEASURE:-60}
PY=${PY:-python}
common=(--batch "$BATCH" --seconds "$SECONDS_MEASURE" --work-dir "$WORK" --out "$OUT")
for w in 8 16 22; do
  $PY scripts/fast_recipe/bench_compact_loader.py --reader h5 --workers "$w" "${common[@]}" \
    --note "h5 read_crop_only from Weka"
  $PY scripts/fast_recipe/bench_compact_loader.py --reader compact --compact "$COMPACT" \
    --workers "$w" --evict "${common[@]}" --note "compact, cold from Weka"
  $PY scripts/fast_recipe/bench_compact_loader.py --reader compact --compact "$COMPACT" \
    --workers "$w" --compact-num-samples 200000 --prewarm "${common[@]}" \
    --note "compact 200k-row prefix in page cache"
done
# Cold reads with 4 threads per worker reading a sample's modalities concurrently.
for w in 8 16 22; do
  $PY scripts/fast_recipe/bench_compact_loader.py --reader compact --compact "$COMPACT" \
    --workers "$w" --evict --read-threads 4 "${common[@]}" \
    --note "compact, cold from Weka, 4 read threads per worker"
done
