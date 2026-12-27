#!/usr/bin/env bash
# Training speed test of read_crop_only on spatially chunked H5 files, on one 8-GPU node.
# Run from the repository root. Both arms run on the same node with the same seed, so
# they train on the same batches (the reader gives identical samples):
#   1. Copy every sample of the v1.3 H5 set from Weka to local disk and write a
#      16x16-chunked copy there (bench_data_supply.py prepare, all samples).
#   2. baseline: the v1.3 recipe (scripts/official/v1_3/base.py, whole-forward compile)
#      on the plain copy with the full read, STEPS steps.
#   3. crop16: the same on the 16x16 copy with --dataset.read_crop_only=true.
# Ephemeral checkpoints follow base.py (every 2,500 steps since #695). The 2026-12-18 test
# saved every 250 steps, as full runs then did, to show whether each arm's data queue drains
# between saves: pass --trainer.callbacks.checkpointer.ephemeral_save_interval=250 for that.
# W&B project josiahs_v1_3_profile.
set -uo pipefail
STEPS=${STEPS:-12000}
STAMP=${STAMP:-$(date -u +%Y%m%d)}
ROOT=${ROOT:-/tmp/speedtest}
CC=/weka/dfive-default/olmoearth_pretrain/compile_cache
SEED_CACHE=$CC/step_time_ab_20261216b_fixes
CACHE=$CC/speedtest_crop_reads_$STAMP
export WANDB_INIT_TIMEOUT=600
mkdir -p "$ROOT"

echo "=== node $(hostname) $(git rev-parse --short HEAD) $(date -u +%FT%TZ)"
nproc
free -g
df -h /tmp

echo "=== prepare $(date -u +%FT%TZ)"
python scripts/official/v1_3/bench_data_supply.py prepare --root "$ROOT" \
  --n-samples 1138828 --chunk-px 16 || exit 1
sync
df -h /tmp

# One compile cache for both arms (same model code): the baseline compiles on all
# 8 ranks, and crop16 starts from its entries.
if [ ! -d "$CACHE" ]; then cp -r "$SEED_CACHE" "$CACHE"; fi

run_arm() {
  local arm=$1 files=$2; shift 2
  local name="speedtest_crop_reads_${STAMP}_${arm}"
  echo "=== $arm start $(date -u +%FT%TZ) files=$files"
  TORCHINDUCTOR_CACHE_DIR=$CACHE torchrun --nproc-per-node=8 --no-python \
    python scripts/official/v1_3/base.py train "$name" ai2/jupiter \
    --launch.num_gpus=8 "--launch.clusters=[ai2/jupiter]" --launch.follow=false \
    --trainer.callbacks.wandb.project=josiahs_v1_3_profile \
    "--trainer.hard_stop={\"unit\":\"steps\",\"value\":$STEPS}" \
    --train_module.compile_model_forward=true \
    "--dataset.cache_dir=$ROOT/$files" "$@"
  echo "=== $arm end $(date -u +%FT%TZ) rc=$?"
}

# The baseline reads whole arrays; base.py reads only the crop by default.
run_arm baseline orig --dataset.read_crop_only=false
run_arm crop16 c16 --dataset.read_crop_only=true
echo "=== done $(date -u +%FT%TZ)"
