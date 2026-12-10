#!/bin/bash
# Compile cost of the whole-forward compile (compile_model_forward) on the RC recipe,
# cold and from a persistent compile cache.
#
# Both runs are the plain RC recipe for 1,601 steps with compile_model and
# compile_model_forward on, and TORCHINDUCTOR_CACHE_DIR on Weka. The cache holds the
# Inductor-compiled graphs and Triton kernels; Dynamo and AOTAutograd still trace every
# graph on a restart (torch 2.9 cannot store AOTAutograd entries for the large graphs).
# The train module compiles every batch variant before step 1
# (LatentMIMTrainModule.pre_train).
#
#   PHASE=cold  empty cache dir: compiles everything; fills the cache.
#   PHASE=warm  same cache dir, new run name (no checkpoint to load), launched after
#               the cold run has passed step 1; ideally on another node
#               (HOSTNAME_PIN=<host>).
#
# Compare (scratch startup_report.py on each experiment's log): time from job start to
# step 1, rank-0 recompiles and >30 s stalls after step 1, and W&B ms/step against
# 01M9DSBT9ZX4DN7HTDNN9KFYYQ (no warmup, no cache: 25 min to step 1, 5 stalls of
# 8-15 min, 144.9 ms/step).
#
#   PHASE=cold PYTHONPATH=$PWD bash scripts/official/v1_3/launch_compile_cache_test.sh
#   PHASE=warm PYTHONPATH=$PWD bash scripts/official/v1_3/launch_compile_cache_test.sh
set -euo pipefail

SCRIPT="scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py"
CLUSTER="ai2/jupiter"
TAG="${CACHE_TAG:-compile_cache_test}"
PYTHON="${PYTHON:-python}"
PHASE="${PHASE:?set PHASE=cold or PHASE=warm}"

export TORCHINDUCTOR_CACHE_DIR="/weka/dfive-default/olmoearth_pretrain/compile_cache/$TAG"

ARGS=(
    --launch.num_gpus=8
    --launch.follow=false
    '--trainer.hard_stop={"unit":"steps","value":1601}'
    --trainer.callbacks.wandb.project=josiahs_v1_3_profile
    --dataset.cache_dir=/tmp/olmoearth_h5_cache
    --dataset.dataset_percentage=0.2
    --data_loader.shared_batch_shapes=true
    --train_module.compile_model=true
    --train_module.compile_model_forward=true
)
if [[ -n "${HOSTNAME_PIN:-}" ]]; then
    ARGS+=("--launch.clusters=[]" "--launch.hostnames=[$HOSTNAME_PIN]")
else
    ARGS+=("--launch.clusters=[$CLUSTER]")
fi

"$PYTHON" "$SCRIPT" launch "${TAG}_${PHASE}" "$CLUSTER" "${ARGS[@]}"
