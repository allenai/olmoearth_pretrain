#!/bin/bash
# Full-length validation of the sped-up v1.3 RC recipe, eager and compiled.
#
# Both runs train scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py for the full
# production schedule (300 epochs, 667,200 steps) with the same seeds as the reference
# run rpjc5up2 (W&B 20260921_perceiver_shapes, 119.9 h wall clock), plus every speedup:
# NVMe cache, shared batch shapes, grouped patch-disc loss, cast-once bf16 weights,
# reserved CPU cores. The compiled run also sets compile_model=true.
#
# Compare final evals and loss curves against rpjc5up2 (and each other): this run
# confirms shared batch shapes and, for the compiled arm, torch.compile, over a full
# training run. Wall clock is the measured end-to-end speedup.
#
#   PYTHONPATH=$PWD bash scripts/official/v1_3/launch_full_validation.sh
set -euo pipefail

SCRIPT="scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py"
CLUSTER="ai2/jupiter"
PROJECT="${FULL_WANDB_PROJECT:-josiahs_v1_3_full_validation}"
PREFIX="${FULL_RUN_PREFIX:-v13_speedup_full}"
PYTHON="${PYTHON:-python}"

COMMON=(
    --launch.num_gpus=8
    "--launch.clusters=[$CLUSTER]"
    --launch.follow=false
    "--trainer.callbacks.wandb.project=$PROJECT"
    --dataset.cache_dir=/tmp/olmoearth_h5_cache
    --data_loader.shared_batch_shapes=true
)

"$PYTHON" "$SCRIPT" launch "${PREFIX}_eager" "$CLUSTER" "${COMMON[@]}"
"$PYTHON" "$SCRIPT" launch "${PREFIX}_compile" "$CLUSTER" "${COMMON[@]}" \
    --train_module.compile_model=true
