#!/bin/bash
# Full-length validation of the sped-up v1.3 RC recipe.
#
# Trains scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py for the full production
# schedule (300 epochs, 667,200 steps) with the seeds of the reference run rpjc5up2
# (W&B 20260921_perceiver_shapes, 119.9 h wall clock). The recipe itself turns on the
# grouped patch-disc loss, cast-once bf16 weights, reserved CPU cores, and per-block plus
# whole-forward torch.compile; this launcher adds the NVMe dataset cache and shared batch
# shapes.
#
# Compare final evals and loss curves against rpjc5up2 within seed noise, not step for
# step: shared batch shapes change which shapes each rank draws, and compile changes
# rounding. Wall clock is the measured end-to-end speedup. An earlier pair of runs
# (v13_speedup_full_eager and v13_speedup_full_compile, per-block compile only) took
# 60.7 h compiled.
#
# The run name decides the checkpoint folder, so a new run needs a new FULL_RUN_NAME:
# reusing one resumes that run.
#
#   PYTHONPATH=$PWD bash scripts/official/v1_3/launch_full_validation.sh
set -euo pipefail

SCRIPT="scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py"
CLUSTER="ai2/jupiter"
PROJECT="${FULL_WANDB_PROJECT:-josiahs_v1_3_full_validation}"
NAME="${FULL_RUN_NAME:-v13_speedup_full_whole_compile}"
PYTHON="${PYTHON:-python}"

"$PYTHON" "$SCRIPT" launch "$NAME" "$CLUSTER" \
    --launch.num_gpus=8 \
    "--launch.clusters=[$CLUSTER]" \
    --launch.follow=false \
    "--trainer.callbacks.wandb.project=$PROJECT" \
    --dataset.cache_dir=/tmp/olmoearth_h5_cache \
    --data_loader.shared_batch_shapes=true
