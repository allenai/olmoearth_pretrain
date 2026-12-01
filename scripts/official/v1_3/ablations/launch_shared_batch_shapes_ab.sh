#!/bin/bash
# A/B: does sharing the batch shape across data-parallel ranks change training?
#
# --data_loader.shared_batch_shapes=true makes every rank draw the same
# (patch_size, hw, t) for a global batch, which removes the cross-rank load
# imbalance at the gradient all-reduce (v1.3 profile: median step 0.517 s ->
# 0.305 s, wall 0.504 -> 0.422 s/step). It does not change any single forward or
# backward pass, but it changes what goes into each gradient step: today each
# 512-sample step mixes 8 independently drawn shapes (one per rank); with the
# flag every step is a single shape. Each shape's overall frequency is unchanged
# (rank 0 draws exactly the same shape sequence in both arms).
#
# Arms (all on the v1.3 release recipe, scripts/official/v1_3/base.py):
#   off_s0  baseline: flag off, default seeds
#   on_s0   flag on,  default seeds          <- the change under test
#   off_s1  flag off, different init + data seeds: the run-to-run noise floor
# Pass criterion: |on_s0 - off_s0| stays within the |off_s1 - off_s0| envelope for
# training loss at matched steps (and for downstream evals on the step-30000
# checkpoints, if run).
#
# Each run stops at step 30001 via trainer.hard_stop while max_duration stays at
# 300 epochs, so the warmup + cosine LR schedule is exactly the production one
# (only truncated). 30k steps covers warmup (8k) and the early phase changes
# (~2.5-3k), where the July compile experiments saw quality gaps open.
# Permanent checkpoints land every 5000 steps; v1.3's in-loop evals (every 80k
# steps) never fire, so run downstream evals on the step-30000 checkpoints
# separately if wanted.
#
# Cost: 3 runs x 8 GPUs x ~3.5-4.5 h (30k steps at ~0.42-0.5 s/step).
#
# Run from a clean, pushed checkout of a branch that has shared_batch_shapes
# (josiah/v1_3-speedups), with that checkout first on PYTHONPATH:
#   PYTHONPATH=$PWD bash scripts/official/v1_3/ablations/launch_shared_batch_shapes_ab.sh
set -euo pipefail

SCRIPT="scripts/official/v1_3/base.py"
CLUSTER="ai2/jupiter"
PROJECT="${AB_WANDB_PROJECT:-josiahs_v1_3_shared_shapes_ab}"
PREFIX="${AB_RUN_PREFIX:-v13_shared_shapes_ab}"
# Deliberately not a multiple of the checkpoint intervals (250 / 5000): when the
# last step also lands on a checkpoint step, olmo-core saves it asynchronously
# and the shutdown races with the save (ranks disagree on the final metrics
# reduction and the job hangs after training). The step-30000 checkpoint is
# still written; the final step 30001 is then saved synchronously.
STEPS="${AB_STEPS:-30001}"

COMMON=(
    --launch.num_gpus=8
    "--launch.clusters=[$CLUSTER]"
    --launch.follow=false
    "--trainer.hard_stop={\"unit\":\"steps\",\"value\":$STEPS}"
    "--trainer.callbacks.wandb.project=$PROJECT"
)
# Noise-floor arm: change both the model init and the data order/shape draws.
SEED_CHANGE=(--init_seed=7 --data_loader.seed=4622)

python "$SCRIPT" launch "${PREFIX}_off_s0" "$CLUSTER" "${COMMON[@]}"
python "$SCRIPT" launch "${PREFIX}_on_s0" "$CLUSTER" "${COMMON[@]}" \
    --data_loader.shared_batch_shapes=true
python "$SCRIPT" launch "${PREFIX}_off_s1" "$CLUSTER" "${COMMON[@]}" "${SEED_CHANGE[@]}"
