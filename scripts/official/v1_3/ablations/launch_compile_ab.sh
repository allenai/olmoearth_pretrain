#!/bin/bash
# A/B: does torch.compile change training on the v1.3 RC recipe?
#
# Compile was turned off after the July 2026 A/B (2026_07_09_compile_fused_ab), where
# every compiled arm trained ~7% worse. Those runs predate PR #600 (Jul 23): compiled
# attention silently skipped RoPE. On current code compiled gradients match eager to
# bf16 rounding (0.4-0.9% relative L2 vs <=0.02% eager vs eager, drop-path off) and
# the step is ~11% faster (same-run test). Compile is not bit-identical, so this checks
# training quality.
#
# Arms (all on scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py, the recipe for the
# full run: NVMe cache, shared batch shapes, cast-once, reserved CPU cores):
#   eager_s0    compile off, default seeds
#   compile_s0  compile on,  default seeds        <- the change under test
#   eager_s1    compile off, different init + data seeds: the run-to-run noise floor
# Pass criterion: |compile_s0 - eager_s0| stays within the |eager_s1 - eager_s0|
# envelope for training loss at matched steps and for downstream evals on the
# step-15000 / step-30000 checkpoints.
#
# Each run stops at step 30001 via trainer.hard_stop while max_duration stays at the
# production value, so the warmup + cosine LR schedule is the production one
# (truncated). 30k steps covers warmup and the early phase change (~3k) where the July
# compiled arms diverged. The RC recipe's in-loop evals (every 80k steps) never fire.
# 30001 (not a checkpoint multiple) is kept from the shared-shapes A/B; the checkpoint
# shutdown race is also fixed by OlmoEarthCheckpointerCallback.
#
# Cost: 3 runs x 8 GPUs x ~2.5-3.5 h (30k steps at ~0.25-0.35 s/step, plus the first
# epoch filling the NVMe cache).
#
# Run from a clean, pushed checkout of josiah/v1_3-speedups, with it first on PYTHONPATH:
#   PYTHONPATH=$PWD bash scripts/official/v1_3/ablations/launch_compile_ab.sh
set -euo pipefail

SCRIPT="scripts/official/v1_3/rc_ld1_pixtgt_offset_pix512.py"
CLUSTER="ai2/jupiter"
PROJECT="${AB_WANDB_PROJECT:-josiahs_v1_3_compile_ab}"
PREFIX="${AB_RUN_PREFIX:-v13_compile_ab}"
STEPS="${AB_STEPS:-30001}"
PYTHON="${PYTHON:-python}"

COMMON=(
    --launch.num_gpus=8
    "--launch.clusters=[$CLUSTER]"
    --launch.follow=false
    "--trainer.hard_stop={\"unit\":\"steps\",\"value\":$STEPS}"
    "--trainer.callbacks.wandb.project=$PROJECT"
    --dataset.cache_dir=/tmp/olmoearth_h5_cache
    --data_loader.shared_batch_shapes=true
)
# Noise-floor arm: change both the model init and the data order/shape draws.
SEED_CHANGE=(--init_seed=7 --data_loader.seed=4622)

"$PYTHON" "$SCRIPT" launch "${PREFIX}_eager_s0" "$CLUSTER" "${COMMON[@]}"
"$PYTHON" "$SCRIPT" launch "${PREFIX}_compile_s0" "$CLUSTER" "${COMMON[@]}" \
    --train_module.compile_model=true
"$PYTHON" "$SCRIPT" launch "${PREFIX}_eager_s1" "$CLUSTER" "${COMMON[@]}" "${SEED_CHANGE[@]}"
