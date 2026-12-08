#!/bin/bash

# Submit the four complete MCCL folds with the fixed patches_v4 HSV policy.
# Usage:
#   bash scripts/train/MCCL/slurm/submit_final_training.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
TRAIN_SCRIPT="$PROJECT_DIR/scripts/train/MCCL/slurm/train_mccl.slurm"
POLICY_NAME="HSV_T02"
DAB_HIGH_THRESHOLD="0.02"
TARGET_DAB_HIGH_FRACTION="0.50"
FINAL_CHECKPOINT_DIR="${MCCL_FINAL_CHECKPOINT_DIR:-$SCRATCH_FLASH/$USER/checkpoints/mccl_final/$POLICY_NAME}"
mkdir -p "$FINAL_CHECKPOINT_DIR" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

echo "Submitting final MCCL training"
echo "Dataset: patches_v4"
echo "HSV stained threshold: $DAB_HIGH_THRESHOLD"
echo "Target stained fraction: $TARGET_DAB_HIGH_FRACTION"
echo "Epoch size: 20,000; synchronized D4 augmentation enabled"
echo "Checkpoints: $FINAL_CHECKPOINT_DIR"

job_ids=()
for fold in 0 1 2 3; do
    submission=$(sbatch --parsable \
        --export="ALL,MCCL_CHECKPOINT_DIR=$FINAL_CHECKPOINT_DIR" \
        "$TRAIN_SCRIPT" "$fold" \
        "dab_high_threshold=$DAB_HIGH_THRESHOLD" \
        "target_dab_high_fraction=$TARGET_DAB_HIGH_FRACTION" \
        "epochs=50" \
        "balanced_num_samples=20000" \
        "augmentation=true" \
        "run_name=MCCL_final_$POLICY_NAME" \
        "run_group=MCCL_final_$POLICY_NAME")
    job_id="${submission%%;*}"
    job_ids+=("$job_id")
    echo "Submitted final fold_${fold}: $job_id"
done

echo "Submitted final jobs: ${job_ids[*]}"
