#!/bin/bash
#SBATCH --job-name=mccl_a40
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480GB
#SBATCH --gres=gpu:4
#SBATCH --time=23:59:59
#SBATCH --output=logs/mccl_%j.out
#SBATCH --error=logs/mccl_%j.err

# Usage:
#   sbatch scripts/train/MCCL/slurm/train_mccl.slurm 0
#   sbatch scripts/train/MCCL/slurm/train_mccl.slurm 2 epochs=60 lr=8e-5

FOLD=${1:-0}
if [[ "$FOLD" == fold_* ]]; then
    FOLD_NAME="$FOLD"
else
    FOLD_NAME="fold_${FOLD}"
fi

set -euo pipefail

echo "Starting MCCL 4xA40 training for $FOLD_NAME (job $SLURM_JOB_ID on $(hostname))"

module purge
module load openmpi/5.0.7_gcc12

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_DIR/.venv/bin/activate"

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    source "$PROJECT_DIR/.env"
    set +a
fi

DATASET_ROOT="${MCCL_DATASET_ROOT:-$SCRATCH_FLASH/$USER/dataset/processed/patches_v4}"
CHECKPOINT_DIR="${MCCL_CHECKPOINT_DIR:-$SCRATCH_FLASH/$USER/checkpoints/mccl_patches_v4}"

if [ ! -d "$DATASET_ROOT" ]; then
    echo "Dataset root not found: $DATASET_ROOT"
    exit 1
fi
mkdir -p "$CHECKPOINT_DIR" "$PROJECT_DIR/logs"
cd "$PROJECT_DIR"

# Optional offline MCCL channel cache. Leave MCCL_CHANNEL_ROOT unset to derive
# the stain channels online for MCCL's feature losses. This does not affect the
# HSV label policy, which always comes from patches_v4 stats.
CHANNEL_ARGS=()
if [ -n "${MCCL_CHANNEL_ROOT:-}" ]; then
    for channel_dir in HE_E IHC_H IHC_D; do
        if [ ! -d "$MCCL_CHANNEL_ROOT/$channel_dir" ]; then
            echo "MCCL channel directory not found: $MCCL_CHANNEL_ROOT/$channel_dir"
            exit 1
        fi
    done
    CHANNEL_ARGS+=(
        "proc_e_dir=$MCCL_CHANNEL_ROOT/HE_E"
        "proc_h_dir=$MCCL_CHANNEL_ROOT/IHC_H"
        "proc_d_dir=$MCCL_CHANNEL_ROOT/IHC_D"
    )
fi

RESUME_ARGS=()
if [ -d "$CHECKPOINT_DIR/$FOLD_NAME/latest_checkpoint" ]; then
    echo "Resuming $FOLD_NAME from latest_checkpoint"
    RESUME_ARGS+=(
        "resume_from_checkpoint=$CHECKPOINT_DIR/$FOLD_NAME/latest_checkpoint"
    )
fi

echo "Dataset: $DATASET_ROOT"
echo "HSV label policy: dab_ratio_512_tissue > 0.02 (from patches_v4 stats)"
echo "Balanced sampler: 50% stained, 20,000 samples/epoch"
echo "Augmentation: synchronized MCCL D4 on train only"
echo "Checkpoints: $CHECKPOINT_DIR/$FOLD_NAME"
echo "Launching Accelerate for $FOLD_NAME"

accelerate launch --config_file yaml_configs/accelerate_a40.yaml \
    scripts/train/MCCL/train_mccl_complete.py \
    --config yaml_configs/mccl/mccl_experiment.yaml \
    "dataset_root=$DATASET_ROOT" \
    "checkpoint_dir=$CHECKPOINT_DIR" \
    "dab_ratio_column=dab_ratio_512_tissue" \
    "dab_high_threshold=0.02" \
    "target_dab_high_fraction=0.50" \
    "balanced_num_samples=20000" \
    "augmentation=true" \
    "fold=$FOLD" \
    "${CHANNEL_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    "${@:2}"

echo "MCCL training completed for $FOLD_NAME"
