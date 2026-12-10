#!/bin/bash
#SBATCH --job-name=histdist_a40
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48            # 12 CPUs per GPU x 4
#SBATCH --mem=480GB
#SBATCH --gres=gpu:4
#SBATCH --time=23:59:59
#SBATCH --output=logs/histdist_%j.out
#SBATCH --error=logs/histdist_%j.err

# ==========================================
# 0. ARGUMENT PARSING (Fold index/name)
#    Usage: sbatch train_histdist.slurm <fold_index_or_name> [extra_overrides...]
#    Example: sbatch train_histdist.slurm 0
#    Example: sbatch train_histdist.slurm 2 batch_size=32 lr=3e-4
# ==========================================
FOLD=${1:-0}
if [[ "$FOLD" == fold_* ]]; then
    FOLD_NAME="$FOLD"
else
    FOLD_NAME="fold_${FOLD}"
fi

echo "🚀 Starting HistDiST (4x A40) — Fold: $FOLD_NAME — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

# ==========================================
# 1. ENVIRONMENT SETUP
# ==========================================
source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"

if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a
    source "$SLURM_SUBMIT_DIR/.env"
    set +a
fi

# ==========================================
# 2. DATA & CHECKPOINT PATHS (SCRATCH_FLASH)
# ==========================================
DATASET_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
PHIKON_CACHE="$SCRATCH_FLASH/$USER/dataset/processed/phikon_cache"
CHECKPOINT_DIR="$SCRATCH_FLASH/$USER/checkpoints/histdist_checkpoints"

echo "📂 Dataset Root:  $DATASET_ROOT"
echo "📂 Phikon Cache:  $PHIKON_CACHE"
echo "💾 Checkpoints:   $CHECKPOINT_DIR"

cd $SLURM_SUBMIT_DIR
mkdir -p logs "$CHECKPOINT_DIR"

# Automatic resume check for the current fold
RESUME_ARG=""
if [ -d "$CHECKPOINT_DIR/$FOLD_NAME/latest" ]; then
    echo "🔄 Found '$FOLD_NAME/latest' checkpoint. Automatic resume enabled!"
    RESUME_ARG="resume_from_checkpoint=$CHECKPOINT_DIR/$FOLD_NAME/latest"
fi

# ==========================================
# 3. LAUNCH TRAINING
# ==========================================
echo "🔥 Launching Accelerate (4 GPUs) for $FOLD_NAME..."
accelerate launch --config_file yaml_configs/accelerate_a40.yaml \
    scripts/train/histdist/train_histdist_complete.py \
    --config yaml_configs/histdist/histdist_experiment.yaml \
    run_name="HistDiST_A40" \
    dataset_root="$DATASET_ROOT" \
    phikon_cache_dir="$PHIKON_CACHE" \
    checkpoint_dir="$CHECKPOINT_DIR" \
    fold="$FOLD" \
    dab_high_threshold=0.02 \
    $RESUME_ARG \
    "${@:2}"

echo "✅ Training completed successfully."
