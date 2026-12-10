#!/bin/bash
#SBATCH --job-name=extract_phikon
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12            # 12 CPUs per single GPU
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00               # Phikon extraction is very fast, 8 hours is plenty
#SBATCH --output=logs/extract_phikon_%j.out
#SBATCH --error=logs/extract_phikon_%j.err

echo "🚀 Starting Phikon Extraction (1x A40) — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

# Create logs directory if it does not exist
mkdir -p logs

# ==========================================
# 1. ENVIRONMENT AND TOKEN SETUP
# ==========================================
source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"

if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a
    source "$SLURM_SUBMIT_DIR/.env"
    set +a
fi

# ==========================================
# 2. DATA CONFIGURATION
# ==========================================
DATASET_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
CACHE_DIR="$SCRATCH_FLASH/$USER/dataset/processed/phikon_cache"

echo "📂 Dataset directory: $DATASET_ROOT"
echo "📂 Phikon cache directory: $CACHE_DIR"

if [ ! -d "$DATASET_ROOT" ]; then
    echo "❌ ERROR: Dataset directory not found at $DATASET_ROOT"
    exit 1
fi

mkdir -p "$CACHE_DIR"

# ==========================================
# 3. EXTRACTION
# ==========================================
echo "🔥 Launching Phikon extraction script..."
python scripts/train/histdist/extract_semantic_phikon.py \
    --dataset_root "$DATASET_ROOT" \
    --cache_dir "$CACHE_DIR" \
    --batch_size 128 \
    --num_workers 8 \
    --dtype bfloat16

echo "🎉 Phikon Extraction finished successfully. Cache saved in $CACHE_DIR"
