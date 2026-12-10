#!/bin/bash -l
#SBATCH --job-name=hist_patch
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=23:59:59
#SBATCH --output=logs/patch_infer_%j.out
#SBATCH --error=logs/patch_infer_%j.err

echo "🚀 Starting HistDiST Patch Inference & Eval (A40) — Job ID: $SLURM_JOB_ID on $(hostname)"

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

cd $SLURM_SUBMIT_DIR
mkdir -p logs

# ==========================================
# 2. PATHS & PARAMS
# ==========================================
CHECKPOINT_ROOT="$SCRATCH_FLASH/$USER/checkpoints/histdist_finetune_stained"
DATASET_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
OUTPUT_ROOT="$SCRATCH_FLASH/$USER/eval_results/histdist_finetune_patches"

MODEL_NAME="histdist"

# ==========================================
# 3. RUN INFERENCE & EVAL FOR EACH FOLD
# ==========================================
for FOLD in {0..4}; do
    FOLD_NAME="fold_${FOLD}"
    CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${FOLD_NAME}/latest"
    FOLD_CONFIG="yaml_configs/splits/${FOLD_NAME}.yaml"
    FOLD_OUT="${OUTPUT_ROOT}/${FOLD_NAME}"
    
    echo "=========================================================="
    echo "🔍 Processing ${FOLD_NAME}"
    echo "=========================================================="
    
    if [ ! -d "$CHECKPOINT_DIR" ]; then
        echo "⚠️  Checkpoint not found: $CHECKPOINT_DIR ... Skipping!"
        continue
    fi
    
    if [ -f "$FOLD_OUT/metrics/evaluation_config.json" ]; then
        echo "⏭️  Metrics already exist for ${FOLD_NAME} ($FOLD_OUT/metrics). Skipping!"
        continue
    fi
    
    # Run Inference
    echo "🏃 Running 01_run_inference.py for ${FOLD_NAME}..."
    python scripts/eval/01_run_inference.py \
        --model $MODEL_NAME \
        --checkpoint "$CHECKPOINT_DIR" \
        --dataset_root "$DATASET_ROOT" \
        --fold_config "$FOLD_CONFIG" \
        --split "test" \
        --output_dir "$FOLD_OUT" \
        --batch_size 32
        
    # Run Evaluation
    echo "📊 Running 02_full_eval.py for ${FOLD_NAME}..."
    python scripts/eval/02_full_eval.py \
        --pred_root "$FOLD_OUT"
done

echo "✅ All folds completed."
