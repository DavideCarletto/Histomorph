#!/bin/bash -l
#SBATCH --job-name=hist_wsi
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=23:59:59
#SBATCH --output=logs/wsi_infer_%j.out
#SBATCH --error=logs/wsi_infer_%j.err

echo "🚀 Starting HistDiST WSI Inference (A40) — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"
if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a; source "$SLURM_SUBMIT_DIR/.env"; set +a
fi

cd $SLURM_SUBMIT_DIR
mkdir -p logs

CHECKPOINT_ROOT="$SCRATCH_FLASH/$USER/checkpoints/histdist_finetune_stained"
WSI_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered"
OUTPUT_ROOT="$SCRATCH_FLASH/$USER/eval_results/histdist_finetune_wsi"

MODEL_NAME="histdist"

for FOLD in {0..4}; do
    FOLD_NAME="fold_${FOLD}"
    CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${FOLD_NAME}/latest"
    FOLD_CONFIG="yaml_configs/splits/${FOLD_NAME}.yaml"
    FOLD_OUT="${OUTPUT_ROOT}/${FOLD_NAME}"
    
    echo "=========================================================="
    echo "🔍 Processing WSI for ${FOLD_NAME}"
    echo "=========================================================="
    
    if [ ! -d "$CHECKPOINT_DIR" ]; then
        echo "⚠️  Checkpoint not found: $CHECKPOINT_DIR ... Skipping!"
        continue
    fi
    
    echo "🏃 Running 03_run_wsi_inference.py for ${FOLD_NAME}..."
    python scripts/eval/03_run_wsi_inference.py \
        --model $MODEL_NAME \
        --checkpoint "$CHECKPOINT_DIR" \
        --wsi_dir "$WSI_ROOT" \
        --fold_config "$FOLD_CONFIG" \
        --split "test" \
        --output_dir "$FOLD_OUT" \
        --batch_size 32 \
        --tile_size 512 \
        --stride 512 \
        --backend "tifffile"
done

echo "✅ All folds completed."
