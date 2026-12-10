#!/bin/bash -l
#SBATCH --job-name=hist_wsi_eval
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120GB
#SBATCH --time=12:00:00
#SBATCH --output=logs/wsi_eval_%j.out
#SBATCH --error=logs/wsi_eval_%j.err

echo "📊 Starting HistDiST WSI Evaluation (CPU) — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"
if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a; source "$SLURM_SUBMIT_DIR/.env"; set +a
fi

cd $SLURM_SUBMIT_DIR
mkdir -p logs

WSI_PRED_ROOTS=(
    "$SCRATCH_FLASH/$USER/eval_results/histdist_finetune_wsi"
    "$SCRATCH_FLASH/$USER/eval_results/histdist_phase3_wsi"
)
GT_YAML="additional_data/gt_nodules.yaml"

for WSI_PRED_ROOT in "${WSI_PRED_ROOTS[@]}"; do
    echo "=========================================================="
    echo "📂 Evaluating predictions in: $WSI_PRED_ROOT"
    echo "=========================================================="

    for FOLD in {0..4}; do
        FOLD_NAME="fold_${FOLD}"
        FOLD_OUT="${WSI_PRED_ROOT}/${FOLD_NAME}"
        
        echo "----------------------------------------------------------"
        echo "🔍 Evaluating WSI for ${FOLD_NAME}"
        echo "----------------------------------------------------------"
        
        if [ ! -d "$FOLD_OUT" ]; then
            echo "⚠️  Prediction output not found: $FOLD_OUT ... Skipping!"
            continue
        fi
        
        echo "🦠 Running 04_run_nodule_extraction.py for ${FOLD_NAME}..."
        python scripts/eval/04_run_nodule_extraction.py "$FOLD_OUT"
        
        PRED_YAML="${FOLD_OUT}/pred_nodules.yaml"
        if [ ! -f "$PRED_YAML" ]; then
            echo "⚠️  pred_nodules.yaml not generated for ${FOLD_NAME}!"
            continue
        fi
        
        echo "📊 Running 05_wsi_eval.py for ${FOLD_NAME}..."
        python scripts/eval/05_wsi_eval.py \
            --gt_yaml "$GT_YAML" \
            --pred_yaml "$PRED_YAML" \
            --output_dir "${FOLD_OUT}/metrics"
            
    done
done

echo "✅ All folds completed."
