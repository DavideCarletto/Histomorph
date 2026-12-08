#!/bin/bash
#SBATCH --job-name=mccl_patch_eval
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192GB
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/mccl_patch_eval_%j.out
#SBATCH --error=logs/mccl_patch_eval_%j.err

set -euo pipefail

FOLD="${1:-${MCCL_EVAL_FOLD:-}}"
if [[ ! "$FOLD" =~ ^[0-3]$ ]]; then
    echo "Usage: sbatch $0 <fold>, where <fold> is 0, 1, 2, or 3"
    exit 2
fi
FOLD_NAME="fold_${FOLD}"

module purge
module load openmpi/5.0.7_gcc12

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$PROJECT_DIR/.venv/bin/activate"
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    source "$PROJECT_DIR/.env"
    set +a
fi
cd "$PROJECT_DIR"

EVAL_TAG="${MCCL_EVAL_TAG:-HSV_T02_patches_v4_20260827}"
CHECKPOINT_ROOT="${MCCL_EVAL_CHECKPOINT_ROOT:-$SCRATCH_FLASH/$USER/checkpoints/mccl_final/$EVAL_TAG}"
DATASET_ROOT="${MCCL_EVAL_DATASET_ROOT:-$SCRATCH_FLASH/$USER/dataset/processed/patches_v4}"
OUTPUT_ROOT="${MCCL_PATCH_EVAL_ROOT:-$SCRATCH_FLASH/$USER/eval_results/mccl_patches/$EVAL_TAG}"
CHECKPOINT_DIR="$CHECKPOINT_ROOT/$FOLD_NAME/best_checkpoint"
FOLD_CONFIG="yaml_configs/splits/$FOLD_NAME.yaml"
FOLD_OUT="$OUTPUT_ROOT/$FOLD_NAME"
ALLOW_RESUME="${MCCL_EVAL_RESUME:-0}"

for required_dir in "$DATASET_ROOT" "$CHECKPOINT_DIR"; do
    if [ ! -d "$required_dir" ]; then
        echo "Required directory not found: $required_dir"
        exit 1
    fi
done
if [ ! -f "$FOLD_CONFIG" ]; then
    echo "Fold config not found: $FOLD_CONFIG"
    exit 1
fi
if [ -d "$FOLD_OUT" ] && [ -n "$(find "$FOLD_OUT" -mindepth 1 -print -quit)" ] && [ "$ALLOW_RESUME" != "1" ]; then
    echo "Evaluation output is not empty: $FOLD_OUT"
    echo "Use a new MCCL_EVAL_TAG, or set MCCL_EVAL_RESUME=1 to resume deliberately."
    exit 1
fi

mkdir -p "$FOLD_OUT"

echo "Starting MCCL patch inference and full evaluation"
echo "Fold: $FOLD_NAME"
echo "Checkpoint: $CHECKPOINT_DIR"
echo "Dataset: $DATASET_ROOT"
echo "Output: $FOLD_OUT"
echo "HSV label rule: dab_ratio_512_tissue > 0.02"

python -u scripts/eval/01_run_inference.py \
    --model mccl \
    --checkpoint "$CHECKPOINT_DIR" \
    --dataset_root "$DATASET_ROOT" \
    --fold_config "$FOLD_CONFIG" \
    --split test \
    --output_dir "$FOLD_OUT" \
    --batch_size "${MCCL_EVAL_BATCH_SIZE:-16}" \
    --num_workers "${MCCL_EVAL_NUM_WORKERS:-8}" \
    --dab_ratio_column dab_ratio_512_tissue \
    --dab_high_threshold 0.02 \
    --coordinate_scale 0.5

python -u scripts/eval/02_full_eval.py \
    --pred_root "$FOLD_OUT" \
    --num_workers "${MCCL_REGION_WORKERS:-16}" \
    --device cuda

touch "$FOLD_OUT/EVALUATION_COMPLETE"
echo "MCCL patch evaluation completed: $FOLD_OUT"
