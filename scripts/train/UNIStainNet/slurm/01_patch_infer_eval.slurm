#!/bin/bash -l
#SBATCH --job-name=unistainnet_patch_eval
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=23:59:59
#SBATCH --output=logs/unistainnet_patch_eval_%j.out
#SBATCH --error=logs/unistainnet_patch_eval_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
# #SBATCH --mail-user=your.email@example.com

# ============================================================================
# UNIStainNet — Patch inference + full eval, all folds (mirrors histdist's
# scripts/eval/slurm/histdist/01_patch_infer_eval.slurm one-to-one:
# same two calls, same defaults, no manual dab_method / symlink flattening).
#
# Usage:
#   sbatch --export=ALL,RUN_TAG=run_report \
#     scripts/train/UNIStainNet/slurm/01_patch_infer_eval.slurm
#
# RUN_TAG must match the config filename used for training
# (yaml_configs/unistainnet/<RUN_TAG>.yaml), since that's how
# checkpoints are laid out under $HOME/checkpoints/unistainnet/<RUN_TAG>/.
# Default: run_report.
# ============================================================================

echo "Starting UNIStainNet Patch Inference & Eval — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"

if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a
    source "$SLURM_SUBMIT_DIR/.env"
    set +a
fi

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# ==========================================
# PATHS & PARAMS
# ==========================================
RUN_TAG="${RUN_TAG:-run_report}"
CHECKPOINT_ROOT="$HOME/checkpoints/unistainnet/${RUN_TAG}"

DATASET_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
if [ ! -d "$DATASET_ROOT" ]; then
    DATASET_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
fi
if [ ! -d "$DATASET_ROOT" ]; then
    echo "patches_v4 dataset not found."
    exit 1
fi

OUTPUT_ROOT="${UNISTAINNET_PATCHES_EVAL_ROOT:-$SCRATCH_FLASH/$USER/eval_results/unistainnet_patches/${RUN_TAG}}"
GUIDANCE_SCALE="${UNISTAINNET_GUIDANCE_SCALE:-1.0}"

MODEL_NAME="unistainnet"

echo "Run tag       : $RUN_TAG"
echo "Checkpoints   : $CHECKPOINT_ROOT"
echo "Dataset       : $DATASET_ROOT"
echo "Output        : $OUTPUT_ROOT"
echo "Guidance scale: $GUIDANCE_SCALE"

# ==========================================
# RUN INFERENCE & EVAL FOR EACH FOLD
# ==========================================
for FOLD in {0..3}; do
    FOLD_NAME="fold_${FOLD}"
    CHECKPOINT_PATH="${CHECKPOINT_ROOT}/${FOLD_NAME}/last.ckpt"
    FOLD_CONFIG="yaml_configs/splits/${FOLD_NAME}.yaml"
    FOLD_OUT="${OUTPUT_ROOT}/${FOLD_NAME}"

    echo "=========================================================="
    echo "Processing ${FOLD_NAME}"
    echo "=========================================================="

    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo "Checkpoint not found: $CHECKPOINT_PATH ... Skipping!"
        continue
    fi

    if [ -f "$FOLD_OUT/metrics/evaluation_config.json" ]; then
        echo "Metrics already exist for ${FOLD_NAME} ($FOLD_OUT/metrics). Skipping!"
        continue
    fi

    echo "Running 01_run_inference.py for ${FOLD_NAME}..."
    python scripts/eval/01_run_inference.py \
        --model $MODEL_NAME \
        --checkpoint "$CHECKPOINT_PATH" \
        --dataset_root "$DATASET_ROOT" \
        --fold_config "$FOLD_CONFIG" \
        --split "test" \
        --output_dir "$FOLD_OUT" \
        --batch_size 8 \
        --num_workers 8 \
        --guidance_scale "$GUIDANCE_SCALE"

    echo "Running 02_full_eval.py for ${FOLD_NAME}..."
    python scripts/eval/02_full_eval.py \
        --pred_root "$FOLD_OUT" \
        --num_workers 8 \
        --device cuda
done

echo "All folds completed."
