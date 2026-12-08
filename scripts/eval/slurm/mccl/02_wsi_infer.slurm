#!/bin/bash
#SBATCH --job-name=mccl_wsi_infer
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/mccl_wsi_infer_%j.out
#SBATCH --error=logs/mccl_wsi_infer_%j.err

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

python -c "import imagecodecs, openslide, pyvips, tifffile, zarr; print('WSI dependencies:', 'openslide', openslide.__version__, '| zarr', zarr.__version__, '| tifffile', tifffile.__version__, '| imagecodecs', imagecodecs.__version__, '| pyvips', pyvips.__version__)"

EVAL_TAG="${MCCL_EVAL_TAG:-HSV_T02_patches_v4_20260827}"
CHECKPOINT_ROOT="${MCCL_EVAL_CHECKPOINT_ROOT:-$SCRATCH_FLASH/$USER/checkpoints/mccl_final/$EVAL_TAG}"
WSI_ROOT="${MCCL_EVAL_WSI_ROOT:-$SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered}"
OUTPUT_ROOT="${MCCL_WSI_EVAL_ROOT:-$SCRATCH_FLASH/$USER/eval_results/mccl_wsi/$EVAL_TAG}"
CHECKPOINT_DIR="$CHECKPOINT_ROOT/$FOLD_NAME/best_checkpoint"
FOLD_CONFIG="yaml_configs/splits/$FOLD_NAME.yaml"
FOLD_OUT="$OUTPUT_ROOT/$FOLD_NAME"

for required_dir in "$WSI_ROOT" "$CHECKPOINT_DIR"; do
    if [ ! -d "$required_dir" ]; then
        echo "Required directory not found: $required_dir"
        exit 1
    fi
done
if [ ! -f "$FOLD_CONFIG" ]; then
    echo "Fold config not found: $FOLD_CONFIG"
    exit 1
fi

mkdir -p "$FOLD_OUT"

echo "Starting MCCL WSI inference"
echo "Fold: $FOLD_NAME"
echo "Checkpoint: $CHECKPOINT_DIR"
echo "WSI root: $WSI_ROOT"
echo "Output: $FOLD_OUT"

python -u scripts/eval/03_run_wsi_inference.py \
    --model mccl \
    --checkpoint "$CHECKPOINT_DIR" \
    --wsi_dir "$WSI_ROOT" \
    --fold_config "$FOLD_CONFIG" \
    --split test \
    --output_dir "$FOLD_OUT" \
    --batch_size "${MCCL_WSI_BATCH_SIZE:-16}" \
    --tile_size 512 \
    --stride 512 \
    --backend tifffile

touch "$FOLD_OUT/WSI_INFERENCE_COMPLETE"
echo "MCCL WSI inference completed: $FOLD_OUT"
