#!/bin/bash -l
#SBATCH --job-name=unistainnet_wsi_infer
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=23:59:59
#SBATCH --output=logs/unistainnet_wsi_infer_%j.out
#SBATCH --error=logs/unistainnet_wsi_infer_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
# #SBATCH --mail-user=your.email@example.com

# ============================================================================
# UNIStainNet — Stage 2a: WSI inference (whole-slide pseudo-IHC OME-TIFFs).
#
# This is the WSI counterpart of 01_patch_infer_eval.slurm: instead of test
# patches it reconstructs the entire slide, which is what 03_wsi_eval.slurm
# then needs for nodule extraction, bounding-box overlays and the B2 ratio.
#
# Usage:
#   sbatch --export=ALL,RUN_TAG=run_report \
#     scripts/eval/slurm/unistainnet/02_wsi_infer.slurm
#
# RUN_TAG must match the training config filename, since checkpoints live at
# $HOME/checkpoints/unistainnet/<RUN_TAG>/fold_<N>/last.ckpt. Default: run_report.
# ============================================================================

echo "Starting UNIStainNet WSI Inference — Job ID: $SLURM_JOB_ID on $(hostname)"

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

python -c "import openslide, tifffile, imagecodecs, zarr; print('WSI deps:', 'openslide', openslide.__version__, '| tifffile', tifffile.__version__, '| imagecodecs', imagecodecs.__version__, '| zarr', zarr.__version__)"
# tifffile and zarr must sit in the same compatibility window: tifffile >= 2025
# refuses zarr < 3. Exercise the exact call the slide backend makes (aszarr +
# zarr.open) on a synthetic in-memory TIFF so a mismatch fails in seconds.
python - <<'PYCHECK'
import io
import numpy as np
import tifffile
import zarr

buf = io.BytesIO()
tifffile.imwrite(buf, np.zeros((64, 64, 3), np.uint8))
buf.seek(0)
with tifffile.TiffFile(buf) as tf:
    zarr.open(tf.series[0].aszarr(), mode="r")
print("tifffile+zarr ok:", tifffile.__version__, "/", zarr.__version__)
PYCHECK

# ==========================================
# PATHS
# ==========================================
RUN_TAG="${RUN_TAG:-run_report}"
CHECKPOINT_ROOT="$HOME/checkpoints/unistainnet/${RUN_TAG}"

WSI_ROOT="${UNISTAINNET_WSI_ROOT:-$SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered}"
if [ ! -d "$WSI_ROOT" ]; then
    WSI_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered"
fi
if [ ! -d "$WSI_ROOT" ]; then
    echo "Registered WSI directory not found. Tried:"
    echo "  $SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered"
    echo "  $SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered"
    exit 1
fi

OUTPUT_ROOT="${UNISTAINNET_WSI_EVAL_ROOT:-$SCRATCH_FLASH/$USER/eval_results/unistainnet_wsi/${RUN_TAG}}"
GUIDANCE_SCALE="${UNISTAINNET_GUIDANCE_SCALE:-1.0}"
FOLDS="${UNISTAINNET_WSI_FOLDS:-0 1 2 3}"

echo "Run tag       : $RUN_TAG"
echo "Checkpoints   : $CHECKPOINT_ROOT"
echo "WSI root      : $WSI_ROOT"
echo "Output        : $OUTPUT_ROOT"
echo "Guidance scale: $GUIDANCE_SCALE"
echo "Folds         : $FOLDS"

# ==========================================
# WSI INFERENCE PER FOLD
# ==========================================
for FOLD in $FOLDS; do
    FOLD_NAME="fold_${FOLD}"
    CHECKPOINT_PATH="${CHECKPOINT_ROOT}/${FOLD_NAME}/last.ckpt"
    FOLD_CONFIG="yaml_configs/splits/${FOLD_NAME}.yaml"
    FOLD_OUT="${OUTPUT_ROOT}/${FOLD_NAME}"

    echo "=========================================================="
    echo "Processing WSI for ${FOLD_NAME}"
    echo "=========================================================="

    if [ ! -f "$CHECKPOINT_PATH" ]; then
        echo "Checkpoint not found: $CHECKPOINT_PATH ... Skipping!"
        continue
    fi

    if [ -f "$FOLD_OUT/WSI_INFERENCE_COMPLETE" ]; then
        echo "WSI inference already complete for ${FOLD_NAME}. Skipping!"
        continue
    fi

    mkdir -p "$FOLD_OUT"

    python -u scripts/eval/03_run_wsi_inference.py \
        --model unistainnet \
        --checkpoint "$CHECKPOINT_PATH" \
        --wsi_dir "$WSI_ROOT" \
        --fold_config "$FOLD_CONFIG" \
        --split "test" \
        --output_dir "$FOLD_OUT" \
        --batch_size "${UNISTAINNET_WSI_BATCH_SIZE:-16}" \
        --tile_size 512 \
        --stride 512 \
        --backend tifffile \
        --guidance_scale "$GUIDANCE_SCALE"

    touch "$FOLD_OUT/WSI_INFERENCE_COMPLETE"
    echo "WSI inference completed for ${FOLD_NAME}: $FOLD_OUT"
done

echo "All folds completed."
echo ""
echo "Next step (nodule extraction, overlays, B2 ratio):"
echo "   sbatch --export=ALL,RUN_TAG=${RUN_TAG} \\"
echo "     scripts/eval/slurm/unistainnet/03_wsi_eval.slurm"
