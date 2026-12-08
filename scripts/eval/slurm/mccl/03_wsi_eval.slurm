#!/bin/bash
#SBATCH --job-name=mccl_wsi_eval
#SBATCH --partition=cpu_sapphire
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120GB
#SBATCH --time=12:00:00
#SBATCH --output=logs/mccl_wsi_eval_%j.out
#SBATCH --error=logs/mccl_wsi_eval_%j.err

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

python -c "import openslide, pingouin; print('WSI evaluation dependencies:', 'openslide', openslide.__version__, '| pingouin', pingouin.__version__)"

EVAL_TAG="${MCCL_EVAL_TAG:-HSV_T02_patches_v4_20260827}"
WSI_ROOT="${MCCL_WSI_EVAL_ROOT:-$SCRATCH_FLASH/$USER/eval_results/mccl_wsi/$EVAL_TAG}"
GT_YAML="${MCCL_GT_NODULES_YAML:-$PROJECT_DIR/additional_data/gt_nodules.yaml}"
FOLD_OUT="$WSI_ROOT/$FOLD_NAME"
PRED_YAML="$FOLD_OUT/pred_nodules.yaml"
EXTRACTION_CONFIG="$FOLD_OUT/nodule_extraction_config.json"
MPP_AUDIT_CSV="$FOLD_OUT/mpp_audit.csv"

if [ ! -d "$FOLD_OUT" ]; then
    echo "WSI prediction directory not found: $FOLD_OUT"
    exit 1
fi
if [ ! -f "$FOLD_OUT/WSI_INFERENCE_COMPLETE" ]; then
    echo "WSI inference completion marker not found: $FOLD_OUT/WSI_INFERENCE_COMPLETE"
    exit 1
fi
if [ ! -f "$GT_YAML" ]; then
    echo "Ground-truth nodule YAML not found: $GT_YAML"
    exit 1
fi

echo "Starting MCCL WSI evaluation"
echo "Fold: $FOLD_NAME"
echo "Predictions: $FOLD_OUT"
echo "Ground truth: $GT_YAML"

python -u scripts/eval/06_audit_wsi_mpp.py \
    "$FOLD_OUT" \
    --output_csv "$MPP_AUDIT_CSV" \
    --filename_contains _pred_IHC

if [ -f "$PRED_YAML" ] && [ -f "$EXTRACTION_CONFIG" ]; then
    echo "Reusing existing nodule predictions: $PRED_YAML"
else
    if [ -f "$PRED_YAML" ]; then
        echo "Existing nodule predictions have no extraction/MPP provenance; recomputing them."
    fi
    python -u scripts/eval/04_run_nodule_extraction.py \
        "$FOLD_OUT" \
        --output_dir "$FOLD_OUT" \
        --working_level 2 \
        --min_blob_area_um2 50000 \
        --min_mean_dab 0.02 \
        --dab_threshold 0.015 \
        --morph_disk_radius 2
fi

if [ ! -f "$PRED_YAML" ]; then
    echo "Predicted nodule YAML was not generated: $PRED_YAML"
    exit 1
fi
if [ ! -f "$EXTRACTION_CONFIG" ]; then
    echo "Nodule extraction provenance was not generated: $EXTRACTION_CONFIG"
    exit 1
fi

python -u scripts/eval/05_wsi_eval.py \
    --gt_yaml "$GT_YAML" \
    --pred_yaml "$PRED_YAML" \
    --output_dir "$FOLD_OUT/metrics"

touch "$FOLD_OUT/WSI_EVALUATION_COMPLETE"
echo "MCCL WSI evaluation completed: $FOLD_OUT/metrics"
