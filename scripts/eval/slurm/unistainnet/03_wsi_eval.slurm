#!/bin/bash -l
#SBATCH --job-name=unistainnet_wsi_eval
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120GB
#SBATCH --time=12:00:00
#SBATCH --output=logs/unistainnet_wsi_eval_%j.out
#SBATCH --error=logs/unistainnet_wsi_eval_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
# #SBATCH --mail-user=your.email@example.com

# ============================================================================
# UNIStainNet — Stage 2b: nodule extraction + WSI-level clinical metrics.
#
# Consumes the OME-TIFFs written by 02_wsi_infer.slurm and produces, per fold:
#   <case>/<case>_pred_IHC_overlay.png   bounding-box overlays of detected nodules
#   pred_nodules.yaml                    detected nodules
#   nodule_extraction_config.json        extraction provenance
#   mpp_audit.csv                        microns-per-pixel audit
#   metrics/                             Nodule 1, Nodule 2, B2 ratio vs ground truth
#
# Runs on CPU (no GPU needed). Usage:
#   sbatch --export=ALL,RUN_TAG=run_report \
#     scripts/eval/slurm/unistainnet/03_wsi_eval.slurm
#
# Extraction thresholds mirror mccl/03_wsi_eval.slurm so numbers stay comparable
# across baselines. Override per-architecture via the DAB_* env vars below.
# ============================================================================

echo "Starting UNIStainNet WSI Evaluation — Job ID: $SLURM_JOB_ID on $(hostname)"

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

python -c "import openslide, pingouin, zarr; print('WSI eval deps:', 'openslide', openslide.__version__, '| pingouin', pingouin.__version__, '| zarr', zarr.__version__)"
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
# PATHS & EXTRACTION PARAMS
# ==========================================
RUN_TAG="${RUN_TAG:-run_report}"
WSI_ROOT="${UNISTAINNET_WSI_EVAL_ROOT:-$SCRATCH_FLASH/$USER/eval_results/unistainnet_wsi/${RUN_TAG}}"
GT_YAML="${UNISTAINNET_GT_NODULES_YAML:-$SLURM_SUBMIT_DIR/additional_data/gt_nodules.yaml}"

WORKING_LEVEL="${DAB_WORKING_LEVEL:-2}"
MIN_BLOB_AREA_UM2="${DAB_MIN_BLOB_AREA_UM2:-50000}"
MIN_MEAN_DAB="${DAB_MIN_MEAN_DAB:-0.02}"
DAB_THRESHOLD="${DAB_THRESHOLD:-0.015}"
MORPH_DISK_RADIUS="${DAB_MORPH_DISK_RADIUS:-2}"

if [ ! -d "$WSI_ROOT" ]; then
    echo "WSI prediction root not found: $WSI_ROOT"
    echo "Run 02_wsi_infer.slurm first."
    exit 1
fi
if [ ! -f "$GT_YAML" ]; then
    echo "Ground-truth nodule YAML not found: $GT_YAML"
    exit 1
fi

echo "Run tag      : $RUN_TAG"
echo "Predictions  : $WSI_ROOT"
echo "Ground truth : $GT_YAML"
echo "DAB threshold: $DAB_THRESHOLD (min_mean_dab=$MIN_MEAN_DAB, level=$WORKING_LEVEL)"

# ==========================================
# NODULE EXTRACTION + EVAL PER FOLD
# ==========================================
for FOLD in {0..3}; do
    FOLD_NAME="fold_${FOLD}"
    FOLD_OUT="${WSI_ROOT}/${FOLD_NAME}"
    PRED_YAML="$FOLD_OUT/pred_nodules.yaml"
    EXTRACTION_CONFIG="$FOLD_OUT/nodule_extraction_config.json"
    MPP_AUDIT_CSV="$FOLD_OUT/mpp_audit.csv"

    echo "=========================================================="
    echo "Evaluating WSI for ${FOLD_NAME}"
    echo "=========================================================="

    if [ ! -d "$FOLD_OUT" ]; then
        echo "Prediction output not found: $FOLD_OUT ... Skipping!"
        continue
    fi
    if [ ! -f "$FOLD_OUT/WSI_INFERENCE_COMPLETE" ]; then
        echo "WSI inference marker missing for ${FOLD_NAME}. Skipping!"
        continue
    fi

    # Invalidate cached nodule predictions if the extraction thresholds changed
    # since they were computed, so re-running with new DAB_* overrides isn't
    # silently skipped by the completion marker below.
    if [ -f "$EXTRACTION_CONFIG" ]; then
        CONFIG_MATCH=$(python -c "
import json
try:
    cfg = json.load(open('$EXTRACTION_CONFIG'))['config']
except Exception:
    print('mismatch')
else:
    current = {
        'working_level': $WORKING_LEVEL,
        'min_blob_area_um2': $MIN_BLOB_AREA_UM2,
        'min_mean_dab': $MIN_MEAN_DAB,
        'dab_threshold': $DAB_THRESHOLD,
        'morph_disk_radius': $MORPH_DISK_RADIUS,
    }
    print('match' if all(cfg.get(k) == v for k, v in current.items()) else 'mismatch')
")
        if [ "$CONFIG_MATCH" = "mismatch" ]; then
            echo "Nodule extraction config changed for ${FOLD_NAME}; invalidating cached results."
            rm -f "$PRED_YAML" "$EXTRACTION_CONFIG" "$FOLD_OUT/WSI_EVALUATION_COMPLETE"
        fi
    fi

    if [ -f "$FOLD_OUT/WSI_EVALUATION_COMPLETE" ]; then
        echo "WSI evaluation already complete for ${FOLD_NAME}. Skipping!"
        continue
    fi

    python -u scripts/eval/06_audit_wsi_mpp.py \
        "$FOLD_OUT" \
        --output_csv "$MPP_AUDIT_CSV" \
        --filename_contains _pred_IHC

    if [ -f "$PRED_YAML" ] && [ -f "$EXTRACTION_CONFIG" ]; then
        echo "Reusing existing nodule predictions: $PRED_YAML"
    else
        if [ -f "$PRED_YAML" ]; then
            echo "Existing nodule predictions have no extraction provenance; recomputing."
        fi
        python -u scripts/eval/04_run_nodule_extraction.py \
            "$FOLD_OUT" \
            --output_dir "$FOLD_OUT" \
            --working_level "$WORKING_LEVEL" \
            --min_blob_area_um2 "$MIN_BLOB_AREA_UM2" \
            --min_mean_dab "$MIN_MEAN_DAB" \
            --dab_threshold "$DAB_THRESHOLD" \
            --morph_disk_radius "$MORPH_DISK_RADIUS"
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
    echo "WSI evaluation completed for ${FOLD_NAME}: $FOLD_OUT/metrics"
done

echo "All folds completed."
echo ""
echo "Overlays (bounding boxes) are at:"
echo "   ${WSI_ROOT}/fold_*/<case_id>/*_overlay.png"
