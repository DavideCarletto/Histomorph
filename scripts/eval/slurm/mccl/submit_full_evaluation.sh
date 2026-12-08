#!/bin/bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
EVAL_TAG="${MCCL_EVAL_TAG:-HSV_T02_patches_v4_20260827}"
CHECKPOINT_ROOT="${MCCL_EVAL_CHECKPOINT_ROOT:-$SCRATCH_FLASH/$USER/checkpoints/mccl_final/$EVAL_TAG}"
DATASET_ROOT="${MCCL_EVAL_DATASET_ROOT:-$SCRATCH_FLASH/$USER/dataset/processed/patches_v4}"
WSI_ROOT="${MCCL_EVAL_WSI_ROOT:-$SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered}"
GT_YAML="${MCCL_GT_NODULES_YAML:-$PROJECT_DIR/additional_data/gt_nodules.yaml}"
STAGES="${MCCL_EVAL_STAGES:-all}"

case "$STAGES" in
    all|patch|wsi|wsi_metrics) ;;
    *)
        echo "Invalid MCCL_EVAL_STAGES=$STAGES (expected: all, patch, wsi, or wsi_metrics)"
        exit 2
        ;;
esac

cd "$PROJECT_DIR"
mkdir -p logs

if [ "$STAGES" != "wsi_metrics" ]; then
    for fold in 0 1 2 3; do
        checkpoint="$CHECKPOINT_ROOT/fold_${fold}/best_checkpoint"
        if [ ! -d "$checkpoint" ]; then
            echo "Best checkpoint not found: $checkpoint"
            exit 1
        fi
    done
fi
if { [ "$STAGES" = "all" ] || [ "$STAGES" = "patch" ]; } && [ ! -d "$DATASET_ROOT" ]; then
    echo "Dataset root not found: $DATASET_ROOT"
    exit 1
fi
if { [ "$STAGES" = "all" ] || [ "$STAGES" = "wsi" ]; } && [ ! -d "$WSI_ROOT" ]; then
    echo "WSI root not found: $WSI_ROOT"
    exit 1
fi
if [ "$STAGES" != "patch" ] && [ ! -f "$GT_YAML" ]; then
    echo "Ground-truth nodule YAML not found: $GT_YAML"
    exit 1
fi

COMMON_EXPORT="ALL,PROJECT_DIR=$PROJECT_DIR,MCCL_EVAL_TAG=$EVAL_TAG,MCCL_EVAL_CHECKPOINT_ROOT=$CHECKPOINT_ROOT,MCCL_EVAL_DATASET_ROOT=$DATASET_ROOT,MCCL_EVAL_WSI_ROOT=$WSI_ROOT,MCCL_GT_NODULES_YAML=$GT_YAML"

echo "Submitting MCCL evaluation stages: $STAGES"
echo "Using ordinary jobs (Legion job arrays are not required)."
printf "%-6s %-18s %-18s %-18s\n" "Fold" "Patch job" "WSI inference" "WSI evaluation"

for fold in 0 1 2 3; do
    patch_job="-"
    wsi_job="-"
    wsi_eval_job="-"

    if [ "$STAGES" = "all" ] || [ "$STAGES" = "patch" ]; then
        patch_job=$(sbatch --parsable \
            --job-name="mccl_patch_f${fold}" \
            --output="logs/mccl_patch_eval_f${fold}_%j.out" \
            --error="logs/mccl_patch_eval_f${fold}_%j.err" \
            --export="$COMMON_EXPORT" \
            scripts/eval/slurm/mccl/01_patch_infer_eval.slurm "$fold")
        patch_job="${patch_job%%;*}"
    fi

    if [ "$STAGES" = "all" ] || [ "$STAGES" = "wsi" ]; then
        wsi_job=$(sbatch --parsable \
            --job-name="mccl_wsi_f${fold}" \
            --output="logs/mccl_wsi_infer_f${fold}_%j.out" \
            --error="logs/mccl_wsi_infer_f${fold}_%j.err" \
            --export="$COMMON_EXPORT" \
            scripts/eval/slurm/mccl/02_wsi_infer.slurm "$fold")
        wsi_job="${wsi_job%%;*}"

        wsi_eval_job=$(sbatch --parsable \
            --job-name="mccl_wsi_eval_f${fold}" \
            --output="logs/mccl_wsi_eval_f${fold}_%j.out" \
            --error="logs/mccl_wsi_eval_f${fold}_%j.err" \
            --dependency="afterok:$wsi_job" \
            --export="$COMMON_EXPORT" \
            scripts/eval/slurm/mccl/03_wsi_eval.slurm "$fold")
        wsi_eval_job="${wsi_eval_job%%;*}"
    fi

    if [ "$STAGES" = "wsi_metrics" ]; then
        wsi_eval_job=$(sbatch --parsable \
            --job-name="mccl_wsi_eval_f${fold}" \
            --output="logs/mccl_wsi_eval_f${fold}_%j.out" \
            --error="logs/mccl_wsi_eval_f${fold}_%j.err" \
            --cpus-per-task=2 \
            --mem=8G \
            --time=00:30:00 \
            --export="$COMMON_EXPORT" \
            scripts/eval/slurm/mccl/03_wsi_eval.slurm "$fold")
        wsi_eval_job="${wsi_eval_job%%;*}"
    fi

    printf "fold_%-1s %-18s %-18s %-18s\n" \
        "$fold" "$patch_job" "$wsi_job" "$wsi_eval_job"
done

echo "Submitted MCCL evaluation stages: $STAGES"
echo "Each WSI evaluation waits for its matching inference job."
