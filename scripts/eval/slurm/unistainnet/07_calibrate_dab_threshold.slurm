#!/bin/bash -l
#SBATCH --job-name=unistainnet_dab_calib
#SBATCH --partition=cpu_sapphire
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120GB
#SBATCH --time=06:00:00
#SBATCH --output=logs/unistainnet_dab_calib_%j.out
#SBATCH --error=logs/unistainnet_dab_calib_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
# #SBATCH --mail-user=your.email@example.com

# ============================================================================
# UNIStainNet — gold-standard DAB calibration (shared script, all baselines).
#
# Wraps scripts/eval/07_optimize_thresholds.py: sweeps a
# (dab_threshold x min_mean_dab_ratio) grid for one or both DAB extraction
# methods (hed / hsv) against the WSI predictions from 02_wsi_infer.slurm,
# scores each combo by Pearson correlation against pathologist-measured
# nodule_1 sizes in additional_data/gt_nodules.yaml, and prints coverage +
# correlation leaderboards (no single auto-picked "best" -- read the tables,
# then pass the DAB_THRESHOLD (and MIN_MEAN_DAB, if it should differ from
# the pipeline default) you chose to 03_wsi_eval.slurm).
#
# Usage:
#   sbatch --export=ALL,RUN_TAG=final_variant \
#     scripts/eval/slurm/unistainnet/07_calibrate_dab_threshold.slurm
#
#   # HED only, custom range, wider ratio sweep:
#   sbatch --export=ALL,RUN_TAG=final_variant,METHODS=hed,\
#MIN_THRESH=0.006,MAX_THRESH=0.03,STEPS=12,\
#MIN_MEAN_DAB_RATIOS=0.3,0.5,0.75,1.0,MIN_N=8 \
#     scripts/eval/slurm/unistainnet/07_calibrate_dab_threshold.slurm
# ============================================================================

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

RUN_TAG="${RUN_TAG:-run_report}"
WSI_ROOT="${UNISTAINNET_WSI_EVAL_ROOT:-$SCRATCH_FLASH/$USER/eval_results/unistainnet_wsi/${RUN_TAG}}"
GT_YAML="${UNISTAINNET_GT_NODULES_YAML:-$SLURM_SUBMIT_DIR/additional_data/gt_nodules.yaml}"
OUTPUT_DIR="${WSI_ROOT}/threshold_search${OUTPUT_SUFFIX:-}"

if [ ! -d "$WSI_ROOT" ]; then
    echo "WSI prediction root not found: $WSI_ROOT"
    echo "Run 02_wsi_infer.slurm first."
    exit 1
fi

echo "Run tag      : $RUN_TAG"
echo "Predictions  : $WSI_ROOT"
echo "Ground truth : $GT_YAML"
echo "Output       : $OUTPUT_DIR"

CMD=(python -u scripts/eval/07_optimize_thresholds.py
    --input_dir "$WSI_ROOT"
    --gt_yaml "$GT_YAML"
    --output_dir "$OUTPUT_DIR")
[ -n "${METHODS:-}" ] && CMD+=(--methods "$METHODS")
[ -n "${MIN_THRESH:-}" ] && CMD+=(--min_thresh "$MIN_THRESH")
[ -n "${MAX_THRESH:-}" ] && CMD+=(--max_thresh "$MAX_THRESH")
[ -n "${STEPS:-}" ] && CMD+=(--steps "$STEPS")
[ -n "${HSV_MIN_THRESH:-}" ] && CMD+=(--hsv_min_thresh "$HSV_MIN_THRESH")
[ -n "${HSV_MAX_THRESH:-}" ] && CMD+=(--hsv_max_thresh "$HSV_MAX_THRESH")
[ -n "${HSV_STEPS:-}" ] && CMD+=(--hsv_steps "$HSV_STEPS")
[ -n "${MIN_MEAN_DAB_RATIOS:-}" ] && CMD+=(--min_mean_dab_ratios "$MIN_MEAN_DAB_RATIOS")
[ -n "${MIN_N:-}" ] && CMD+=(--min_n "$MIN_N")
[ -n "${NO_FILTER_CONTAINED_BLOBS:-}" ] && CMD+=(--no_filter_contained_blobs)

"${CMD[@]}"

echo ""
echo "Calibration results saved under: $OUTPUT_DIR"
echo "Read the coverage + correlation leaderboards above, then pass the chosen"
echo "DAB_THRESHOLD (and MIN_MEAN_DAB if you're overriding the ratio-derived"
echo "default) to 03_wsi_eval.slurm:"
echo "  sbatch --export=ALL,RUN_TAG=${RUN_TAG},DAB_THRESHOLD=<value>,MIN_MEAN_DAB=<value> \\"
echo "    scripts/eval/slurm/unistainnet/03_wsi_eval.slurm"
