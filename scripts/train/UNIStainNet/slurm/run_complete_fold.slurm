#!/bin/bash
#SBATCH --job-name=unistainnet_fold
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=12            # 12 CPUs per GPU × 2 = 24 total
#SBATCH --mem=200GB
#SBATCH --gres=gpu:2
#SBATCH --time=23:59:59
#SBATCH --output=logs/unistainnet_%j.out
#SBATCH --error=logs/unistainnet_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
# #SBATCH --mail-user=your.email@example.com

# ============================================================================
# UNIStainNet — 4-fold training (patches_v4 pipeline)
#
# Submit one job per fold:
#   for F in 0 1 2 3; do
#     sbatch --export=ALL,FOLD=$F,CONFIG=yaml_configs/unistainnet/final_variant.yaml \
#       scripts/train/UNIStainNet/slurm/run_complete_fold.slurm
#   done
#
# Required env vars (pass via --export or set in .env):
#   FOLD   : fold index, 0-3 (required)
#   CONFIG : path to YAML config (default: yaml_configs/unistainnet/final_variant.yaml)
#
# Optional env vars:
#   WANDB_GROUP : wandb group name (default: derived from config filename)
# ============================================================================

echo "Starting UNIStainNet fold=${FOLD} — Job ID: $SLURM_JOB_ID on $(hostname)"

# Fail fast on any error
set -euo pipefail

# --------------------------------------------------------------------------
# Validate required inputs
# --------------------------------------------------------------------------
if [ -z "${FOLD:-}" ]; then
    echo "FOLD is not set. Submit with: sbatch --export=ALL,FOLD=0,... <script>"
    exit 1
fi

CONFIG="${CONFIG:-yaml_configs/unistainnet/final_variant.yaml}"
if [ ! -f "$CONFIG" ]; then
    echo "Config not found: $CONFIG"
    echo "   Available configs:"
    ls -1 yaml_configs/unistainnet/*.yaml 2>/dev/null | sed 's/^/     /'
    exit 1
fi

# The output/error paths in the #SBATCH header are resolved by Slurm BEFORE
# this script runs: if logs/ is missing the job is killed with no log at all.
mkdir -p logs

# --------------------------------------------------------------------------
# 1. ENVIRONMENT SETUP
# --------------------------------------------------------------------------
module purge
module load openmpi/5.0.7_gcc12

source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"

if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a
    source "$SLURM_SUBMIT_DIR/.env"
    set +a
fi

# --------------------------------------------------------------------------
# 2. DATA SETUP (smart cache on SCRATCH_FLASH)
#
# patches_v4 dataset layout:
#   $PATCHES_ROOT/
#     HE/<pair_id>/<patch_name>.png
#     IHC/<pair_id>/<patch_name>.png
#     <pair_id>_stats.csv
#
# The dataset is NOT extracted from a tar — it already lives on SCRATCH_FLASH
# as produced by extract_patches.py (slurm_extract.slurm).
# --------------------------------------------------------------------------
SHARED_SCRATCH="$SCRATCH_FLASH/$USER/dataset/processed"
LOCAL_DATASET="$SHARED_SCRATCH/patches_v4"

echo "Checking for patches_v4 dataset..."
if [ ! -d "$LOCAL_DATASET" ]; then
    # Fallback: try the group's shared area
    LOCAL_DATASET="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
fi
if [ ! -d "$LOCAL_DATASET" ]; then
    echo "patches_v4 not found. Expected at one of:"
    echo "     $SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
    echo "     $SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
    exit 1
fi
echo "Dataset: $LOCAL_DATASET"

# --------------------------------------------------------------------------
# 3. CHECKPOINT DIRECTORY
#
# Structure: $HOME/checkpoints/unistainnet/<run_name>/fold_<N>/
# Lightning's ModelCheckpoint(save_last=True) writes last.ckpt here.
# --------------------------------------------------------------------------
# Derive a run tag from the config filename (e.g. paper_uncond_disc_dab_fix.yaml → paper_uncond_disc_dab_fix)
RUN_TAG=$(basename "$CONFIG" .yaml)
NETWORK_CHECKPOINTS="$HOME/checkpoints/unistainnet/${RUN_TAG}/fold_${FOLD}"
mkdir -p "$NETWORK_CHECKPOINTS"

# --------------------------------------------------------------------------
# 4. AUTOMATIC RESUME
# --------------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR"

RESUME_ARG=""
if [ -f "$NETWORK_CHECKPOINTS/last.ckpt" ]; then
    echo "Found last.ckpt — automatic resume enabled for fold ${FOLD}."
    RESUME_ARG="--resume_from $NETWORK_CHECKPOINTS/last.ckpt"
fi

# --------------------------------------------------------------------------
# 5. TRAINING
#
# srun is required by Lightning's SLURMEnvironment for DDP rank assignment.
# One task per GPU (ntasks-per-node=2) → ranks 0 and 1.
# --------------------------------------------------------------------------
echo "Launching UNIStainNet training (fold=${FOLD}, config=${CONFIG})..."

srun --cpu-bind=none python scripts/train/UNIStainNet/train.py \
    --config         "$CONFIG" \
    --fold           "$FOLD" \
    --splits_dir     "yaml_configs/splits" \
    --devices        "$SLURM_NTASKS_PER_NODE" \
    --dataset_root   "$LOCAL_DATASET" \
    --checkpoint_dir "$NETWORK_CHECKPOINTS" \
    --num_workers    10 \
    $RESUME_ARG

echo "UNIStainNet fold=${FOLD} finished successfully."
echo "   Checkpoints: $NETWORK_CHECKPOINTS"
echo ""
echo "To run inference + eval on all folds once training is done:"
echo "   sbatch --export=ALL,RUN_TAG=${RUN_TAG} \\"
echo "     scripts/train/UNIStainNet/slurm/01_patch_infer_eval.slurm"

