#!/bin/bash -l
#SBATCH --job-name=align_nr
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12            # 12 CPUs per single GPU
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00               # 12 hours should be enough for many pairs
#SBATCH --output=logs/align_nr_%j.out
#SBATCH --error=logs/align_nr_%j.err

echo "📊 Starting Non-Rigid Alignment Refinement (GPU) — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

# Modules
module purge
module load openmpi/5.0.7_gcc12

# Environment paths
# DATA_SRC points to the directory where the rigidly aligned images were saved
DATA_SRC="$SCRATCH_FLASH/$USER/dataset/processed/aligned"
# DATA_OUT points to the directory where refined non-rigidly aligned images will be saved
DATA_OUT="$SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid"

# Navigate to the repository root
cd "$SLURM_SUBMIT_DIR"

# Activate the virtual environment
source valis_env/bin/activate

echo "Processing non-rigid refinement from: $DATA_SRC"
echo "Output directory: $DATA_OUT"

# Run the non-rigid refinement script on already-rigidly registered pairs
# Note: --level 0 because input .ome.tiff files are already at level 1 (20x) from rigid registration.
python src/research/preprocessing/align_wsi_non_rigid.py \
    --src_dir "$DATA_SRC" \
    --out_dir "$DATA_OUT" \
    --workers 1 \
    --level 0 \
    --crop reference

echo "✅ Non-Rigid alignment finished!"

# Score registration quality from the overlap thumbnails already produced by VALIS
echo "📈 Scoring non-rigid registration quality..."
python src/research/preprocessing/score_registrations.py \
    --registered_dir "$DATA_OUT/registered" \
    --out_csv "$DATA_OUT/registration_scores.csv" \
    --threshold 0.25 \
    --save_thumbnails \
    --thumbnail_size 2048

echo "✅ Done. Quality report: $DATA_OUT/registration_scores.csv"
