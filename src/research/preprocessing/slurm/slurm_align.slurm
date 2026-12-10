#!/bin/bash -l
#SBATCH --job-name=align_wsi
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12            # 12 CPUs per single GPU
#SBATCH --mem=120GB
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00               # 12 hours should be enough for many pairs
#SBATCH --output=logs/align_%j.out
#SBATCH --error=logs/align_%j.err

echo "📊 Starting Alignment (GPU) — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

# Modules
module purge
module load openmpi/5.0.7_gcc12

# Environment paths
DATA_SRC="${DATA_SRC:-$SCRATCH_FLASH/$USER/dataset/raw_wsi}"
DATA_OUT="$SCRATCH_FLASH/$USER/dataset/processed/aligned"

# Navigate to the repository root
cd "$SLURM_SUBMIT_DIR"

# Activate the virtual environment
source valis_env/bin/activate

echo "Processing alignment from: $DATA_SRC"
echo "Output directory: $DATA_OUT"

# Run the alignment script (rigid-only: no --non_rigid)
python src/research/preprocessing/align_wsi.py \
    --src_dir "$DATA_SRC" \
    --out_dir "$DATA_OUT" \
    --workers 1 \
    --level 1 \
    --crop reference

echo "✅ Alignment finished!"

# Score registration quality from the overlap thumbnails already produced by
# VALIS — no WSI data is re-read, this takes only a few seconds.
echo "📈 Scoring registration quality..."
python src/research/preprocessing/score_registrations.py \
    --registered_dir "$DATA_OUT/registered" \
    --out_csv "$DATA_OUT/registration_scores.csv" \
    --threshold 0.25 \
    --save_thumbnails \
    --thumbnail_size 2048

echo "✅ Done. Quality report: $DATA_OUT/registration_scores.csv"
