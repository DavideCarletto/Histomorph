#!/bin/bash -l
#SBATCH --job-name=threshold_check
#SBATCH --partition=gpu_v100       # Use a CPU-only partition
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12             # Let's request plenty of CPUs for the thread pool
#SBATCH --mem=120GB                    # High memory since we are processing WSI
#SBATCH --time=2:00:00                # Safe margin
#SBATCH --output=logs/th_%j.out
#SBATCH --error=logs/th_%j.err

echo "📊 Starting Patch Extraction (CPU) — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

# Modules
module purge
module load openmpi/5.0.7_gcc12

# Environment paths
DATA_ALIGNED="$SCRATCH_FLASH/$USER/dataset/processed/aligned_non_rigid/registered"
DATA_PATCHES="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"

# Navigate to the repository root
cd "$SLURM_SUBMIT_DIR"

# Activate the virtual environment
source valis_env/bin/activate

echo "Extracting patches from: $DATA_ALIGNED"
echo "Output directory: $DATA_PATCHES"

# Run the extraction script
python src/research/preprocessing/extract_patches.py \
    --registered_dir "$DATA_ALIGNED" \
    --out_dir "$DATA_PATCHES" \
    --min_variance 50.0 \
    --workers 10   

echo "🔍 Generating threshold boundary visualizations..."
QC_DIR="$SCRATCH_FLASH/$USER/dataset/processed/qc"
rm -rf "$QC_DIR"
mkdir -p "$QC_DIR"

for THRESH in $(seq 0.001 0.005 0.1); do
    echo "Running check for threshold $THRESH..."
    
    python src/research/preprocessing/check_threshold.py \
        --dataset_dir "$DATA_PATCHES" \
        --threshold $THRESH \
        --ratio_col "dab_ratio_512_tissue" \
        --n_samples 10 \
        --out_image "$QC_DIR/check_boundary_tissue_${THRESH}.png"

    python src/research/preprocessing/check_threshold.py \
        --dataset_dir "$DATA_PATCHES" \
        --threshold $THRESH \
        --ratio_col "dab_ratio_512_whole" \
        --n_samples 10 \
        --out_image "$QC_DIR/check_boundary_whole_${THRESH}.png"
done

echo "✅ Patch extraction and boundary check finished!"
