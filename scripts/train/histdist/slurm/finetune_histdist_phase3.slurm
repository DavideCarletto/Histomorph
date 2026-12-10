#!/bin/bash
#SBATCH --job-name=hist_ft_p3
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480GB
#SBATCH --gres=gpu:4
#SBATCH --time=23:59:59
#SBATCH --output=logs/histdist_p3_%j.out
#SBATCH --error=logs/histdist_p3_%j.err

# ==========================================
# Fine-tuning HistDiST — Fase 3
#
# Riprende dal checkpoint della Fase 2 e fa un secondo
# giro di fine-tuning per consolidare l'apprendimento 
# dello staining. Nuova cartella di checkpoint.
# ==========================================
FOLD=${1:-0}
if [[ "$FOLD" == fold_* ]]; then
    FOLD_NAME="$FOLD"
else
    FOLD_NAME="fold_${FOLD}"
fi

echo "🔬 HistDiST Phase 3 Fine-tuning — Fold: $FOLD_NAME — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

# ==========================================
# 1. ENVIRONMENT SETUP
# ==========================================
source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"

if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a; source "$SLURM_SUBMIT_DIR/.env"; set +a
fi

# ==========================================
# 2. PATHS
# ==========================================
DATASET_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
PHIKON_CACHE="$SCRATCH_FLASH/$USER/dataset/processed/phikon_cache"

PHASE2_DIR="$SCRATCH_FLASH/$USER/checkpoints/histdist_finetune_stained"
PHASE3_DIR="$SCRATCH_FLASH/$USER/checkpoints/histdist_finetune_phase3"

cd $SLURM_SUBMIT_DIR
mkdir -p logs "$PHASE3_DIR"

# ==========================================
# 3. TROVA IL CHECKPOINT
# ==========================================
if [ -d "$PHASE3_DIR/$FOLD_NAME/latest" ]; then
    RESUME_CKPT="$PHASE3_DIR/$FOLD_NAME/latest"
    RESET_SCHED="false"   # Resume normale di fase 3
    echo "🔄 Riprendendo Fase 3 da: $RESUME_CKPT"
elif [ -d "$PHASE2_DIR/$FOLD_NAME/latest" ]; then
    RESUME_CKPT="$PHASE2_DIR/$FOLD_NAME/latest"
    RESET_SCHED="true"    # Primo avvio Fase 3: resetta lo schedule (nuovo LR=5e-5)
    echo "🔄 Iniziando Fase 3 dal latest Fase 2: $RESUME_CKPT"
elif [ -d "$PHASE2_DIR/$FOLD_NAME/best" ]; then
    RESUME_CKPT="$PHASE2_DIR/$FOLD_NAME/best"
    RESET_SCHED="true"
    echo "⚠️ Nessun 'latest' trovato. Partendo dal 'best' di Fase 2: $RESUME_CKPT"
else
    echo "❌ ERRORE: nessun checkpoint di Fase 2 trovato per $FOLD_NAME in $PHASE2_DIR"
    exit 1
fi

# ==========================================
# 4. LAUNCH
# ==========================================
echo "🔥 Launching Accelerate (4 GPUs) — Phase 3 $FOLD_NAME..."
accelerate launch --config_file yaml_configs/accelerate_a40.yaml \
    scripts/train/histdist/train_histdist_complete.py \
    --config yaml_configs/histdist/histdist_finetune_phase3.yaml \
    run_name="HistDiST_finetune_p3_${FOLD_NAME}" \
    dataset_root="$DATASET_ROOT" \
    phikon_cache_dir="$PHIKON_CACHE" \
    checkpoint_dir="$PHASE3_DIR" \
    fold="$FOLD" \
    dab_high_threshold=0.02 \
    resume_from_checkpoint="$RESUME_CKPT" \
    reset_scheduler="$RESET_SCHED" \
    "${@:2}"

echo "✅ Phase 3 completata."
