#!/bin/bash
#SBATCH --job-name=histdist_ft_stained
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48            # 12 CPUs per GPU x 4
#SBATCH --mem=480GB
#SBATCH --gres=gpu:4
#SBATCH --time=23:59:59
#SBATCH --output=logs/histdist_ft_%j.out
#SBATCH --error=logs/histdist_ft_%j.err

# ==========================================
# Fine-tuning HistDiST — Fase 2 (stained weighting)
#
# Parte dal best checkpoint della fase 1 e applica:
#   - bias_he_ihc=0.8 (più step su IHC translation)
#   - stained_translation_weight=3.0
#   - lr=5e-5 con reset dello schedule
#   - num_epochs=250 (assoluto: 200 fase1 + 50 fase2)
#
# Usage:
#   sbatch finetune_histdist_stained.slurm <fold> [extra_overrides...]
#   sbatch finetune_histdist_stained.slurm 0
#   sbatch finetune_histdist_stained.slurm 2 stained_translation_weight=4.0
# ==========================================
FOLD=${1:-0}
if [[ "$FOLD" == fold_* ]]; then
    FOLD_NAME="$FOLD"
else
    FOLD_NAME="fold_${FOLD}"
fi

echo "🔬 HistDiST Fine-tuning (stained) — Fold: $FOLD_NAME — Job ID: $SLURM_JOB_ID on $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

# ==========================================
# 1. ENVIRONMENT SETUP
# ==========================================
source "${PROJECT_DIR:-$SLURM_SUBMIT_DIR}/.venv/bin/activate"

if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a
    source "$SLURM_SUBMIT_DIR/.env"
    set +a
fi

# ==========================================
# 2. PATHS
# ==========================================
DATASET_ROOT="$SCRATCH_FLASH/$USER/dataset/processed/patches_v4"
PHIKON_CACHE="$SCRATCH_FLASH/$USER/dataset/processed/phikon_cache"
CHECKPOINT_DIR="$SCRATCH_FLASH/$USER/checkpoints/histdist_checkpoints"
FINETUNE_DIR="$SCRATCH_FLASH/$USER/checkpoints/histdist_finetune_stained"

echo "📂 Dataset Root:      $DATASET_ROOT"
echo "📂 Phikon Cache:      $PHIKON_CACHE"
echo "💾 Phase-1 Ckpts:     $CHECKPOINT_DIR"
echo "💾 Fine-tune Ckpts:   $FINETUNE_DIR"

cd $SLURM_SUBMIT_DIR
mkdir -p logs "$FINETUNE_DIR"

# ==========================================
# 3. TROVA IL CHECKPOINT FASE 1
# ==========================================
# Usa il best checkpoint della fase 1 come punto di partenza.
# Se esiste un checkpoint di fine-tuning già avviato, riprende da quello.
if [ -d "$FINETUNE_DIR/$FOLD_NAME/latest" ]; then
    RESUME_CKPT="$FINETUNE_DIR/$FOLD_NAME/latest"
    RESET_SCHED="false"   # Resume normale: mantieni lo schedule del fine-tuning
    echo "🔄 Riprendendo fine-tuning da: $RESUME_CKPT"
elif [ -d "$CHECKPOINT_DIR/$FOLD_NAME/latest" ]; then
    RESUME_CKPT="$CHECKPOINT_DIR/$FOLD_NAME/latest"
    RESET_SCHED="true"    # Primo avvio: reset del LR schedule (nuovo LR=1e-4)
    echo "🔄 Partendo dal LATEST checkpoint fase 1: $RESUME_CKPT"
else
    echo "❌ ERRORE: nessun checkpoint fase 1 trovato in $CHECKPOINT_DIR/$FOLD_NAME/latest"
    echo "   Esegui prima train_histdist.slurm per questa fold."
    exit 1
fi

# ==========================================
# 4. LAUNCH FINE-TUNING
# ==========================================
echo "🔥 Launching Accelerate (4 GPUs) — Fine-tuning $FOLD_NAME..."
accelerate launch --config_file yaml_configs/accelerate_a40.yaml \
    scripts/train/histdist/train_histdist_complete.py \
    --config yaml_configs/histdist/histdist_finetune_stained.yaml \
    run_name="HistDiST_finetune_stained_${FOLD_NAME}" \
    dataset_root="$DATASET_ROOT" \
    phikon_cache_dir="$PHIKON_CACHE" \
    checkpoint_dir="$FINETUNE_DIR" \
    fold="$FOLD" \
    dab_high_threshold=0.02 \
    resume_from_checkpoint="$RESUME_CKPT" \
    reset_scheduler="$RESET_SCHED" \
    "${@:2}"

echo "✅ Fine-tuning completato."
