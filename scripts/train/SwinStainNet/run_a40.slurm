#!/bin/bash
#SBATCH --job-name=swinstain_a40
#SBATCH --partition=gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=480GB
#SBATCH --gres=gpu:4
#SBATCH --time=23:59:59
#SBATCH --output=logs/swinstainnet_%j.out
#SBATCH --error=logs/swinstainnet_%j.err

echo "Starting SwinStainNet job ID: $SLURM_JOB_ID on node $(hostname)"

set -euo pipefail

module purge
module load openmpi/5.0.7_gcc12

# ==========================================
# 0. PROJECT DIRECTORY
# ==========================================
PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"

# ==========================================
# 1. ENVIRONMENT AND TOKEN SETUP
# ==========================================
if [ -f "$PROJECT_DIR/venv/bin/activate" ]; then
    source "$PROJECT_DIR/venv/bin/activate"
elif [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"
else
    echo "CRITICAL ERROR: no virtualenv found under $PROJECT_DIR/venv or $PROJECT_DIR/.venv"
    exit 1
fi

if [ -f "$SLURM_SUBMIT_DIR/.env" ]; then
    set -a
    source "$SLURM_SUBMIT_DIR/.env"
    set +a
fi

# ==========================================
# 2. DATA SETUP
# ==========================================
# SwinStainNet uses paired RGB H&E/IHC patches.
DATASET_ROOT="${DATASET_ROOT:-${SCRATCH_FLASH:-}/$USER/dataset/processed/patches_v4}"

echo "Checking dataset path..."
if [ ! -d "$DATASET_ROOT" ]; then
    echo "CRITICAL ERROR: Dataset root not found at $DATASET_ROOT"
    exit 1
fi
echo "Dataset path verified: $DATASET_ROOT"

# ==========================================
# 3. YAML-EQUIVALENT PARAMETERS
# ==========================================
SPLITS_CONFIG="${SPLITS_CONFIG:-yaml_configs/splits/fold_0.yaml}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
CROP_SIZE="${CROP_SIZE:-512}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
VAL_SPLIT="${VAL_SPLIT:-val}"
SEED="${SEED:-42}"
SAMPLING_RATIO="${SAMPLING_RATIO:-1.0}"
SAMPLER_TYPE="${SAMPLER_TYPE:-class}"
DAB_STRATIFIED_THRESHOLD="${DAB_STRATIFIED_THRESHOLD:-0.0202277481349}"
DAB_STRATIFIED_LOW_RATIO="${DAB_STRATIFIED_LOW_RATIO:-0.05}"
DAB_STRATIFIED_HIGH_RATIO="${DAB_STRATIFIED_HIGH_RATIO:-0.25}"
DAB_STRATIFIED_BUCKET_WEIGHTS="${DAB_STRATIFIED_BUCKET_WEIGHTS:-1:1:1:1}"
DAB_STRATIFIED_PIXEL_STRIDE="${DAB_STRATIFIED_PIXEL_STRIDE:-4}"
DAB_STRATIFIED_ZERO_BASELINE="${DAB_STRATIFIED_ZERO_BASELINE:-true}"
HARD_NEGATIVE_LIST="${HARD_NEGATIVE_LIST:-}"
HARD_NEGATIVE_WEIGHT="${HARD_NEGATIVE_WEIGHT:-1.0}"
AUGMENT_IHC_TARGET="${AUGMENT_IHC_TARGET:-false}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
MAX_SAMPLES_VAL="${MAX_SAMPLES_VAL:-}"

CTRANSPATH_MODEL_NAME="${CTRANSPATH_MODEL_NAME:-hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath}"
CTRANSPATH_PRETRAINED="${CTRANSPATH_PRETRAINED:-true}"
CTRANSPATH_CHECKPOINT="${CTRANSPATH_CHECKPOINT:-}"
ENCODER_INPUT_SIZE="${ENCODER_INPUT_SIZE:-224}"
FREEZE_ENCODER="${FREEZE_ENCODER:-true}"
ENCODER_TRAINABLE_STAGES="${ENCODER_TRAINABLE_STAGES:-0}"
ENCODER_LR_SCALE="${ENCODER_LR_SCALE:-0.1}"
DECODER_CHANNELS="${DECODER_CHANNELS:-256}"
USE_STRUCTURE_BRANCH="${USE_STRUCTURE_BRANCH:-true}"
STRUCTURE_CHANNELS="${STRUCTURE_CHANNELS:-64}"
USE_FINAL_CONTEXT_FUSION="${USE_FINAL_CONTEXT_FUSION:-true}"
FINAL_CONTEXT_GATE_BIAS="${FINAL_CONTEXT_GATE_BIAS:--2.0}"
USE_MULTISCALE_CONTEXT_GATES="${USE_MULTISCALE_CONTEXT_GATES:-false}"
MULTISCALE_CONTEXT_GATE_BIAS="${MULTISCALE_CONTEXT_GATE_BIAS:--1.0}"
CONTEXT_GATE_SCALE_INIT="${CONTEXT_GATE_SCALE_INIT:-1.0}"
USE_DEEP_EDGE_SUPERVISION="${USE_DEEP_EDGE_SUPERVISION:-false}"
USE_DAB_GUIDED_RGB="${USE_DAB_GUIDED_RGB:-true}"
DAB_RGB_FUSION_SCALE_INIT="${DAB_RGB_FUSION_SCALE_INIT:-1.0}"
USE_DAB_PRESENCE_HEAD="${USE_DAB_PRESENCE_HEAD:-false}"
USE_DAB_PRESENCE_GATE="${USE_DAB_PRESENCE_GATE:-false}"
NORMALIZE_CTRANSPATH_INPUT="${NORMALIZE_CTRANSPATH_INPUT:-true}"
OUTPUT_ACTIVATION="${OUTPUT_ACTIVATION:-tanh}"

BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
PRECISION="${PRECISION:-bfloat16}"
LR="${LR:-0.0001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
LOG_STEPS="${LOG_STEPS:-50}"
LPIPS_SIZE="${LPIPS_SIZE:-128}"
MIN_LR="${MIN_LR:-0.000001}"

LAMBDA_L1="${LAMBDA_L1:-1.0}"
LAMBDA_SSIM="${LAMBDA_SSIM:-0.5}"
LAMBDA_EDGE="${LAMBDA_EDGE:-0.0}"
LAMBDA_DEEP_EDGE="${LAMBDA_DEEP_EDGE:-0.0}"
DEEP_EDGE_WEIGHTS="${DEEP_EDGE_WEIGHTS:-0.25,0.5,1.0}"
LAMBDA_HEMATOXYLIN_EDGE="${LAMBDA_HEMATOXYLIN_EDGE:-0.0}"
LAMBDA_HEMATOXYLIN_MS_SSIM="${LAMBDA_HEMATOXYLIN_MS_SSIM:-0.0}"
LAMBDA_DEEP_HEMATOXYLIN_EDGE="${LAMBDA_DEEP_HEMATOXYLIN_EDGE:-0.0}"
DEEP_HEMATOXYLIN_EDGE_WEIGHTS="${DEEP_HEMATOXYLIN_EDGE_WEIGHTS:-0.25,0.5,1.0}"
LAMBDA_RGB_COLOR_STATS="${LAMBDA_RGB_COLOR_STATS:-0.0}"
LAMBDA_STAIN_COLOR_STATS="${LAMBDA_STAIN_COLOR_STATS:-0.0}"
LAMBDA_IHC_BACKGROUND_COLOR_STATS="${LAMBDA_IHC_BACKGROUND_COLOR_STATS:-0.0}"
LAMBDA_PATHOLOGY_FEATURE="${LAMBDA_PATHOLOGY_FEATURE:-0.0}"
PATHOLOGY_FEATURE_WEIGHTS="${PATHOLOGY_FEATURE_WEIGHTS:-1,1,1,1}"
LAMBDA_LPIPS="${LAMBDA_LPIPS:-1.0}"
LAMBDA_DAB="${LAMBDA_DAB:-0.0}"
LAMBDA_DAB_POSITIVE_INTENSITY="${LAMBDA_DAB_POSITIVE_INTENSITY:-0.0}"
LAMBDA_DAB_POSITIVE="${LAMBDA_DAB_POSITIVE:-0.0}"
LAMBDA_DAB_AREA="${LAMBDA_DAB_AREA:-0.0}"
LAMBDA_DAB_FALSE_POSITIVE="${LAMBDA_DAB_FALSE_POSITIVE:-0.0}"
LAMBDA_DAB_FOCAL_TVERSKY="${LAMBDA_DAB_FOCAL_TVERSKY:-0.0}"
LAMBDA_DAB_AUX="${LAMBDA_DAB_AUX:-0.0}"
LAMBDA_DAB_AUX_POSITIVE="${LAMBDA_DAB_AUX_POSITIVE:-0.0}"
LAMBDA_DAB_AUX_AREA="${LAMBDA_DAB_AUX_AREA:-0.0}"
LAMBDA_DAB_AUX_FALSE_POSITIVE="${LAMBDA_DAB_AUX_FALSE_POSITIVE:-0.0}"
LAMBDA_DAB_AUX_BLOCK="${LAMBDA_DAB_AUX_BLOCK:-0.0}"
LAMBDA_DAB_AUX_FOCAL_TVERSKY="${LAMBDA_DAB_AUX_FOCAL_TVERSKY:-0.0}"
DAB_AUX_FOCAL_BCE_ALPHA="${DAB_AUX_FOCAL_BCE_ALPHA:-0.75}"
DAB_AUX_FOCAL_BCE_GAMMA="${DAB_AUX_FOCAL_BCE_GAMMA:-2.0}"
LAMBDA_DAB_AUX_FOCAL_BCE="${LAMBDA_DAB_AUX_FOCAL_BCE:-0.0}"
LAMBDA_DAB_PRESENCE="${LAMBDA_DAB_PRESENCE:-0.0}"
LAMBDA_DAB_PRESENCE_NEGATIVE="${LAMBDA_DAB_PRESENCE_NEGATIVE:-0.0}"
LAMBDA_DAB_NEGATIVE_PATCH="${LAMBDA_DAB_NEGATIVE_PATCH:-0.0}"
LAMBDA_DAB_AUX_NEGATIVE_PATCH="${LAMBDA_DAB_AUX_NEGATIVE_PATCH:-0.0}"
DAB_PRESENCE_AREA_THRESHOLD="${DAB_PRESENCE_AREA_THRESHOLD:-0.01}"
DAB_FOCAL_TVERSKY_ALPHA="${DAB_FOCAL_TVERSKY_ALPHA:-0.7}"
DAB_FOCAL_TVERSKY_BETA="${DAB_FOCAL_TVERSKY_BETA:-0.3}"
DAB_FOCAL_TVERSKY_GAMMA="${DAB_FOCAL_TVERSKY_GAMMA:-1.33}"
LAMBDA_DAB_WEIGHTED_RECON="${LAMBDA_DAB_WEIGHTED_RECON:-0.0}"
DAB_WEIGHTED_RECON_POWER="${DAB_WEIGHTED_RECON_POWER:-1.0}"
DAB_WEIGHTED_RECON_SOURCE="${DAB_WEIGHTED_RECON_SOURCE:-norm}"
DAB_WEIGHTED_RECON_ABS_SCALE="${DAB_WEIGHTED_RECON_ABS_SCALE:-1.0}"
DAB_POSITIVE_NORMALIZATION="${DAB_POSITIVE_NORMALIZATION:-abs}"
DAB_POSITIVE_ABS_SCALE="${DAB_POSITIVE_ABS_SCALE:-1.0}"
DAB_POSITIVE_THRESHOLD="${DAB_POSITIVE_THRESHOLD:-0.25}"
DAB_POSITIVE_SHARPNESS="${DAB_POSITIVE_SHARPNESS:-20.0}"
LAMBDA_DAB_BLOCK="${LAMBDA_DAB_BLOCK:-0.0}"
LAMBDA_DAB_CONTINUOUS_BLOCK="${LAMBDA_DAB_CONTINUOUS_BLOCK:-0.0}"
LAMBDA_DAB_AUX_CONTINUOUS_BLOCK="${LAMBDA_DAB_AUX_CONTINUOUS_BLOCK:-0.0}"
DAB_BLOCK_SIZE="${DAB_BLOCK_SIZE:-32}"

SAVE_EVERY="${SAVE_EVERY:-10}"
VAL_EVERY="${VAL_EVERY:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-SwinNet}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-SwinStainNet-CTransPath-UNet-Run1}"
WANDB_GROUP="${WANDB_GROUP:-}"
PRETRAINED_WEIGHTS="${PRETRAINED_WEIGHTS:-}"
TRAINABLE_SCOPE="${TRAINABLE_SCOPE:-all}"

# ==========================================
# 4. CHECKPOINTING AND RESUME
# ==========================================
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$HOME/checkpoints/swinstainnet}"
RUN_NAME="${RUN_NAME:-$WANDB_RUN_NAME}"
RUN_CHECKPOINT_DIR="${CHECKPOINT_DIR:-$CHECKPOINT_ROOT/$RUN_NAME}"
mkdir -p "$RUN_CHECKPOINT_DIR"

RESUME_ARG=()
if [ -n "${RESUME_FROM_CHECKPOINT:-}" ]; then
    RESUME_ARG=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
elif [ -z "$PRETRAINED_WEIGHTS" ] && [ -d "$RUN_CHECKPOINT_DIR/latest_checkpoint" ]; then
    echo "Found existing checkpoint. Automatic resume enabled."
    RESUME_ARG=(--resume_from_checkpoint "$RUN_CHECKPOINT_DIR/latest_checkpoint")
elif [ -n "$PRETRAINED_WEIGHTS" ]; then
    echo "Pretrained-weights mode enabled. Optimizer and scheduler will start from scratch."
fi

PRETRAINED_WEIGHTS_ARG=()
if [ -n "$PRETRAINED_WEIGHTS" ]; then
    PRETRAINED_WEIGHTS_ARG=(--pretrained_weights "$PRETRAINED_WEIGHTS")
fi

MAX_SAMPLES_ARG=()
if [ -n "$MAX_SAMPLES" ] && [ "$MAX_SAMPLES" != "null" ]; then
    MAX_SAMPLES_ARG=(--max_samples "$MAX_SAMPLES")
fi

MAX_SAMPLES_VAL_ARG=()
if [ -n "$MAX_SAMPLES_VAL" ] && [ "$MAX_SAMPLES_VAL" != "null" ]; then
    MAX_SAMPLES_VAL_ARG=(--max_samples_val "$MAX_SAMPLES_VAL")
fi

GROUP_ARG=()
if [ -n "$WANDB_GROUP" ]; then
    GROUP_ARG=(--run_group "$WANDB_GROUP")
fi

CTRANSPATH_PRETRAINED_ARG=()
if [ "$CTRANSPATH_PRETRAINED" = "true" ] || [ "$CTRANSPATH_PRETRAINED" = "1" ]; then
    CTRANSPATH_PRETRAINED_ARG=(--ctranspath_pretrained)
else
    CTRANSPATH_PRETRAINED_ARG=(--no-ctranspath_pretrained)
fi

CTRANSPATH_CHECKPOINT_ARG=()
if [ -n "$CTRANSPATH_CHECKPOINT" ]; then
    CTRANSPATH_CHECKPOINT_ARG=(--ctranspath_checkpoint "$CTRANSPATH_CHECKPOINT")
fi

FREEZE_ENCODER_ARG=()
if [ "$FREEZE_ENCODER" = "true" ] || [ "$FREEZE_ENCODER" = "1" ]; then
    FREEZE_ENCODER_ARG=(--freeze_encoder)
else
    FREEZE_ENCODER_ARG=(--no-freeze_encoder)
fi

USE_STRUCTURE_BRANCH_ARG=()
if [ "$USE_STRUCTURE_BRANCH" = "true" ] || [ "$USE_STRUCTURE_BRANCH" = "1" ]; then
    USE_STRUCTURE_BRANCH_ARG=(--use_structure_branch)
else
    USE_STRUCTURE_BRANCH_ARG=(--no-use_structure_branch)
fi

USE_FINAL_CONTEXT_FUSION_ARG=()
if [ "$USE_FINAL_CONTEXT_FUSION" = "true" ] || [ "$USE_FINAL_CONTEXT_FUSION" = "1" ]; then
    USE_FINAL_CONTEXT_FUSION_ARG=(--use_final_context_fusion)
else
    USE_FINAL_CONTEXT_FUSION_ARG=(--no-use_final_context_fusion)
fi

USE_MULTISCALE_CONTEXT_GATES_ARG=()
if [ "$USE_MULTISCALE_CONTEXT_GATES" = "true" ] || [ "$USE_MULTISCALE_CONTEXT_GATES" = "1" ]; then
    USE_MULTISCALE_CONTEXT_GATES_ARG=(--use_multiscale_context_gates)
else
    USE_MULTISCALE_CONTEXT_GATES_ARG=(--no-use_multiscale_context_gates)
fi

USE_DEEP_EDGE_SUPERVISION_ARG=()
if [ "$USE_DEEP_EDGE_SUPERVISION" = "true" ] || [ "$USE_DEEP_EDGE_SUPERVISION" = "1" ]; then
    USE_DEEP_EDGE_SUPERVISION_ARG=(--use_deep_edge_supervision)
else
    USE_DEEP_EDGE_SUPERVISION_ARG=(--no-use_deep_edge_supervision)
fi

USE_DAB_GUIDED_RGB_ARG=()
if [ "$USE_DAB_GUIDED_RGB" = "true" ] || [ "$USE_DAB_GUIDED_RGB" = "1" ]; then
    USE_DAB_GUIDED_RGB_ARG=(--use_dab_guided_rgb)
else
    USE_DAB_GUIDED_RGB_ARG=(--no-use_dab_guided_rgb)
fi

USE_DAB_PRESENCE_HEAD_ARG=()
if [ "$USE_DAB_PRESENCE_HEAD" = "true" ] || [ "$USE_DAB_PRESENCE_HEAD" = "1" ]; then
    USE_DAB_PRESENCE_HEAD_ARG=(--use_dab_presence_head)
else
    USE_DAB_PRESENCE_HEAD_ARG=(--no-use_dab_presence_head)
fi

USE_DAB_PRESENCE_GATE_ARG=()
if [ "$USE_DAB_PRESENCE_GATE" = "true" ] || [ "$USE_DAB_PRESENCE_GATE" = "1" ]; then
    USE_DAB_PRESENCE_GATE_ARG=(--use_dab_presence_gate)
else
    USE_DAB_PRESENCE_GATE_ARG=(--no-use_dab_presence_gate)
fi

NORMALIZE_CTRANSPATH_INPUT_ARG=()
if [ "$NORMALIZE_CTRANSPATH_INPUT" = "true" ] || [ "$NORMALIZE_CTRANSPATH_INPUT" = "1" ]; then
    NORMALIZE_CTRANSPATH_INPUT_ARG=(--normalize_ctranspath_input)
else
    NORMALIZE_CTRANSPATH_INPUT_ARG=(--no-normalize_ctranspath_input)
fi

AUGMENT_IHC_TARGET_ARG=()
if [ "$AUGMENT_IHC_TARGET" = "true" ] || [ "$AUGMENT_IHC_TARGET" = "1" ]; then
    AUGMENT_IHC_TARGET_ARG=(--augment_ihc_target)
else
    AUGMENT_IHC_TARGET_ARG=(--no-augment_ihc_target)
fi

DAB_STRATIFIED_ZERO_BASELINE_ARG=()
if [ "$DAB_STRATIFIED_ZERO_BASELINE" = "true" ] || [ "$DAB_STRATIFIED_ZERO_BASELINE" = "1" ]; then
    DAB_STRATIFIED_ZERO_BASELINE_ARG=(--dab_stratified_zero_baseline)
else
    DAB_STRATIFIED_ZERO_BASELINE_ARG=(--no-dab_stratified_zero_baseline)
fi

HARD_NEGATIVE_ARG=()
if [ -n "$HARD_NEGATIVE_LIST" ]; then
    HARD_NEGATIVE_ARG=(--hard_negative_manifest "$HARD_NEGATIVE_LIST" --hard_negative_weight "$HARD_NEGATIVE_WEIGHT")
fi

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

export PYTHONPATH="$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/src:${PYTHONPATH:-}"

ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-yaml_configs/accelerate_a40.yaml}"

echo "Launching SwinStainNet with Accelerate config: $ACCELERATE_CONFIG"
accelerate launch --config_file "$ACCELERATE_CONFIG" \
    scripts/train/SwinStainNet/train.py \
    --dataset_root "$DATASET_ROOT" \
    --splits_config "$SPLITS_CONFIG" \
    --image_size "$IMAGE_SIZE" \
    --crop_size "$CROP_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --train_split "$TRAIN_SPLIT" \
    --val_split "$VAL_SPLIT" \
    --seed "$SEED" \
    --sampling_ratio "$SAMPLING_RATIO" \
    --sampler_type "$SAMPLER_TYPE" \
    --dab_stratified_threshold "$DAB_STRATIFIED_THRESHOLD" \
    --dab_stratified_low_ratio "$DAB_STRATIFIED_LOW_RATIO" \
    --dab_stratified_high_ratio "$DAB_STRATIFIED_HIGH_RATIO" \
    --dab_stratified_bucket_weights "$DAB_STRATIFIED_BUCKET_WEIGHTS" \
    --dab_stratified_pixel_stride "$DAB_STRATIFIED_PIXEL_STRIDE" \
    "${DAB_STRATIFIED_ZERO_BASELINE_ARG[@]}" \
    "${HARD_NEGATIVE_ARG[@]}" \
    "${AUGMENT_IHC_TARGET_ARG[@]}" \
    "${MAX_SAMPLES_ARG[@]}" \
    "${MAX_SAMPLES_VAL_ARG[@]}" \
    --ctranspath_model_name "$CTRANSPATH_MODEL_NAME" \
    "${CTRANSPATH_PRETRAINED_ARG[@]}" \
    "${CTRANSPATH_CHECKPOINT_ARG[@]}" \
    --encoder_input_size "$ENCODER_INPUT_SIZE" \
    "${FREEZE_ENCODER_ARG[@]}" \
    --encoder_trainable_stages "$ENCODER_TRAINABLE_STAGES" \
    --encoder_lr_scale "$ENCODER_LR_SCALE" \
    --decoder_channels "$DECODER_CHANNELS" \
    "${USE_STRUCTURE_BRANCH_ARG[@]}" \
    --structure_channels "$STRUCTURE_CHANNELS" \
    "${USE_FINAL_CONTEXT_FUSION_ARG[@]}" \
    --final_context_gate_bias "$FINAL_CONTEXT_GATE_BIAS" \
    "${USE_MULTISCALE_CONTEXT_GATES_ARG[@]}" \
    --multiscale_context_gate_bias "$MULTISCALE_CONTEXT_GATE_BIAS" \
    --context_gate_scale_init "$CONTEXT_GATE_SCALE_INIT" \
    "${USE_DEEP_EDGE_SUPERVISION_ARG[@]}" \
    "${USE_DAB_GUIDED_RGB_ARG[@]}" \
    --dab_rgb_fusion_scale_init "$DAB_RGB_FUSION_SCALE_INIT" \
    "${USE_DAB_PRESENCE_HEAD_ARG[@]}" \
    "${USE_DAB_PRESENCE_GATE_ARG[@]}" \
    "${NORMALIZE_CTRANSPATH_INPUT_ARG[@]}" \
    --output_activation "$OUTPUT_ACTIVATION" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --precision "$PRECISION" \
    --lr "$LR" \
    --weight_decay "$WEIGHT_DECAY" \
    --warmup_epochs "$WARMUP_EPOCHS" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --log_steps "$LOG_STEPS" \
    --lpips_size "$LPIPS_SIZE" \
    --min_lr "$MIN_LR" \
    --lambda_l1 "$LAMBDA_L1" \
    --lambda_ssim "$LAMBDA_SSIM" \
    --lambda_edge "$LAMBDA_EDGE" \
    --lambda_deep_edge "$LAMBDA_DEEP_EDGE" \
    --deep_edge_weights "$DEEP_EDGE_WEIGHTS" \
    --lambda_hematoxylin_edge "$LAMBDA_HEMATOXYLIN_EDGE" \
    --lambda_hematoxylin_ms_ssim "$LAMBDA_HEMATOXYLIN_MS_SSIM" \
    --lambda_deep_hematoxylin_edge "$LAMBDA_DEEP_HEMATOXYLIN_EDGE" \
    --deep_hematoxylin_edge_weights "$DEEP_HEMATOXYLIN_EDGE_WEIGHTS" \
    --lambda_rgb_color_stats "$LAMBDA_RGB_COLOR_STATS" \
    --lambda_stain_color_stats "$LAMBDA_STAIN_COLOR_STATS" \
    --lambda_ihc_background_color_stats "$LAMBDA_IHC_BACKGROUND_COLOR_STATS" \
    --lambda_pathology_feature "$LAMBDA_PATHOLOGY_FEATURE" \
    --pathology_feature_weights "$PATHOLOGY_FEATURE_WEIGHTS" \
    --lambda_lpips "$LAMBDA_LPIPS" \
    --lambda_dab "$LAMBDA_DAB" \
    --lambda_dab_positive_intensity "$LAMBDA_DAB_POSITIVE_INTENSITY" \
    --lambda_dab_positive "$LAMBDA_DAB_POSITIVE" \
    --lambda_dab_area "$LAMBDA_DAB_AREA" \
    --lambda_dab_false_positive "$LAMBDA_DAB_FALSE_POSITIVE" \
    --lambda_dab_focal_tversky "$LAMBDA_DAB_FOCAL_TVERSKY" \
    --lambda_dab_aux "$LAMBDA_DAB_AUX" \
    --lambda_dab_aux_positive "$LAMBDA_DAB_AUX_POSITIVE" \
    --lambda_dab_aux_area "$LAMBDA_DAB_AUX_AREA" \
    --lambda_dab_aux_false_positive "$LAMBDA_DAB_AUX_FALSE_POSITIVE" \
    --lambda_dab_aux_block "$LAMBDA_DAB_AUX_BLOCK" \
    --lambda_dab_aux_focal_tversky "$LAMBDA_DAB_AUX_FOCAL_TVERSKY" \
    --lambda_dab_aux_focal_bce "$LAMBDA_DAB_AUX_FOCAL_BCE" \
    --lambda_dab_presence "$LAMBDA_DAB_PRESENCE" \
    --lambda_dab_presence_negative "$LAMBDA_DAB_PRESENCE_NEGATIVE" \
    --lambda_dab_negative_patch "$LAMBDA_DAB_NEGATIVE_PATCH" \
    --lambda_dab_aux_negative_patch "$LAMBDA_DAB_AUX_NEGATIVE_PATCH" \
    --dab_presence_area_threshold "$DAB_PRESENCE_AREA_THRESHOLD" \
    --dab_aux_focal_bce_alpha "$DAB_AUX_FOCAL_BCE_ALPHA" \
    --dab_aux_focal_bce_gamma "$DAB_AUX_FOCAL_BCE_GAMMA" \
    --dab_focal_tversky_alpha "$DAB_FOCAL_TVERSKY_ALPHA" \
    --dab_focal_tversky_beta "$DAB_FOCAL_TVERSKY_BETA" \
    --dab_focal_tversky_gamma "$DAB_FOCAL_TVERSKY_GAMMA" \
    --lambda_dab_weighted_recon "$LAMBDA_DAB_WEIGHTED_RECON" \
    --dab_weighted_recon_power "$DAB_WEIGHTED_RECON_POWER" \
    --dab_weighted_recon_source "$DAB_WEIGHTED_RECON_SOURCE" \
    --dab_weighted_recon_abs_scale "$DAB_WEIGHTED_RECON_ABS_SCALE" \
    --dab_positive_normalization "$DAB_POSITIVE_NORMALIZATION" \
    --dab_positive_abs_scale "$DAB_POSITIVE_ABS_SCALE" \
    --dab_positive_threshold "$DAB_POSITIVE_THRESHOLD" \
    --dab_positive_sharpness "$DAB_POSITIVE_SHARPNESS" \
    --lambda_dab_block "$LAMBDA_DAB_BLOCK" \
    --lambda_dab_continuous_block "$LAMBDA_DAB_CONTINUOUS_BLOCK" \
    --lambda_dab_aux_continuous_block "$LAMBDA_DAB_AUX_CONTINUOUS_BLOCK" \
    --dab_block_size "$DAB_BLOCK_SIZE" \
    --checkpoint_dir "$RUN_CHECKPOINT_DIR" \
    "${PRETRAINED_WEIGHTS_ARG[@]}" \
    --trainable_scope "$TRAINABLE_SCOPE" \
    --save_every "$SAVE_EVERY" \
    --val_every "$VAL_EVERY" \
    --wandb_project "$WANDB_PROJECT" \
    --wandb_entity "$WANDB_ENTITY" \
    --wandb_run_name "$WANDB_RUN_NAME" \
    "${GROUP_ARG[@]}" \
    "${RESUME_ARG[@]}"

echo "SwinStainNet SLURM script finished successfully."
