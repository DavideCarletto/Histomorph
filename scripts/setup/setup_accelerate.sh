#!/bin/bash

# Stop execution on any error
set -e

# Change directory to the project root
cd "$(dirname "$0")/../.."

if [ ! -f ".venv/bin/activate" ]; then
    echo "Error: Virtual environment not found. Make sure to run scripts/setup/setup_env.sh first."
    exit 1
fi

echo "Activating the virtual environment..."
source .venv/bin/activate

echo "========================================="
echo "Accelerate Configuration (Multi-GPU - Silent Mode)"
echo "========================================="

# Automatically find the number of GPUs on the machine using nvidia-smi 
# (returns 1 as a fallback if no NVIDIA GPU is found)
if command -v nvidia-smi &> /dev/null; then
    NUM_GPUS=$(nvidia-smi -L | wc -l)
else
    NUM_GPUS=1
fi

echo "GPUs detected for the cluster: $NUM_GPUS"

# Configure the destination path for caching accelerate config
ACCELERATE_DIR="$HOME/.cache/huggingface/accelerate"
mkdir -p "$ACCELERATE_DIR"
CONFIG_FILE="$ACCELERATE_DIR/default_config.yaml"

echo "Generating multi-GPU configuration in $CONFIG_FILE ..."

cat <<EOF > "$CONFIG_FILE"
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: MULTI_GPU
downcast_bf16: 'no'
gpu_ids: all
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: $NUM_GPUS
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
EOF

echo "Configuration completed!"
echo "You can now launch the distributed training with:"
echo "accelerate launch path/to/your/train_script.py"
