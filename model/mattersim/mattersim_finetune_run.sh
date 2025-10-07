#!/bin/bash
#$ -cwd                                # Use current working directory
#$ -l node_q=1                          # Request 1 GPU resource
#$ -l h_rt=24:00:00                    # Set job runtime to 24 hours
#$ -N mattersim_finetune               # Set job name
#$ -j y                                # Merge error output into standard output
#$ -o mattersim_ft_output.log         # Save job output to file

# Simple logging function
log() { 
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" 
}

log "Job started on $(hostname)"

# Load required Tsubame modules
log "Loading modules..."
module load cuda/12.1.0                # Compatible CUDA version
module load intel/2024.0.2             # Intel compiler
module load miniconda/24.1.2           # Miniconda module

# Initialize conda for shell
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Create and activate conda environment for MatterSim
CONDA_ENV_NAME="mattersim_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    log "Creating new conda environment: ${CONDA_ENV_NAME}"
    conda create -y -n ${CONDA_ENV_NAME} python=3.9
fi

log "Activating conda environment ${CONDA_ENV_NAME}..."
conda activate ${CONDA_ENV_NAME}

# Install essential packages
log "Installing essential packages..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install matplotlib numpy ase

# Clone MatterSim if not already present
if [ ! -d "mattersim" ]; then
    log "Cloning MatterSim repository..."
    git clone https://github.com/microsoft/mattersim.git
fi

# Set OpenMP thread count
export OMP_NUM_THREADS=24
log "Set OMP_NUM_THREADS=${OMP_NUM_THREADS}"

# Configuration parameters
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./mattersim_results/${TIMESTAMP}"
TRAIN_DATA="./data/train.xyz"
VALID_DATA="./data/valid.xyz"  # Added validation data
TEST_DATA="./data/test.xyz"
BATCH_SIZE=32
LEARNING_RATE=1e-5             # Updated to 1e-4 from 2e-4
STEP_SIZE=30                   # Updated to
EPOCHS=200                     # Updated to 300 from 2
CHECKPOINT_INTERVAL=15         # Updated to 15 from 20
FORCE_LOSS_RATIO=30.0          # Added force loss ratio
STRESS_LOSS_RATIO=0.1          # Added stress loss ratio
EARLY_STOP_PATIENCE=10         # Added early stopping patience
MODEL_PATH="mattersim-v1.0.0-5m"

# Create necessary directories
log "Creating output directory: ${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}/checkpoints"
mkdir -p "${OUTPUT_DIR}/logs"
mkdir -p "${OUTPUT_DIR}/plots"

# Save configuration for reference
log "Saving configuration..."
{
    echo "MatterSim Training Configuration"
    echo "==============================="
    echo "Timestamp: ${TIMESTAMP}"
    echo "Output directory: ${OUTPUT_DIR}"
    echo "Train data: ${TRAIN_DATA}"
    echo "Validation data: ${VALID_DATA}"
    echo "Test data: ${TEST_DATA}"
    echo "Model path: ${MODEL_PATH}"
    echo "Batch size: ${BATCH_SIZE}"
    echo "Learning rate: ${LEARNING_RATE}"
    echo "Step size: ${STEP_SIZE}"
    echo "Epochs: ${EPOCHS}"
    echo "Checkpoint interval: ${CHECKPOINT_INTERVAL}"
    echo "Force loss ratio: ${FORCE_LOSS_RATIO}"
    echo "Stress loss ratio: ${STRESS_LOSS_RATIO}"
    echo "Early stop patience: ${EARLY_STOP_PATIENCE}"
    echo "Re-normalize: Enabled"
    echo "Trainable scale: Enabled"
    echo "Trainable shift: Enabled"
} > "${OUTPUT_DIR}/config.txt"

# Determine if we should use torchrun (newer) or torch.distributed.run (older)
TORCH_RUN_CMD="python -m torch.distributed.run"
if command -v torchrun &> /dev/null; then
    TORCH_RUN_CMD="torchrun"
    log "Using torchrun for distributed training"
else
    log "Using torch.distributed.run for distributed training"
fi

# Run the MatterSim training script with enhanced parameters
log "Running MatterSim finetuning..."
${TORCH_RUN_CMD} --nproc_per_node=1 ./mattersim/src/mattersim/training/finetune_mattersim.py \
    --train_data_path ${TRAIN_DATA} \
    --valid_data_path ${VALID_DATA} \
    --load_model_path ${MODEL_PATH} \
    --save_path ${OUTPUT_DIR} \
    --batch_size ${BATCH_SIZE} \
    --lr ${LEARNING_RATE} \
    --step_size ${STEP_SIZE} \
    --epochs ${EPOCHS} \
    --save_checkpoint \
    --ckpt_interval ${CHECKPOINT_INTERVAL} \
    --include_forces \
    --include_stresses \
    --force_loss_ratio ${FORCE_LOSS_RATIO} \
    --stress_loss_ratio ${STRESS_LOSS_RATIO} \
    --early_stop_patience ${EARLY_STOP_PATIENCE} \
    --re_normalize \
    --trainable_scale \
    --trainable_shift \
    --device cuda 2>&1 | tee "${OUTPUT_DIR}/logs/training.log"

# Check for success
if [ $? -ne 0 ]; then
    log "Training failed with an error. Check logs for details."
    exit 1
fi

# Run evaluation on the best model
log "Running evaluation on the trained model..."
BEST_MODEL="${OUTPUT_DIR}/best_model.pth"

# If the best model doesn't exist, try to find another model file
if [ ! -f "${BEST_MODEL}" ]; then
    log "Best model not found at ${BEST_MODEL}. Looking for alternatives..."
    BEST_MODEL=$(find "${OUTPUT_DIR}" -name "*.pth" | head -n 1)
    
    if [ -z "${BEST_MODEL}" ]; then
        log "No model file found. Skipping evaluation."
    else
        log "Using alternate model: ${BEST_MODEL}"
    fi
fi

if [ -n "${BEST_MODEL}" ]; then
    python evaluate_mattersim.py \
        --model_path "${BEST_MODEL}" \
        --test_file ${TEST_DATA} \
        --output_dir "${OUTPUT_DIR}" \
        --device cuda \
        --include_forces
fi

# Create a symlink to the latest run
LATEST_LINK="./mattersim_results/latest"
log "Creating symlink to latest run at ${LATEST_LINK}"
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

# Print summary
log "Job finished on $(hostname) at $(date)"
log "Results are available in: ${OUTPUT_DIR}"