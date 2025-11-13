#!/bin/bash
#$ -cwd                                # Use the current working directory
#$ -l node_q=1                         # Request 1 GPU resource
#$ -l h_rt=24:00:00                    # Set the job runtime to 24 hours
#$ -N mace_finetune                    # Set the job name
#$ -j y                                # Merge error output into standard output
#$ -o mace_ft_output.log               # Save job output to a file

# logging function
log() { 
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" 
}

log "Job started on $(hostname)"

# Load required modules
log "Loading modules..."
module load cuda/12.1.0
module load miniconda/24.1.2

# Initialize conda for the shell
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup and activate conda environment
CONDA_ENV_NAME="mace_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    log "Creating conda environment ${CONDA_ENV_NAME}..."
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
log "Activating conda environment ${CONDA_ENV_NAME}..."
conda activate ${CONDA_ENV_NAME}

# Install dependencies
log "Installing dependencies..."
pip install --quiet mace-torch matplotlib numpy ase scikit-learn

# Set OpenMP threads
export OMP_NUM_THREADS=24
log "Set OMP_NUM_THREADS=${OMP_NUM_THREADS}"

# Configuration parameters
TRAIN_FILE="../../data/train.xyz"
TEST_FILE="../../data/test.xyz"
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./result/mace/finetune/${TIMESTAMP}"
FOUNDATION_MODEL="../../mace_pretrain_model/mace-mpa-0-medium.model"
BATCH_SIZE=32
EPOCHS=200
LEARNING_RATE=0.001
DEVICE="cuda"
DTYPE="float64"
SEED=123
VALID_FRACTION=0.1

# Create output directory
log "Creating output directory: ${OUTPUT_DIR}"
mkdir -p ${OUTPUT_DIR}

# Run finetuning
log "Starting MACE finetuning..."
python ../../finetune/mace_finetune.py \
    --train-file ${TRAIN_FILE} \
    --test-file ${TEST_FILE} \
    --valid-fraction ${VALID_FRACTION} \
    --foundation-model ${FOUNDATION_MODEL} \
    --batch-size ${BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --learning-rate ${LEARNING_RATE} \
    --output-dir ${OUTPUT_DIR} \
    --device ${DEVICE} \
    --dtype ${DTYPE} \
    --seed ${SEED}

# Find the model for evaluation
MODEL_PATH="${OUTPUT_DIR}/MACE_models/finetuned_MACE_compiled.model"
if [ ! -f "${MODEL_PATH}" ]; then
    log "Compiled model not found, looking for EMA model..."
    MODEL_PATH="${OUTPUT_DIR}/MACE_models/finetuned_MACE_ema.pt"
    if [ ! -f "${MODEL_PATH}" ]; then
        log "EMA model not found, using best model..."
        MODEL_PATH="${OUTPUT_DIR}/MACE_models/finetuned_MACE_best.pt"
    fi
fi

# Run evaluation
log "Evaluating model ${MODEL_PATH}"
python ../../finetune/mace_evaluate.py \
    --model-path ${MODEL_PATH} \
    --test-file ${TEST_FILE} \
    --output-dir ${OUTPUT_DIR} \
    --device ${DEVICE}

# Create a symlink to the latest run for easy access
LATEST_LINK="./result/mace/finetune/latest"
log "Creating symlink to latest run at ${LATEST_LINK}"
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

log "Job completed successfully!"
log "Results are available in: ${OUTPUT_DIR}"

# Clean up conda environment
log ""
log "Cleaning up conda environment..."
conda deactivate
conda remove -n ${CONDA_ENV_NAME} --all -y
log "Conda environment ${CONDA_ENV_NAME} has been removed"

