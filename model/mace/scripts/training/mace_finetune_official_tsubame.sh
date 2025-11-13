#!/bin/bash
#$ -cwd
#$ -l node_q=1
#$ -l h_rt=24:00:00
#$ -N mace_finetune
#$ -j y
#$ -o mace_ft_output.log

# Logging function
log() { 
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" 
}

log "Job started on $(hostname)"

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup conda environment
CONDA_ENV_NAME="mace_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    log "Creating conda environment..."
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi

# Activate environment
log "Activating conda environment..."
conda activate ${CONDA_ENV_NAME}

# Always install/update packages to ensure mace_run_train is available
log "Installing MACE and dependencies..."
pip install --upgrade pip
pip install --upgrade mace-torch matplotlib numpy ase scikit-learn

# Set environment variables
export OMP_NUM_THREADS=24

# Configuration
TRAIN_FILE="../../data/train.xyz"
TEST_FILE="../../data/test.xyz"
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./result/finetune_official/${TIMESTAMP}"
CHECKPOINT_DIR="${OUTPUT_DIR}/checkpoints"
RESULTS_DIR="${OUTPUT_DIR}/results"
LOG_DIR="${OUTPUT_DIR}/logs"

# Create directories
mkdir -p ${CHECKPOINT_DIR} ${RESULTS_DIR} ${LOG_DIR}

# Run MACE training
log "Starting MACE finetuning..."
mace_run_train \
    --name="MACE_finetuned" \
    --foundation_model="../../mace_pretrain_model/mace-mpa-0-medium.model" \
    --train_file="${TRAIN_FILE}" \
    --valid_fraction=0.05 \
    --test_file="${TEST_FILE}" \
    --E0s="average" \
    --energy_weight=1.0 \
    --forces_weight=1.0 \
    --lr=0.01 \
    --scaling="rms_forces_scaling" \
    --batch_size=32 \
    --max_num_epochs=10 \
    --stage_two \
    --start_stage_two=6 \
    --ema \
    --ema_decay=0.99 \
    --amsgrad \
    --restart_latest \
    --default_dtype="float64" \
    --device=cuda \
    --seed=123 \
    --plot_frequency=10 \
    --checkpoints_dir="${CHECKPOINT_DIR}" \
    --results_dir="${RESULTS_DIR}" \
    --log_dir="${LOG_DIR}" \
    --model_dir="${OUTPUT_DIR}" \
    2>&1 | tee ${OUTPUT_DIR}/training.log

if [ $? -ne 0 ]; then
    log "Training failed"
    exit 1
fi

# Find and evaluate model
MODEL_PATH=$(find ${OUTPUT_DIR} -name "*.model" -type f | head -1)
if [ -n "${MODEL_PATH}" ]; then
    log "Evaluating model..."
    PLOTS_DIR="${RESULTS_DIR}/plots"
    mkdir -p ${PLOTS_DIR}
    
    # Run official MACE evaluation
    mace_eval_configs \
        --configs="${TEST_FILE}" \
        --model="${MODEL_PATH}" \
        --output="${RESULTS_DIR}/test_predictions.xyz" \
        2>&1 | tee ${OUTPUT_DIR}/evaluation.log
    
    # Run visualization scripts
    python ../../analysis/plot_evaluate.py \
        --model-path "${MODEL_PATH}" \
        --test-file "${TEST_FILE}" \
        --output-dir "${RESULTS_DIR}" \
        --device cuda \
        2>&1 | tee -a ${OUTPUT_DIR}/evaluation.log
    
    python ../../analysis/plot_training_loss.py \
        --log-file "${OUTPUT_DIR}/training.log" \
        --output-dir "${PLOTS_DIR}" \
        2>&1 | tee -a ${OUTPUT_DIR}/evaluation.log
else
    log "Error: Model not found"
    exit 1
fi

# Create symlink
LATEST_LINK="./result/finetune_official/latest"
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

log "Training completed. Results in: ${OUTPUT_DIR}"

# Clean up conda environment
conda deactivate
conda remove -n ${CONDA_ENV_NAME} --all -y
