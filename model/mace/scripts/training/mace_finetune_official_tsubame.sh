#!/bin/bash
#$ -cwd                                # Use the current working directory
#$ -l node_q=1                          # Request 1 GPU resource
#$ -l h_rt=24:00:00                    # Set the job runtime to 24 hours
#$ -N mace_finetune                    # Set the job name
#$ -j y                                # Merge error output into standard output
#$ -o mace_ft_output.log              # Save job output to a file

# Simple logging function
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

# Setup conda environment
CONDA_ENV_NAME="mace_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    log "Creating conda environment ${CONDA_ENV_NAME}..."
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
    conda activate ${CONDA_ENV_NAME}
    
    # Install MACE from PyPI
    log "Installing MACE..."
    pip install --upgrade pip
    pip install mace-torch matplotlib numpy ase scikit-learn
    
    # Or install from source if needed
    # git clone https://github.com/ACEsuit/mace.git
    # pip install ./mace
else
    log "Activating existing conda environment ${CONDA_ENV_NAME}..."
    conda activate ${CONDA_ENV_NAME}
fi

# Set environment variables
export OMP_NUM_THREADS=24
log "Set OMP_NUM_THREADS=${OMP_NUM_THREADS}"

# Configuration parameters
TRAIN_FILE="./data/train.xyz"
TEST_FILE="./data/test.xyz"
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./result/mace/finetune_official/${TIMESTAMP}"
CHECKPOINT_DIR="${OUTPUT_DIR}/checkpoints"
RESULTS_DIR="${OUTPUT_DIR}/results"
LOG_DIR="${OUTPUT_DIR}/logs"

# Create output directories
log "Creating output directories..."
mkdir -p ${OUTPUT_DIR}
mkdir -p ${CHECKPOINT_DIR}
mkdir -p ${RESULTS_DIR}
mkdir -p ${LOG_DIR}

# Save configuration to file
log "Saving configuration..."
cat > ${OUTPUT_DIR}/config.txt << EOF
Training Configuration
=====================
Date: $(date)
Hostname: $(hostname)
Train file: ${TRAIN_FILE}
Test file: ${TEST_FILE}
Output directory: ${OUTPUT_DIR}
EOF

# Run MACE finetuning using official command
log "Starting MACE finetuning..."
mace_run_train \
    --name="MACE_finetuned" \
    --foundation_model="mace_pretrain_model/mace-mpa-0-medium.model" \
    --train_file="${TRAIN_FILE}" \
    --valid_fraction=0.05 \
    --test_file="${TEST_FILE}" \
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

# Check if training completed successfully
if [ $? -eq 0 ]; then
    log "Training completed successfully"
else
    log "Training failed with error code $?"
    exit 1
fi

# Find the trained model
log "Looking for trained model..."
MODEL_PATH=$(find ${OUTPUT_DIR} -name "*.model" -type f | head -1)

if [ -n "${MODEL_PATH}" ]; then
    log "Found model at: ${MODEL_PATH}"
    
    # Run evaluation on test set
    log "Running evaluation on test set..."
    mace_eval_configs \
        --configs="${TEST_FILE}" \
        --model="${MODEL_PATH}" \
        --output="${RESULTS_DIR}/test_predictions.xyz" \
        2>&1 | tee ${OUTPUT_DIR}/evaluation.log
    
    # Copy important files to results directory
    log "Organizing results..."
    cp ${MODEL_PATH} ${RESULTS_DIR}/
    
    # Create plots directory and collect all plots
    PLOTS_DIR="${RESULTS_DIR}/plots"
    mkdir -p ${PLOTS_DIR}
    
    # Find and copy all plot files
    log "Collecting plot files..."
    find ${OUTPUT_DIR} -name "*.png" -o -name "*.pdf" -o -name "*.jpg" | while read plot_file; do
        if [ -f "$plot_file" ]; then
            cp "${plot_file}" ${PLOTS_DIR}/
            log "Copied plot: $(basename ${plot_file})"
        fi
    done
    
    # Create summary report
    cat > ${RESULTS_DIR}/summary.txt << EOF
Training Summary
================
Training completed at: $(date)
Model location: ${MODEL_PATH}
Test predictions: ${RESULTS_DIR}/test_predictions.xyz
Training log: ${OUTPUT_DIR}/training.log
Evaluation log: ${OUTPUT_DIR}/evaluation.log
Plots directory: ${PLOTS_DIR}/
Number of plots generated: $(ls -1 ${PLOTS_DIR}/*.png 2>/dev/null | wc -l)
EOF
    
else
    log "Error: No model file found after training"
    exit 1
fi

# Create a symlink to the latest run
LATEST_LINK="./result/mace/finetune_official/latest"
log "Creating symlink to latest run..."
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

log "Job completed successfully!"
log "Results are available in: ${OUTPUT_DIR}"
log "Latest results symlink: ${LATEST_LINK}"

# List all output files
log "Output files:"
find ${OUTPUT_DIR} -type f -exec ls -lh {} \;
