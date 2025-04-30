#!/bin/bash
#$ -cwd                                
#$ -l node_o=1                          
#$ -l h_rt=12:00:00                    
#$ -N chgnet_md                  
#$ -j y                                
#$ -o chgnet_md_output.log            

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"; }
log "MD simulation job started on $(hostname)"

# Load environment
module load cuda/12.1.0 intel/2024.0.2 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup and activate conda environment
CONDA_ENV_NAME="chgnet_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    log "Creating new conda environment: ${CONDA_ENV_NAME}"
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
conda activate ${CONDA_ENV_NAME}

# Install dependencies
log "Installing required packages..."
pip install --upgrade pip
pip install chgnet matplotlib numpy ase pymatgen scikit-learn statsmodels scipy torch

# Set file paths and parameters
STRUCTURE_FILE="./structures/bzy.cif"  # Adjust this path as needed
MODEL_PATH="./finetuning_results/checkpoints/chgnet_finetuned.pth"  # Path to your finetuned model
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
MD_OUTPUT_DIR="./md_results_${TIMESTAMP}"
mkdir -p $MD_OUTPUT_DIR

# Run MD simulation with the finetuned model
log "Running MD simulation with the finetuned model"

python -u md_simulation.py \
    --structure-file $STRUCTURE_FILE \
    --model-path $MODEL_PATH \
    --ensemble nvt \
    --temperatures 800 1000 1200 \
    --timestep 0.5 \
    --n-steps 10000 \
    --n-protons 3 \
    --output-dir $MD_OUTPUT_DIR \
    --loginterval 10 \
    --use-device cuda

# Check if the simulation completed successfully
if [ $? -eq 0 ]; then
    log "MD simulation completed successfully"
    log "Results saved to: $MD_OUTPUT_DIR"
else
    log "ERROR: MD simulation failed with exit code $?"
fi

log "Job completed"