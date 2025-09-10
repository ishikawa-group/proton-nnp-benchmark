#!/bin/bash
#$ -cwd
#$ -l node_h=1
#$ -l h_rt=24:00:00
#$ -N mattersim_md_sim
#$ -j y
#$ -o mattersim_md_output.log

# Simple logging function
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" 
}

log "Job started on $(hostname)"

# Load required modules
log "Loading modules..."
module load cuda/12.1.0
module load miniconda/24.1.2

# Initialize conda
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup conda environment
CONDA_ENV_NAME="mattersim_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    log "Creating conda environment ${CONDA_ENV_NAME}..."
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
log "Activating conda environment ${CONDA_ENV_NAME}..."
conda activate ${CONDA_ENV_NAME}

# Install dependencies
log "Installing dependencies..."
pip install numpy matplotlib ase torch scipy
pip install mattersim  # Install MatterSim package

# Set OpenMP threads
export OMP_NUM_THREADS=96
log "Set OMP_NUM_THREADS=${OMP_NUM_THREADS}"

# =============================================
# Configuration parameters
# =============================================

STRUCTURE_FILE="structure/bzy.cif"
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./md_results/${TIMESTAMP}"
DEVICE="cuda"

# MD parameters
TIME_STEPS=2000
TIME_STEP=0.5               # 0.5 fs
SAVE_INTERVAL=100           # Save every 100 steps
FRICTION=0.5                # Friction coefficient
N_PROTONS=0                 # Number of protons to add

# Temperature settings
TEMP_MODE="scan"            # "single" or "scan"
SINGLE_TEMP=800
TEMP_RANGE="400,550,700,850,1000"

# Model selection
MODEL_TYPE="finetuned"      # "pretrained" or "finetuned"
PRETRAIN_MODEL_PATH="./pretrained_models/mattersim-v1.0.0-5M.pth"

# Determine model path
if [ "${MODEL_TYPE}" = "finetuned" ]; then
    LATEST_DIR="./mattersim_results/latest"
    if [ -f "${LATEST_DIR}/best_model.pth" ]; then
        MODEL_PATH="${LATEST_DIR}/best_model.pth"
    elif [ -f "${LATEST_DIR}/final_model.pth" ]; then
        MODEL_PATH="${LATEST_DIR}/final_model.pth"
    else
        log "WARNING: No finetuned model found. Using pretrained model."
        MODEL_PATH="${PRETRAIN_MODEL_PATH}"
    fi
else
    MODEL_PATH="${PRETRAIN_MODEL_PATH}"
fi

log "Configuration:"
log "  Structure: ${STRUCTURE_FILE}"
log "  Model: ${MODEL_PATH}"
log "  Output: ${OUTPUT_DIR}"
log "  Temperature mode: ${TEMP_MODE}"
log "  MD steps: ${TIME_STEPS}"
log "  Time step: ${TIME_STEP} fs"

# Create output directory
mkdir -p ${OUTPUT_DIR}

# =============================================
# Run MD simulation
# =============================================

if [ "${TEMP_MODE}" = "single" ]; then
    log "Starting single temperature MD at ${SINGLE_TEMP}K..."
    
    python mattersim_md.py \
        --structure ${STRUCTURE_FILE} \
        --model ${MODEL_PATH} \
        --temperature ${SINGLE_TEMP} \
        --md_steps ${TIME_STEPS} \
        --time_step ${TIME_STEP} \
        --save_interval ${SAVE_INTERVAL} \
        --friction ${FRICTION} \
        --n_protons ${N_PROTONS} \
        --output_dir ${OUTPUT_DIR} \
        --device ${DEVICE}
else
    log "Starting temperature scan: ${TEMP_RANGE}..."
    
    python mattersim_md.py \
        --structure ${STRUCTURE_FILE} \
        --model ${MODEL_PATH} \
        --temperature_scan \
        --temp_range ${TEMP_RANGE} \
        --md_steps ${TIME_STEPS} \
        --time_step ${TIME_STEP} \
        --save_interval ${SAVE_INTERVAL} \
        --friction ${FRICTION} \
        --n_protons ${N_PROTONS} \
        --output_dir ${OUTPUT_DIR} \
        --device ${DEVICE}
fi

if [ $? -eq 0 ]; then
    log "MD simulation completed successfully"
else
    log "ERROR: MD simulation failed"
    exit 1
fi

# Create symlink to latest run
LATEST_LINK="./mattersim_md_results/latest"
mkdir -p ./mattersim_md_results
rm -f ${LATEST_LINK}
ln -s ../${OUTPUT_DIR} ${LATEST_LINK}
log "Created symlink: ${LATEST_LINK} -> ${OUTPUT_DIR}"

# =============================================
# Run proton diffusion analysis (ASE version)
# =============================================

log "Starting proton diffusion analysis (ASE version)..."

ANALYSIS_DIR="${OUTPUT_DIR}/diffusion_analysis"
mkdir -p ${ANALYSIS_DIR}

# Convert time step from fs to ps for analysis
# Use awk instead of bc for better compatibility
TIME_STEP_PS=$(awk "BEGIN {printf \"%.4f\", ${TIME_STEP} / 1000}")
log "Time step for analysis: ${TIME_STEP_PS} ps (converted from ${TIME_STEP} fs)"

# Check if conversion worked
if [ -z "$TIME_STEP_PS" ] || [ "$TIME_STEP_PS" = "0" ] || [ "$TIME_STEP_PS" = "0.0000" ]; then
    log "WARNING: Time step conversion failed, using default 0.0005 ps"
    TIME_STEP_PS="0.0005"
fi

# Run ASE-based analysis
python analyze_proton_diffusion_ase.py \
    --traj_dir "${OUTPUT_DIR}/trajectories" \
    --pattern "md_*K.xyz" \
    --time_step ${TIME_STEP_PS} \
    --start_fraction 0.1 \
    --fit_range "0.3,0.8" \
    --output_dir "${ANALYSIS_DIR}"

if [ $? -eq 0 ]; then
    log "Diffusion analysis completed successfully"
    
    # Copy key results to main directory
    if [ -f "${ANALYSIS_DIR}/diffusion_data/arrhenius_plot.png" ]; then
        cp "${ANALYSIS_DIR}/diffusion_data/arrhenius_plot.png" "${OUTPUT_DIR}/"
        log "Copied Arrhenius plot to main directory"
    fi
    
    # Extract activation energy for summary
    if [ -f "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt" ]; then
        EA_LINE=$(grep "^Ea = " "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt" | head -n1)
        log "Results: ${EA_LINE}"
    fi
else
    log "WARNING: Diffusion analysis failed"
fi

# =============================================
# Generate final summary
# =============================================

cat > "${OUTPUT_DIR}/run_summary.txt" << EOF
MatterSim MD Simulation Summary
===============================
Date: $(date)
Hostname: $(hostname)

Configuration:
- Structure: ${STRUCTURE_FILE}
- Model: ${MODEL_PATH}
- Temperature: ${TEMP_RANGE} K
- MD steps: ${TIME_STEPS}
- Time step: ${TIME_STEP} fs
- Total time: $(echo "scale=2; ${TIME_STEPS} * ${TIME_STEP} / 1000" | bc) ps

Results:
- Output directory: ${OUTPUT_DIR}
- Analysis directory: ${ANALYSIS_DIR}
EOF

if [ -f "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt" ]; then
    echo "" >> "${OUTPUT_DIR}/run_summary.txt"
    echo "Arrhenius Parameters:" >> "${OUTPUT_DIR}/run_summary.txt"
    cat "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt" >> "${OUTPUT_DIR}/run_summary.txt"
fi

log "Summary saved to: ${OUTPUT_DIR}/run_summary.txt"
log "Job completed successfully!"
