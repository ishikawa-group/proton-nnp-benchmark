#!/bin/bash
#$ -cwd                                # Use the current working directory
#$ -l node_h=1                          # Request 1 GPU resource
#$ -l h_rt=24:00:00                    # Set the job runtime to 24 hours
#$ -N mace_md_sim                      # Set the job name
#$ -j y                                # Merge error output into standard output
#$ -o mace_ft_md_output.log               # Save job output to a file

# logging
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" 
}

# =============================================
# CONFIGURATION
# =============================================

# Paths
STRUCTURE_FILE="structure/bzy.cif"
MODEL_TYPE="finetuned"  # "finetuned" or "pretrained"

# MD parameters
TIME_STEPS=200000
TIME_STEP=0.5
SAVE_INTERVAL=100
N_PROTONS=0

# Temperature
TEMP_MODE="scan"  # "single" or "scan"
SINGLE_TEMP=800
TEMP_RANGE="400,550,700,850,1000"

# Analysis
START_FRACTION=0.1
FIT_RANGE="0.1,0.9"

# =============================================
# SETUP
# =============================================

log "Starting MACE MD pipeline"

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup environment
CONDA_ENV="mace_env"
if ! conda info --envs | grep -q ${CONDA_ENV}; then
    conda create -y -n ${CONDA_ENV} python=3.10
fi
conda activate ${CONDA_ENV}

# Install dependencies
pip install --quiet --upgrade mace-torch matplotlib numpy ase scipy mdanalysis networkx

export OMP_NUM_THREADS=96
DEVICE="cuda"

# Output directory
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./md_results/${TIMESTAMP}"
mkdir -p ${OUTPUT_DIR}

# =============================================
# MODEL SELECTION
# =============================================

if [ "${MODEL_TYPE}" = "finetuned" ]; then
    MODEL_PATH=$(find ./mace_results/latest/MACE_models -name "*.model" -o -name "*.pt" 2>/dev/null | head -1)
    if [ -z "$MODEL_PATH" ]; then
        log "ERROR: No finetuned model found"
        exit 1
    fi
else
    MODEL_PATH="./mace_pretrain_model/mace-mpa-0-medium.model"
fi

log "Using model: ${MODEL_PATH}"

# =============================================
# RUN MD SIMULATION
# =============================================

log "Running MD simulation..."

MD_CMD="python mace_md.py \
    --structure ${STRUCTURE_FILE} \
    --model ${MODEL_PATH} \
    --time ${TIME_STEPS} \
    --time_step ${TIME_STEP} \
    --save_interval ${SAVE_INTERVAL} \
    --n_protons ${N_PROTONS} \
    --output_dir ${OUTPUT_DIR} \
    --device ${DEVICE}"

if [ "${TEMP_MODE}" = "scan" ]; then
    MD_CMD="${MD_CMD} --temperature_scan --temp_range ${TEMP_RANGE}"
else
    MD_CMD="${MD_CMD} --temperature ${SINGLE_TEMP}"
fi

eval ${MD_CMD}

if [ $? -ne 0 ]; then
    log "ERROR: MD simulation failed"
    exit 1
fi

# Create symlink
rm -f ./md_results/latest
ln -s ${TIMESTAMP} ./md_results/latest

# =============================================
# DIFFUSION ANALYSIS
# =============================================

log "Running diffusion analysis..."

TRAJ_DIR="${OUTPUT_DIR}/trajectories"
ANALYSIS_DIR="${OUTPUT_DIR}/diffusion_analysis"

if [ "${TEMP_MODE}" = "scan" ]; then
    PATTERN="md_*K.traj"
else
    PATTERN="md_${SINGLE_TEMP}K.traj"
fi

python analyze_proton_diffusion.py \
    --traj_dir "${TRAJ_DIR}" \
    --pattern "${PATTERN}" \
    --start_fraction ${START_FRACTION} \
    --fit_range ${FIT_RANGE} \
    --time_step ${TIME_STEP} \
    --output_dir "${ANALYSIS_DIR}" \
    --use_fft

if [ $? -eq 0 ]; then
    log "Diffusion analysis completed"
    
    # Extract activation energy for logging
    if [ -f "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt" ]; then
        EA=$(grep "Activation energy Ea" "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt" | grep -oE "[0-9]+\.[0-9]+" | head -1)
        log "Activation energy: ${EA} eV"
    fi
fi

# =============================================
# MICROSCOPIC TRANSPORT ANALYSIS
# =============================================

MICRO_SCRIPT="../../scripts/analysis/microscopic_transport_analysis.py"

if [ -f "${MICRO_SCRIPT}" ]; then
    log "Running microscopic transport analysis..."
    
    MICRO_DIR="${OUTPUT_DIR}/microscopic_analysis"
    
    if [ "${TEMP_MODE}" = "scan" ]; then
        for TEMP in ${TEMP_RANGE//,/ }; do
            if [ -f "${TRAJ_DIR}/md_${TEMP}K.traj" ]; then
                log "Analyzing ${TEMP}K..."
                python ${MICRO_SCRIPT} \
                    "${TRAJ_DIR}/md_${TEMP}K.traj" \
                    ${TEMP} \
                    --timestep ${TIME_STEP} \
                    --start-fraction ${START_FRACTION} \
                    --output "${MICRO_DIR}/${TEMP}K"
            fi
        done
    else
        python ${MICRO_SCRIPT} \
            "${TRAJ_DIR}/md_${SINGLE_TEMP}K.traj" \
            ${SINGLE_TEMP} \
            --timestep ${TIME_STEP} \
            --start-fraction ${START_FRACTION} \
            --output "${MICRO_DIR}"
    fi
    
    log "Microscopic analysis completed"
fi

# =============================================
# COMPLETION
# =============================================

log "Pipeline completed!"
log "Results: ${OUTPUT_DIR}"
log "  - Trajectories: ${TRAJ_DIR}/"
log "  - Diffusion: ${ANALYSIS_DIR}/"
if [ -d "${MICRO_DIR}" ]; then
    log "  - Microscopic: ${MICRO_DIR}/"
fi
