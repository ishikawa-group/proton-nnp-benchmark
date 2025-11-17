#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=04:00:00
#$ -N mace_diffusion
#$ -j y
#$ -o mace_diffusion.log

log() {
    echo "[$(date '+%H:%M:%S')] $1" 
}

log "MACE diffusion analysis started"

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup conda environment
CONDA_ENV_NAME="mace_env"
conda activate ${CONDA_ENV_NAME} || {
    log "Creating conda environment..."
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
    conda activate ${CONDA_ENV_NAME}
    pip install numpy matplotlib ase scipy mdanalysis
}

# =============================================
# CONFIGURATION
# =============================================

# Use unified result directory structure
BASE_RESULT_DIR="../../../../result/mace"
RESULTS_DIR="${BASE_RESULT_DIR}/md/latest"
TIME_STEP=0.5  # in fs

log "Configuration:"
log "  Results dir: ${RESULTS_DIR}"
log "  Time step: ${TIME_STEP} fs"

# =============================================
# RUN ANALYSIS
# =============================================

# Find trajectory directory
TRAJ_DIR="${RESULTS_DIR}/trajectories"
if [ ! -d "${TRAJ_DIR}" ]; then
    log "ERROR: Trajectories directory not found: ${TRAJ_DIR}"
    exit 1
fi

# Find trajectory pattern
if ls ${TRAJ_DIR}/*.xyz 1>/dev/null 2>&1; then
    TRAJ_PATTERN="md_*K.xyz"
elif ls ${TRAJ_DIR}/*.traj 1>/dev/null 2>&1; then
    TRAJ_PATTERN="md_*K.traj"
else
    log "ERROR: No trajectory files found"
    exit 1
fi

# Create analysis output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ANALYSIS_DIR="${RESULTS_DIR}/diffusion_analysis_${TIMESTAMP}"
mkdir -p ${ANALYSIS_DIR}

log ""
log "========================================="
log "Running Diffusion Analysis"
log "========================================="

# Run analysis using simplified script
python ../../analysis/analyze_proton_diffusion.py \
    --traj_dir "${TRAJ_DIR}" \
    --pattern "${TRAJ_PATTERN}" \
    --time_step ${TIME_STEP} \
    2>&1 | tee ${ANALYSIS_DIR}/diffusion_analysis.log

# Check analysis results and display summary
if [ $? -eq 0 ]; then
    log "Analysis completed successfully"
    
    # Show diffusion coefficients if available
    RESULTS_FILE="${ANALYSIS_DIR}/diffusion_analysis/data/diffusion_results.txt"
    if [ -f "${RESULTS_FILE}" ]; then
        log ""
        log "Diffusion Coefficients:"
        while read line; do
            if [[ ! "$line" =~ ^# ]] && [[ ! -z "$line" ]]; then
                temp=$(echo "$line" | awk '{print $1}')
                d_value=$(echo "$line" | awk '{printf "%.2e", $2}')
                log "  ${temp}K: ${d_value} cm²/s"
            fi
        done < "${RESULTS_FILE}"
    fi
    
    # Show activation energy if available
    ARRHENIUS_FILE="${ANALYSIS_DIR}/diffusion_analysis/data/arrhenius_parameters.txt"
    if [ -f "${ARRHENIUS_FILE}" ] && grep -q "Activation energy" "${ARRHENIUS_FILE}"; then
        ea_line=$(grep "Activation energy" "${ARRHENIUS_FILE}")
        log "  ${ea_line}"
    fi
else
    log "ERROR: Analysis failed"
    exit 1
fi

log ""
log "Full results saved in: ${ANALYSIS_DIR}/"
log "  - Analysis log: ${ANALYSIS_DIR}/diffusion_analysis.log"
log "  - MSD plots: ${ANALYSIS_DIR}/diffusion_analysis/data/"
log "  - Diffusion data: ${ANALYSIS_DIR}/diffusion_analysis/data/"

log ""
log "========================================="
log "Analysis Script Finished"
log "========================================="
