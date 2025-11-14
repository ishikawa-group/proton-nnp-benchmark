#!/bin/bash
#$ -cwd
#$ -l node_h=1
#$ -l h_rt=24:00:00
#$ -N mace_md_sim
#$ -j y
#$ -o mace_md_output.log

# logging function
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
conda activate ${CONDA_ENV_NAME} || {
    log "Creating conda environment..."
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
    conda activate ${CONDA_ENV_NAME}
    pip install numpy matplotlib ase torch scipy mdanalysis mace-torch
}

# Set threads
export OMP_NUM_THREADS=96

# =============================================
# Core Configuration
# =============================================

# Basic parameters
STRUCTURE_FILE="../../../../data/strcture/bzy.xyz"
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")

# Use unified result directory structure
BASE_RESULT_DIR="../../../../result/mace"
OUTPUT_DIR="${BASE_RESULT_DIR}/md/${TIMESTAMP}"
TRAJ_DIR="${OUTPUT_DIR}/trajectories"
DEVICE="cuda"

# MD parameters
TIME_STEPS=1000
TIME_STEP=0.0005
SAVE_INTERVAL=100
TEMP_RANGE="500,750,1000,1250"

# Model selection
MODEL_TYPE="finetuned"  # "pretrained" or "finetuned"
FINETUNED_MODEL="${BASE_RESULT_DIR}/finetune/latest/model/MACE_finetuned.model"
PRETRAINED_MODEL="../../mace_pretrain_model/mace-mpa-0-medium.model"

if [ "${MODEL_TYPE}" = "finetuned" ] && [ -f "${FINETUNED_MODEL}" ]; then
    MODEL_PATH="${FINETUNED_MODEL}"
    log "Using finetuned model"
else
    MODEL_PATH="${PRETRAINED_MODEL}"
    log "Using pretrained model"
fi

# =============================================
# Run MD Simulation
# =============================================

mkdir -p ${OUTPUT_DIR} ${TRAJ_DIR}

log "Starting temperature scan MD: ${TEMP_RANGE}"

python ../../md/mace_md.py \
    --structure ${STRUCTURE_FILE} \
    --model ${MODEL_PATH} \
    --temperature_scan \
    --temp_range ${TEMP_RANGE} \
    --time ${TIME_STEPS} \
    --time_step ${TIME_STEP} \
    --save_interval ${SAVE_INTERVAL} \
    --n_protons 0 \
    --opt_method FIRE \
    --opt_steps 200 \
    --opt_fmax 0.1 \
    --output_dir ${OUTPUT_DIR} \
    --device ${DEVICE} \
    2>&1 | tee ${OUTPUT_DIR}/md_simulation.log

if [ $? -ne 0 ]; then
    log "ERROR: MD simulation failed"
    exit 1
fi

log "MD simulation completed"

# Create latest symlink
LATEST_LINK="${BASE_RESULT_DIR}/md/latest"
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

# =============================================
# Run Proton Diffusion Analysis
# =============================================

log "Starting proton diffusion analysis..."

ANALYSIS_DIR="${OUTPUT_DIR}/diffusion_analysis"
mkdir -p ${ANALYSIS_DIR}

python ../../analysis/analyze_proton_diffusion.py \
    --traj_dir "${OUTPUT_DIR}/trajectories" \
    --pattern "md_*K.xyz" \
    --proton_selection "name H" \
    --start_fraction 0.1 \
    --msd_type xyz \
    --time_step ${TIME_STEP} \
    --fit_range "0.3,0.8" \
    --use_fft \
    --output_dir "${ANALYSIS_DIR}" \
    2>&1 | tee ${OUTPUT_DIR}/diffusion_analysis.log

if [ $? -eq 0 ]; then
    log "Analysis completed successfully"
    
    # Copy key results
    if [ -f "${ANALYSIS_DIR}/data/arrhenius_plot.png" ]; then
        cp "${ANALYSIS_DIR}/data/arrhenius_plot.png" "${OUTPUT_DIR}/"
    fi
else
    log "WARNING: Diffusion analysis failed"
fi

# =============================================
# Generate Summary
# =============================================

TOTAL_TIME_PS=$(echo "${TIME_STEPS} * ${TIME_STEP} / 1000" | bc)

echo "MACE MD Simulation Results" > "${OUTPUT_DIR}/summary.txt"
echo "=========================" >> "${OUTPUT_DIR}/summary.txt"
echo "Date: $(date)" >> "${OUTPUT_DIR}/summary.txt"
echo "Model: ${MODEL_PATH}" >> "${OUTPUT_DIR}/summary.txt"
echo "Temperature range: ${TEMP_RANGE} K" >> "${OUTPUT_DIR}/summary.txt"
echo "Total simulation time: ${TOTAL_TIME_PS} ps" >> "${OUTPUT_DIR}/summary.txt"
echo "" >> "${OUTPUT_DIR}/summary.txt"

# Extract activation energy if available
if [ -f "${ANALYSIS_DIR}/data/arrhenius_parameters.txt" ]; then
    grep "Activation energy" "${ANALYSIS_DIR}/data/arrhenius_parameters.txt" >> "${OUTPUT_DIR}/summary.txt"
fi

log "Job completed! Results saved in: ${OUTPUT_DIR}"
