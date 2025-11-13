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

# Setup environment
conda activate mace_env 2>/dev/null || {
    conda create -y -n mace_env python=3.10
    conda activate mace_env
}

pip install --quiet numpy matplotlib ase scipy mdanalysis tidynamics

# =============================================
# CONFIGURATION
# =============================================

RESULTS_DIR="./result/mace/md/latest"
START_FRACTION=0.1          # Skip first 10% of trajectory for equilibration
MSD_TYPE="xyz"              # 3D diffusion analysis
USE_FFT=true                # Use FFT acceleration
TIME_STEP=0.0005            # Time step in ps (0.5 fs)
FIT_RANGE="0.3,0.8"         # Fitting range (30-80% of MSD curve)
PROTON_SELECTION="name H"   # Proton selection strategy
MIN_FIT_POINTS=10           # Minimum points for fitting

log "Configuration:"
log "  Results dir: ${RESULTS_DIR}"
log "  Start fraction: ${START_FRACTION}"
log "  MSD type: ${MSD_TYPE}"
log "  Time step: ${TIME_STEP} ps (= 0.5 fs)"
log "  Fit range: ${FIT_RANGE}"
log "  Proton selection: ${PROTON_SELECTION}"
log "  Min fit points: ${MIN_FIT_POINTS}"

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

# Extract proton indices if available
PROTON_INDICES_FILE="${RESULTS_DIR}/proton_indices.txt"

# Prepare FFT flag
FFT_FLAG=""
if [ "$USE_FFT" = true ]; then
    FFT_FLAG="--use_fft"
fi

log ""
log "========================================="
log "Running MSD Analysis"
log "========================================="

# Run analysis
if [ -f "$PROTON_INDICES_FILE" ]; then
    PROTON_INDICES=$(cat ${PROTON_INDICES_FILE})
    log "Found proton indices: ${PROTON_INDICES}"
    
    python ../../analysis/analyze_proton_diffusion.py \
        --traj_dir "${TRAJ_DIR}" \
        --pattern "${TRAJ_PATTERN}" \
        --start_fraction ${START_FRACTION} \
        --msd_type ${MSD_TYPE} \
        --time_step ${TIME_STEP} \
        --fit_range "${FIT_RANGE}" \
        --min_fit_points ${MIN_FIT_POINTS} \
        ${FFT_FLAG} \
        --proton_indices ${PROTON_INDICES} \
        --output_dir "${ANALYSIS_DIR}" \
        2>&1 | grep -v "it/s" | grep -v "%" | sed 's/\r//g' | tee /tmp/analysis_output.log
else
    log "Using default proton selection: ${PROTON_SELECTION}"
    
    python ../../analysis/analyze_proton_diffusion.py \
        --traj_dir "${TRAJ_DIR}" \
        --pattern "${TRAJ_PATTERN}" \
        --start_fraction ${START_FRACTION} \
        --msd_type ${MSD_TYPE} \
        --time_step ${TIME_STEP} \
        --fit_range "${FIT_RANGE}" \
        --min_fit_points ${MIN_FIT_POINTS} \
        ${FFT_FLAG} \
        --proton_selection "${PROTON_SELECTION}" \
        --output_dir "${ANALYSIS_DIR}" \
        2>&1 | grep -v "it/s" | grep -v "%" | sed 's/\r//g' | tee /tmp/analysis_output.log
fi

# Check if analysis was successful
if grep -q "Analysis complete!" /tmp/analysis_output.log 2>/dev/null; then
    log ""
    log "========================================="
    log "Analysis Results"
    log "========================================="
    
    # Display diffusion coefficients
    if [ -f "${ANALYSIS_DIR}/diffusion_data/diffusion_coefficients.txt" ]; then
        log ""
        log "Diffusion Coefficients:"
        log "-----------------------"
        while read line; do
            if [[ ! "$line" =~ ^# ]] && [[ ! -z "$line" ]]; then
                temp=$(echo "$line" | awk '{print $1}')
                d_value=$(echo "$line" | awk '{printf "%.2e", $2}')
                d_error=$(echo "$line" | awk '{printf "%.2e", $3}')
                r_squared=$(echo "$line" | awk '{printf "%.3f", $4}')
                log "  ${temp} K: D = ${d_value} ± ${d_error} cm²/s (R² = ${r_squared})"
            fi
        done < "${ANALYSIS_DIR}/diffusion_data/diffusion_coefficients.txt"
    fi
    
    # Display Arrhenius results if available
    if [ -f "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt" ]; then
        log ""
        log "Arrhenius Analysis:"
        log "-------------------"
        while IFS= read -r line; do
            if [[ "$line" =~ "Pre-exponential" ]] || [[ "$line" =~ "Activation energy" ]]; then
                log "  ${line}"
            fi
        done < "${ANALYSIS_DIR}/diffusion_data/arrhenius_parameters.txt"
    fi
    
else
    log ""
    log "========================================="
    log "Analysis Failed - Trying Fallback"
    log "========================================="
    
    # Simple fallback with mass-based selection
    python ../../analysis/analyze_proton_diffusion.py \
        --traj_dir "${TRAJ_DIR}" \
        --pattern "${TRAJ_PATTERN}" \
        --start_fraction ${START_FRACTION} \
        --msd_type ${MSD_TYPE} \
        --time_step ${TIME_STEP} \
        --fit_range "${FIT_RANGE}" \
        --min_fit_points ${MIN_FIT_POINTS} \
        --proton_selection "mass < 2.0" \
        --output_dir "${ANALYSIS_DIR}" \
        2>&1 | grep -v "it/s" | grep -v "%" | sed 's/\r//g' | tee /tmp/fallback_output.log
    
    if grep -q "Analysis complete!" /tmp/fallback_output.log 2>/dev/null; then
        log "Fallback analysis completed"
        
        # Display results from fallback
        if [ -f "${ANALYSIS_DIR}/diffusion_data/diffusion_coefficients.txt" ]; then
            log ""
            log "Diffusion Coefficients (Fallback):"
            log "---------------------------------"
            while read line; do
                if [[ ! "$line" =~ ^# ]] && [[ ! -z "$line" ]]; then
                    temp=$(echo "$line" | awk '{print $1}')
                    d_value=$(echo "$line" | awk '{printf "%.2e", $2}')
                    log "  ${temp} K: D = ${d_value} cm²/s"
                fi
            done < "${ANALYSIS_DIR}/diffusion_data/diffusion_coefficients.txt"
        fi
    else
        log "ERROR: Both primary and fallback analyses failed"
        log "Please check the trajectory files and analysis parameters"
    fi
fi

log ""
log "Full results saved in: ${ANALYSIS_DIR}/"
log "  - MSD plots: ${ANALYSIS_DIR}/msd_plots/"
log "  - Diffusion data: ${ANALYSIS_DIR}/diffusion_data/"
log "  - Summary: ${ANALYSIS_DIR}/analysis_summary.txt"

# Clean up temporary files
rm -f /tmp/analysis_output.log /tmp/fallback_output.log

log ""
log "========================================="
log "Analysis Script Finished"
log "========================================="
