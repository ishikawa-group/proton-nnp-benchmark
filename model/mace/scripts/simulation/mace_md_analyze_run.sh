#!/bin/bash
#$ -cwd                                # Use the current working directory
#$ -l node_h=1                          # Request 1 GPU resource
#$ -l h_rt=24:00:00                    # Set the job runtime to 24 hours
#$ -N mace_md_sim                      # Set the job name
#$ -j y                                # Merge error output into standard output
#$ -o mace_ft_md_output.log            # Save job output to a file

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
pip install numpy matplotlib ase torch
pip install scipy mdanalysis tidynamics  # Required for diffusion analysis
pip install mace-torch  # Install MACE package

# Set OpenMP threads
export OMP_NUM_THREADS=96
log "Set OMP_NUM_THREADS=${OMP_NUM_THREADS}"

# Configuration parameters
STRUCTURE_FILE="structure/bzy.cif"
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./mace_md_results/${TIMESTAMP}"
DEVICE="cuda"
OPT_METHOD="FIRE"
OPT_STEPS=200
OPT_FMAX=0.1

# MD parameters
TIME_STEPS=1100000
TIME_STEP=0.5
SAVE_INTERVAL=100
FRICTION=0.01
N_PROTONS=0

# Temperature settings
TEMP_MODE="single"  # "single" or "scan"
SINGLE_TEMP=1000
TEMP_RANGE="400,550,700,850,1000"

# Diffusion analysis parameters
START_FRACTION=0.1  # Skip first 10% of trajectory
MSD_TYPE="xyz"
USE_FFT=true

# =============================================
# Model Selection
# =============================================

MODEL_TYPE="finetuned"  # "pretrained" or "finetuned"
PRETRAIN_MODEL_PATH="./pretrained_models/2023-08-14-mace-universal.model"  # Default pretrained model path

# Determine which model to use
if [ "${MODEL_TYPE}" = "finetuned" ]; then
    # Look for finetuned MACE models in the results directory
    LATEST_DIR="./result/mace/finetuning/latest"
    FINETUNE_DIR="./mace_finetune_results/latest"
    BEST_MODEL="${LATEST_DIR}/best_model.pth"
    FINAL_MODEL="${LATEST_DIR}/final_model.pth"
    CHECKPOINT_MODEL="${LATEST_DIR}/checkpoint.pth"
    
    # Alternative locations
    ALT_BEST="${FINETUNE_DIR}/best_model.pth"
    ALT_FINAL="${FINETUNE_DIR}/final_model.pth"
    ALT_CHECKPOINT="${FINETUNE_DIR}/checkpoint.pth"
    
    if [ -f "${BEST_MODEL}" ]; then
        MODEL_PATH="${BEST_MODEL}"
        log "Using finetuned MACE model (best): ${MODEL_PATH}"
    elif [ -f "${FINAL_MODEL}" ]; then
        MODEL_PATH="${FINAL_MODEL}"
        log "Using finetuned MACE model (final): ${MODEL_PATH}"
    elif [ -f "${CHECKPOINT_MODEL}" ]; then
        MODEL_PATH="${CHECKPOINT_MODEL}"
        log "Using finetuned MACE model (checkpoint): ${MODEL_PATH}"
    elif [ -f "${ALT_BEST}" ]; then
        MODEL_PATH="${ALT_BEST}"
        log "Using finetuned MACE model (best - alt location): ${MODEL_PATH}"
    elif [ -f "${ALT_FINAL}" ]; then
        MODEL_PATH="${ALT_FINAL}"
        log "Using finetuned MACE model (final - alt location): ${MODEL_PATH}"
    elif [ -f "${ALT_CHECKPOINT}" ]; then
        MODEL_PATH="${ALT_CHECKPOINT}"
        log "Using finetuned MACE model (checkpoint - alt location): ${MODEL_PATH}"
    else
        log "WARNING: No finetuned model found. Switching to pretrained model."
        MODEL_TYPE="pretrained"
    fi
fi

# If using pretrained model or fallback
if [ "${MODEL_TYPE}" = "pretrained" ]; then
    MODEL_PATH="${PRETRAIN_MODEL_PATH}"
    log "Using pretrained MACE model: ${MODEL_PATH}"
fi

# Calculate save frequency in time units
SAVE_TIME_FS=$(echo "${TIME_STEP} * ${SAVE_INTERVAL}" | bc)
TOTAL_TIME_PS=$(echo "${TIME_STEPS} * ${TIME_STEP} / 1000" | bc)

log "Simulation configuration:"
log "  Structure: ${STRUCTURE_FILE}"
log "  Model type: ${MODEL_TYPE}"
log "  Model path: ${MODEL_PATH}"
log "  Output directory: ${OUTPUT_DIR}"
log "  Temperature mode: ${TEMP_MODE}"
log "  MD steps: ${TIME_STEPS}"
log "  Time step: ${TIME_STEP} fs"
log "  Save interval: ${SAVE_INTERVAL} steps (every ${SAVE_TIME_FS} fs)"
log "  Friction: ${FRICTION} ps^-1"
log "  Total simulation time: ${TOTAL_TIME_PS} ps"
log "  Device: ${DEVICE}"

# Create output directory
log "Creating output directory: ${OUTPUT_DIR}"
mkdir -p ${OUTPUT_DIR}

# Navigate to project root for proper path resolution
cd /Users/brian/Documents/proton-nnp-benchmark

# Run the appropriate MD simulation based on temperature mode
if [ "${TEMP_MODE}" = "single" ]; then
    log "Starting single temperature MD simulation at ${SINGLE_TEMP}K..."
    
    python model/mace/md/mace_md.py \
        --structure ${STRUCTURE_FILE} \
        --model ${MODEL_PATH} \
        --temperature ${SINGLE_TEMP} \
        --time ${TIME_STEPS} \
        --time_step ${TIME_STEP} \
        --save_interval ${SAVE_INTERVAL} \
        --n_protons ${N_PROTONS} \
        --opt_method ${OPT_METHOD} \
        --opt_steps ${OPT_STEPS} \
        --opt_fmax ${OPT_FMAX} \
        --output_dir ${OUTPUT_DIR} \
        --device ${DEVICE}
else
    log "Starting temperature scan over range: ${TEMP_RANGE}..."
    
    python model/mace/md/mace_md.py \
        --structure ${STRUCTURE_FILE} \
        --model ${MODEL_PATH} \
        --temperature_scan \
        --temp_range ${TEMP_RANGE} \
        --time ${TIME_STEPS} \
        --time_step ${TIME_STEP} \
        --save_interval ${SAVE_INTERVAL} \
        --n_protons ${N_PROTONS} \
        --opt_method ${OPT_METHOD} \
        --opt_steps ${OPT_STEPS} \
        --opt_fmax ${OPT_FMAX} \
        --output_dir ${OUTPUT_DIR} \
        --device ${DEVICE}
fi

# Check exit status
if [ $? -eq 0 ]; then
    log "MD simulation completed successfully"
else
    log "ERROR: MD simulation failed"
    exit 1
fi

# Create a symlink to the latest run for easy access
LATEST_LINK="./mace_md_results/latest"
log "Creating symlink to latest run at ${LATEST_LINK}"
mkdir -p ./mace_md_results
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

# Save proton indices for analysis - extract from MACE logs
PROTON_INDICES_FILE="${OUTPUT_DIR}/proton_indices.txt"
log "Attempting to extract proton indices from MD logs..."

# Check if proton indices file already exists (created by mace_md.py)
if [ -f "${PROTON_INDICES_FILE}" ]; then
    PROTON_INDICES=$(cat "${PROTON_INDICES_FILE}")
    log "Found proton indices file: ${PROTON_INDICES}"
else
    # Try to find proton indices from MACE log files
    LOG_FILES=("${OUTPUT_DIR}/mace_md.log" "${OUTPUT_DIR}/log.txt" "${OUTPUT_DIR}/mace_md_output.log")
    
    PROTON_INDICES=""
    for LOG_FILE in "${LOG_FILES[@]}"; do
        if [ -f "$LOG_FILE" ]; then
            # Look for "Proton indices:" line
            INDICES_LINE=$(grep -A1 "Proton indices:" "$LOG_FILE" | tail -n1)
            if [[ ! -z "$INDICES_LINE" ]]; then
                PROTON_INDICES=$(echo $INDICES_LINE | grep -o '[0-9]\+' | tr '\n' ' ' | sed 's/ $//')
                log "Found proton indices from log: ${PROTON_INDICES}"
                break
            fi
            
            # Alternative: look for "Added proton" messages
            ADDED_LINES=$(grep "Added proton" "$LOG_FILE")
            if [[ ! -z "$ADDED_LINES" ]]; then
                # Extract initial atom count
                INITIAL_COUNT=$(grep "Structure contains" "$LOG_FILE" | head -n1 | grep -o '[0-9]\+ atoms' | grep -o '[0-9]\+')
                if [[ ! -z "$INITIAL_COUNT" ]]; then
                    # Calculate proton indices
                    INDICES=()
                    for ((i=0; i<N_PROTONS; i++)); do
                        INDICES+=($((INITIAL_COUNT + i)))
                    done
                    PROTON_INDICES=$(echo "${INDICES[@]}")
                    log "Calculated proton indices: ${PROTON_INDICES}"
                    echo "$PROTON_INDICES" > "$PROTON_INDICES_FILE"
                    break
                fi
            fi
        fi
    done
fi

# =============================================
# Run proton diffusion analysis
# =============================================

log "Starting proton diffusion analysis..."

# Create directory for analysis results
ANALYSIS_DIR="${OUTPUT_DIR}/diffusion_analysis"
mkdir -p ${ANALYSIS_DIR}

# Determine proton selection strategy
PROTON_SELECTION="name H"  # Default selection

# If we have specific indices, use them
if [[ ! -z "$PROTON_INDICES" ]]; then
    # Convert space-separated indices to comma-separated for MDAnalysis
    PROTON_INDICES_COMMA=$(echo "$PROTON_INDICES" | tr ' ' ',')
    PROTON_SELECTION="index ${PROTON_INDICES_COMMA}"
    log "Using proton selection: ${PROTON_SELECTION}"
else
    log "Using default proton selection: ${PROTON_SELECTION}"
fi

# Determine trajectory pattern based on temperature mode
if [ "${TEMP_MODE}" = "single" ]; then
    TRAJ_PATTERN="md_${SINGLE_TEMP}K.xyz"
    log "Using trajectory pattern: ${TRAJ_PATTERN}"
else
    TRAJ_PATTERN="md_*K.xyz"
    log "Using trajectory pattern: ${TRAJ_PATTERN}"
fi

# Prepare FFT flag
FFT_FLAG=""
if [ "$USE_FFT" = true ]; then
    FFT_FLAG="--use_fft"
    log "Using FFT acceleration for MSD calculation"
fi

# Run the unified analysis script
log "Running proton diffusion analysis with MACE approach"

python model/mace/analysis/analyze_proton_diffusion.py \
    --traj_dir "${OUTPUT_DIR}/trajectories" \
    --pattern "${TRAJ_PATTERN}" \
    --proton_selection "${PROTON_SELECTION}" \
    --start_fraction ${START_FRACTION} \
    --msd_type ${MSD_TYPE} \
    --time_step ${TIME_STEP} \
    --fit_range "0.3,0.8" \
    ${FFT_FLAG} \
    --output_dir "${ANALYSIS_DIR}"

# Check analysis exit status
if [ $? -eq 0 ]; then
    log "Proton diffusion analysis completed successfully"
    log "Analysis results are available in: ${ANALYSIS_DIR}"
    
    # Create a copy of the Arrhenius plot in the main results directory for easy access
    if [ -f "${ANALYSIS_DIR}/data/arrhenius_plot.png" ]; then
        cp "${ANALYSIS_DIR}/data/arrhenius_plot.png" "${OUTPUT_DIR}/arrhenius_plot.png"
        log "Arrhenius plot copied to ${OUTPUT_DIR}/arrhenius_plot.png"
    fi
    
    # Create a text summary with the activation energy
    if [ -f "${ANALYSIS_DIR}/data/arrhenius_parameters.txt" ]; then
        EA_VALUE=$(grep "Activation energy" "${ANALYSIS_DIR}/data/arrhenius_parameters.txt" | head -n1 | grep -o '[0-9]\+\.[0-9]\+' | head -n1)
        if [[ ! -z "$EA_VALUE" ]]; then
            echo "MACE MD Simulation Results" > "${OUTPUT_DIR}/summary.txt"
            echo "==========================" >> "${OUTPUT_DIR}/summary.txt"
            echo "Date: $(date)" >> "${OUTPUT_DIR}/summary.txt"
            echo "Model Type: ${MODEL_TYPE}" >> "${OUTPUT_DIR}/summary.txt"
            echo "Model Path: ${MODEL_PATH}" >> "${OUTPUT_DIR}/summary.txt"
            echo "Temperature Range: ${TEMP_RANGE}" >> "${OUTPUT_DIR}/summary.txt"
            echo "Time Step: ${TIME_STEP} fs" >> "${OUTPUT_DIR}/summary.txt"
            echo "Save Interval: ${SAVE_INTERVAL} steps" >> "${OUTPUT_DIR}/summary.txt"
            echo "Friction: ${FRICTION} ps^-1" >> "${OUTPUT_DIR}/summary.txt"
            echo "Total Steps: ${TIME_STEPS}" >> "${OUTPUT_DIR}/summary.txt"
            echo "Total Time: ${TOTAL_TIME_PS} ps" >> "${OUTPUT_DIR}/summary.txt"
            echo "Proton Activation Energy: ${EA_VALUE} eV" >> "${OUTPUT_DIR}/summary.txt"
            echo "Start Fraction: ${START_FRACTION} (skip first 10%)" >> "${OUTPUT_DIR}/summary.txt"
            echo "MSD Type: ${MSD_TYPE}" >> "${OUTPUT_DIR}/summary.txt"
            echo "" >> "${OUTPUT_DIR}/summary.txt"
            echo "See full results in: ${ANALYSIS_DIR}/data/" >> "${OUTPUT_DIR}/summary.txt"
            
            log "Summary file created: ${OUTPUT_DIR}/summary.txt"
        fi
    fi
    
else
    log "First analysis attempt failed, trying with fallback strategies"
    
    # Try different proton selection strategies (MACE style fallbacks)
    FALLBACK_SELECTIONS=(
        "name H*"
        "type H*" 
        "mass < 2.0"
        "element H"
    )
    
    for FALLBACK_SEL in "${FALLBACK_SELECTIONS[@]}"; do
        log "Trying fallback selection: ${FALLBACK_SEL}"
        
        python model/mace/analysis/analyze_proton_diffusion.py \
            --traj_dir "${OUTPUT_DIR}/trajectories" \
            --pattern "${TRAJ_PATTERN}" \
            --proton_selection "${FALLBACK_SEL}" \
            --start_fraction ${START_FRACTION} \
            --msd_type ${MSD_TYPE} \
            --time_step ${TIME_STEP} \
            --fit_range "0.3,0.8" \
            ${FFT_FLAG} \
            --output_dir "${ANALYSIS_DIR}"
            
        if [ $? -eq 0 ]; then
            log "Proton diffusion analysis completed with fallback selection: ${FALLBACK_SEL}"
            break
        fi
    done
    
    if [ $? -ne 0 ]; then
        log "ERROR: Proton diffusion analysis failed with all selection methods"
    fi
fi

# =============================================
# Generate summary report
# =============================================

REPORT_FILE="${OUTPUT_DIR}/analysis_summary.md"
log "Generating analysis summary report: ${REPORT_FILE}"

{
    echo "# MACE MD Proton Diffusion Analysis Summary"
    echo ""
    echo "## Simulation Parameters"
    echo ""
    echo "- **Structure:** ${STRUCTURE_FILE}"
    echo "- **Model type:** ${MODEL_TYPE}"
    echo "- **Model path:** ${MODEL_PATH}"
    echo "- **Temperature mode:** ${TEMP_MODE}"
    if [ "${TEMP_MODE}" = "single" ]; then
        echo "- **Temperature:** ${SINGLE_TEMP} K"
    else
        echo "- **Temperature range:** ${TEMP_RANGE} K"
    fi
    echo "- **MD steps:** ${TIME_STEPS}" 
    echo "- **Time step:** ${TIME_STEP} fs"
    echo "- **Save interval:** ${SAVE_INTERVAL} steps"
    echo "- **Friction:** ${FRICTION} ps^-1"
    echo "- **Total time:** ${TOTAL_TIME_PS} ps"
    echo "- **Number of protons:** ${N_PROTONS}"
    echo ""
    echo "## Diffusion Analysis Parameters"
    echo ""
    echo "- **MSD type:** ${MSD_TYPE}"
    echo "- **Use FFT algorithm:** ${USE_FFT}"
    echo "- **Equilibration fraction:** ${START_FRACTION} (${START_FRACTION}0%)"
    echo "- **Proton selection:** \`${PROTON_SELECTION}\`"
    echo ""
    echo "## Diffusion Results"
    echo ""
    
    # Include diffusion coefficient data if available
    DIFFUSION_CSV="${ANALYSIS_DIR}/data/diffusion_coefficients.csv"
    if [ -f "${DIFFUSION_CSV}" ]; then
        echo "### Diffusion Coefficients"
        echo ""
        echo "| Temperature (K) | Diffusion Coefficient (cm²/s) | Error (cm²/s) |"
        echo "|-----------------|-------------------------------|---------------|"
        # Skip header and format data for markdown table
        tail -n +2 "${DIFFUSION_CSV}" | awk -F',' '{printf "| %d | %.4e | %.4e |\n", $1, $4, $5}'
        echo ""
    fi
    
    echo "## Analysis Plots"
    echo ""
    echo "- MSD plots available in: \`${ANALYSIS_DIR}/msd_plots/\`"
    echo "- Arrhenius plot available in: \`${ANALYSIS_DIR}/data/\`"
    echo ""
    echo "## Completion"
    echo ""
    echo "Analysis completed on $(date) using MACE MD simulation and unified analysis approach."
    
} > "${REPORT_FILE}"

log "Summary report generated: ${REPORT_FILE}"
log "Job completed successfully!"
log "Results are available in: ${OUTPUT_DIR}"

# Final summary
log "=== SIMULATION SUMMARY ==="
log "Model: ${MODEL_TYPE} (${MODEL_PATH})"
log "Temperature range: ${TEMP_RANGE} K"
log "Time step: ${TIME_STEP} fs"
log "Total steps: ${TIME_STEPS}"
log "Total time: ${TOTAL_TIME_PS} ps"
log "Friction: ${FRICTION} ps^-1"
log "Output directory: ${OUTPUT_DIR}"
log "=========================="
