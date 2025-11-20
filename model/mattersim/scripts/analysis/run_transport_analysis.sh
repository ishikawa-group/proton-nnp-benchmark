#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=02:00:00
#$ -N mattersim_transport
#$ -j y
#$ -o mattersim_transport.log

# =============================================
# MatterSim Unified Transport Analysis
# =============================================
# Analyzes:
# 1. Mean squared displacement (MSD) and diffusion coefficient
# 2. Proton hopping events and statistics
# 3. O-H-O angular distributions
# 4. Waiting time distributions
# 5. Oxygen network percolation
# =============================================

log() {
    echo "[$(date '+%H:%M:%S')] $1" 
}

log "MatterSim Unified Transport Analysis started"

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup environment
conda activate mattersim_env 2>/dev/null || {
    conda create -y -n mattersim_env python=3.10
    conda activate mattersim_env
}

# Install required packages
pip install --quiet numpy matplotlib ase scipy networkx

# =============================================
# CONFIGURATION
# =============================================

# Input trajectories
RESULTS_DIR="./mattersim_md_results/latest"
TRAJ_DIR="${RESULTS_DIR}/trajectories"

# Output directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ANALYSIS_DIR="${RESULTS_DIR}/transport_analysis_${TIMESTAMP}"
mkdir -p "${ANALYSIS_DIR}"

# Analysis parameters
OH_CUTOFF=1.2           # O-H bond cutoff (Å)
OO_CUTOFF=3.5          # O-O network cutoff (Å)
TIME_STEP=0.5          # Time step in fs (default for MatterSim MD)
SAVE_FREQ=100          # Trajectory save frequency (steps between frames)
FIT_START=10.0         # Start time for MSD linear fit (ps)
FIT_END=""             # End time for MSD fit (auto-determined if empty)

log "Configuration:"
log "  Trajectory dir: ${TRAJ_DIR}"
log "  Output dir: ${ANALYSIS_DIR}"
log "  O-H cutoff: ${OH_CUTOFF} Å"
log "  O-O network cutoff: ${OO_CUTOFF} Å"
log "  Time step: ${TIME_STEP} fs"
log "  Save frequency: ${SAVE_FREQ} steps/frame"
log "  MSD fit range: ${FIT_START} ps - auto"

# =============================================
# RUN ANALYSES
# =============================================

# Check if trajectories exist
if [ ! -d "${TRAJ_DIR}" ]; then
    log "ERROR: Trajectory directory not found: ${TRAJ_DIR}"
    exit 1
fi

# Find all trajectory files (only .traj files to avoid xyz errors)
TRAJ_FILES=$(find "${TRAJ_DIR}" -name "md_*K.traj" | sort)

if [ -z "${TRAJ_FILES}" ]; then
    log "ERROR: No trajectory files found"
    exit 1
fi

log "Found trajectory files:"
echo "${TRAJ_FILES}" | while read f; do log "  $(basename $f)"; done

# Process each trajectory
for TRAJ in ${TRAJ_FILES}; do
    # Extract temperature from filename
    BASENAME=$(basename "${TRAJ}")
    TEMP=$(echo "${BASENAME}" | grep -oE '[0-9]+K' | sed 's/K//')
    
    if [ -z "${TEMP}" ]; then
        log "WARNING: Could not extract temperature from ${BASENAME}, skipping"
        continue
    fi
    
    log ""
    log "Processing ${BASENAME} (T = ${TEMP} K)"
    
    # Create temperature-specific output directory
    TEMP_DIR="${ANALYSIS_DIR}/${TEMP}K"
    mkdir -p "${TEMP_DIR}"
    
    # =============================================
    # Run Unified Transport Analysis
    # =============================================
    log "  Running unified transport analysis..."
    
    # Build command
    CMD="python transport_analysis.py"
    CMD="${CMD} --traj_file ${TRAJ}"
    CMD="${CMD} --temperature ${TEMP}"
    CMD="${CMD} --time_step ${TIME_STEP}"
    CMD="${CMD} --save_freq ${SAVE_FREQ}"
    CMD="${CMD} --oh_cutoff ${OH_CUTOFF}"
    CMD="${CMD} --oo_cutoff ${OO_CUTOFF}"
    CMD="${CMD} --output_dir ${TEMP_DIR}"
    CMD="${CMD} --fit_start ${FIT_START}"
    
    if [ ! -z "${FIT_END}" ]; then
        CMD="${CMD} --fit_end ${FIT_END}"
    fi
    
    # Run analysis
    eval "${CMD}" 2>&1 | tee "${TEMP_DIR}/transport_analysis.log"
    
    if [ $? -eq 0 ]; then
        log "    ✓ Transport analysis complete"
    else
        log "    ✗ Transport analysis failed"
    fi
done

# =============================================
# SUMMARY REPORT
# =============================================

log ""
log "Generating summary report..."

# Create comprehensive summary
cat > "${ANALYSIS_DIR}/analysis_summary.txt" << EOF
Unified Transport Analysis Summary
==================================
Analysis completed on: $(date)
Directory: ${ANALYSIS_DIR}

Analysis Parameters:
  O-H cutoff: ${OH_CUTOFF} Å
  O-O network cutoff: ${OO_CUTOFF} Å
  Time step: ${TIME_STEP} fs
  Save frequency: ${SAVE_FREQ} steps/frame
  MSD fit start: ${FIT_START} ps

Temperatures analyzed:
EOF

# Collect results from each temperature
TEMP_LIST=""
D_VALUES=""
HOP_RATES=""
PERC_STATUS=""

for TEMP_DIR in ${ANALYSIS_DIR}/[0-9]*K; do
    if [ -d "${TEMP_DIR}" ]; then
        TEMP=$(basename "${TEMP_DIR}" | sed 's/K//')
        TEMP_LIST="${TEMP_LIST} ${TEMP}"
        
        # Extract key results if summary file exists
        SUMMARY_FILE="${TEMP_DIR}/transport_summary_${TEMP}K.txt"
        if [ -f "${SUMMARY_FILE}" ]; then
            echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
            echo "Temperature: ${TEMP} K" >> "${ANALYSIS_DIR}/analysis_summary.txt"
            echo "  ✓ Analysis completed" >> "${ANALYSIS_DIR}/analysis_summary.txt"
            
            # Extract diffusion coefficient
            D=$(grep -A1 "Diffusion coefficient:" "${SUMMARY_FILE}" | tail -n1 | awk '{print $3}')
            if [ ! -z "${D}" ] && [ "${D}" != "could" ]; then
                echo "  Diffusion coefficient: ${D} cm²/s" >> "${ANALYSIS_DIR}/analysis_summary.txt"
                D_VALUES="${D_VALUES}${TEMP} ${D}\n"
            fi
            
            # Extract hop rate
            HOP_RATE=$(grep "Hop rate:" "${SUMMARY_FILE}" | awk '{print $3}')
            if [ ! -z "${HOP_RATE}" ]; then
                echo "  Hop rate: ${HOP_RATE} hops/ps/proton" >> "${ANALYSIS_DIR}/analysis_summary.txt"
                HOP_RATES="${HOP_RATES}${TEMP} ${HOP_RATE}\n"
            fi
            
            # Extract percolation status
            PERC=$(grep "Network percolating:" "${SUMMARY_FILE}" | awk '{print $NF}')
            if [ ! -z "${PERC}" ]; then
                echo "  Network percolating: ${PERC}" >> "${ANALYSIS_DIR}/analysis_summary.txt"
                PERC_STATUS="${PERC_STATUS}${TEMP} ${PERC}\n"
            fi
        else
            echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
            echo "Temperature: ${TEMP} K" >> "${ANALYSIS_DIR}/analysis_summary.txt"
            echo "  ✗ Analysis missing or failed" >> "${ANALYSIS_DIR}/analysis_summary.txt"
        fi
    fi
done

# Add data tables for easy extraction
echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
echo "Data Tables:" >> "${ANALYSIS_DIR}/analysis_summary.txt"
echo "============" >> "${ANALYSIS_DIR}/analysis_summary.txt"

if [ ! -z "${D_VALUES}" ]; then
    echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
    echo "Diffusion Coefficients:" >> "${ANALYSIS_DIR}/analysis_summary.txt"
    echo "T(K)  D(cm²/s)" >> "${ANALYSIS_DIR}/analysis_summary.txt"
    echo -e "${D_VALUES}" | sort -n >> "${ANALYSIS_DIR}/analysis_summary.txt"
fi

if [ ! -z "${HOP_RATES}" ]; then
    echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
    echo "Hop Rates:" >> "${ANALYSIS_DIR}/analysis_summary.txt"
    echo "T(K)  Rate(hops/ps/proton)" >> "${ANALYSIS_DIR}/analysis_summary.txt"
    echo -e "${HOP_RATES}" | sort -n >> "${ANALYSIS_DIR}/analysis_summary.txt"
fi

echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
echo "For detailed results, see individual summary files in each temperature directory." >> "${ANALYSIS_DIR}/analysis_summary.txt"

log "Summary saved to: ${ANALYSIS_DIR}/analysis_summary.txt"

# =============================================
# ARRHENIUS ANALYSIS (if multiple temperatures)
# =============================================

TEMP_COUNT=$(echo "${TEMP_LIST}" | wc -w)
if [ ${TEMP_COUNT} -ge 3 ] && [ ! -z "${D_VALUES}" ]; then
    log ""
    log "Multiple temperatures detected. Preparing Arrhenius analysis data..."
    
    # Create Arrhenius data file
    echo "# Temperature(K) 1000/T(K^-1) D(cm²/s) ln(D)" > "${ANALYSIS_DIR}/arrhenius_data.txt"
    echo -e "${D_VALUES}" | while read T D; do
        if [ ! -z "${T}" ] && [ ! -z "${D}" ]; then
            INV_T=$(echo "scale=4; 1000/${T}" | bc)
            LN_D=$(echo "scale=6; l(${D})/l(2.718281828)" | bc -l)
            echo "${T} ${INV_T} ${D} ${LN_D}" >> "${ANALYSIS_DIR}/arrhenius_data.txt"
        fi
    done
    
    log "Arrhenius data saved to: ${ANALYSIS_DIR}/arrhenius_data.txt"
fi

# =============================================
# FINAL OUTPUT
# =============================================

log ""
log "Analysis complete!"
log "Results saved to: ${ANALYSIS_DIR}"
log ""
log "Generated files for each temperature:"
log "  - transport_analysis_*K.png    : Comprehensive 6-panel analysis plot"
log "  - transport_summary_*K.txt     : Detailed text summary"
log "  - msd_data_*K.txt             : Raw MSD data"
log "  - hop_events_*K.txt           : Detailed hop event list"
log ""
log "Key metrics analyzed:"
log "  ✓ Mean squared displacement (MSD)"
log "  ✓ Diffusion coefficient"
log "  ✓ Proton hop statistics"
log "  ✓ O-H-O angle distributions"
log "  ✓ Hop waiting times"
log "  ✓ Oxygen network percolation"
log ""
log "Overall summary: ${ANALYSIS_DIR}/analysis_summary.txt"

if [ -f "${ANALYSIS_DIR}/arrhenius_data.txt" ]; then
    log "Arrhenius data: ${ANALYSIS_DIR}/arrhenius_data.txt"
fi
