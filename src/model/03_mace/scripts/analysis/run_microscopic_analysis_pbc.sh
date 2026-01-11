#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N mace_microscopic
#$ -j y
#$ -o mace_microscopic.log

# =============================================
# MACE Microscopic Transport Analysis
# =============================================
# Analyzes:
# 1. Proton hopping events and statistics
# 2. MSD regime transitions (ballistic → diffusive)  
# 3. O-H-O angular distributions
# 4. Waiting time distributions
# 5. PBC-corrected calculations
# =============================================

log() {
    echo "[$(date '+%H:%M:%S')] $1" 
}

log "mace Microscopic Transport Analysis started"

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup environment
conda activate mace_env 2>/dev/null || {
    conda create -y -n mace_env python=3.10
    conda activate mace_env
}

# Install required packages
pip install --quiet numpy matplotlib ase scipy networkx

# =============================================
# CONFIGURATION
# =============================================

# Use unified result directory structure
BASE_RESULT_DIR="../../../../result/mace"
RESULTS_DIR="${BASE_RESULT_DIR}/md/latest"
TRAJ_DIR="${RESULTS_DIR}/trajectories"

# Output directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ANALYSIS_DIR="${BASE_RESULT_DIR}/analysis/microscopic_analysis_${TIMESTAMP}"
mkdir -p "${ANALYSIS_DIR}"

# Analysis parameters
OH_CUTOFF=1.0           # O-H bond cutoff (Å)
NETWORK_CUTOFF=3.5      # O-O network cutoff (Å) for percolation analysis
SKIP_FRAMES=10          # Skip frames for percolation analysis efficiency
SAVE_FREQ=100           # Trajectory save frequency (steps between frames)
TIME_STEP=0.5           # Time step in fs (default for mace MD)

log "Configuration:"
log "  Trajectory dir: ${TRAJ_DIR}"
log "  Output dir: ${ANALYSIS_DIR}"
log "  O-H cutoff: ${OH_CUTOFF} Å"
log "  Network cutoff: ${NETWORK_CUTOFF} Å"
log "  Skip frames: ${SKIP_FRAMES}"
log "  Save frequency: ${SAVE_FREQ} steps/frame"
log "  Time step: ${TIME_STEP} fs"

# =============================================
# RUN ANALYSES
# =============================================

# Check if trajectories exist
if [ ! -d "${TRAJ_DIR}" ]; then
    log "ERROR: Trajectory directory not found: ${TRAJ_DIR}"
    exit 1
fi

# Find all trajectory files (only .traj format for PBC analysis)
TRAJ_FILES=$(find "${TRAJ_DIR}" -name "md_*K.traj" | sort)

if [ -z "${TRAJ_FILES}" ]; then
    log "ERROR: No .traj trajectory files found"
    log "Note: PBC analysis requires .traj format with cell information"
    log "XYZ files are not supported in PBC version"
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
    # 1. Microscopic Transport Analysis
    # =============================================
    log "  Running microscopic transport analysis..."
    
    python ../../analysis/microscopic_transport_analysis_pbc.py \
        --traj_file "${TRAJ}" \
        --temperature "${TEMP}" \
        --time_step "${TIME_STEP}" \
        --save_freq "${SAVE_FREQ}" \
        --oh_cutoff "${OH_CUTOFF}" \
        --output_dir "${TEMP_DIR}/transport" \
        2>&1 | tee "${TEMP_DIR}/transport_analysis.log"
    
    if [ $? -eq 0 ]; then
        log "    ✓ Transport analysis complete"
    else
        log "    ✗ Transport analysis failed"
    fi
    
    # =============================================
    # 2. Percolation Network Analysis
    # =============================================
    log "  Running percolation network analysis..."
    
    python ../../analysis/percolation_network_analysis.py \
        --traj_file "${TRAJ}" \
        --temperature "${TEMP}" \
        --oh_cutoff "${OH_CUTOFF}" \
        --network_cutoff "${NETWORK_CUTOFF}" \
        --skip_frames "${SKIP_FRAMES}" \
        --output_dir "${TEMP_DIR}/percolation" \
        2>&1 | tee "${TEMP_DIR}/percolation_analysis.log"
    
    if [ $? -eq 0 ]; then
        log "    ✓ Percolation analysis complete"
    else
        log "    ✗ Percolation analysis failed"
    fi
done

# =============================================
# SUMMARY REPORT
# =============================================

log ""
log "Generating summary report..."

# Create a simple summary listing what was analyzed
cat > "${ANALYSIS_DIR}/analysis_summary.txt" << EOF
Microscopic Transport Analysis Summary
Analysis completed on: $(date)
Directory: ${ANALYSIS_DIR}

Temperatures analyzed:
EOF

# List each temperature and check if files exist
for TEMP_DIR in ${ANALYSIS_DIR}/[0-9]*K; do
    if [ -d "${TEMP_DIR}" ]; then
        TEMP=$(basename "${TEMP_DIR}")
        echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
        echo "Temperature: ${TEMP}" >> "${ANALYSIS_DIR}/analysis_summary.txt"
        
        # Check transport analysis (PBC version)
        if [ -f "${TEMP_DIR}/transport/transport_summary_${TEMP%K}_pbc.txt" ]; then
            echo "  ✓ Transport analysis completed (PBC)" >> "${ANALYSIS_DIR}/analysis_summary.txt"
        else
            echo "  ✗ Transport analysis missing" >> "${ANALYSIS_DIR}/analysis_summary.txt"
        fi
        
        # Check percolation analysis
        if [ -f "${TEMP_DIR}/percolation/percolation_summary_${TEMP%K}K.txt" ]; then
            echo "  ✓ Percolation analysis completed" >> "${ANALYSIS_DIR}/analysis_summary.txt"
        else
            echo "  ✗ Percolation analysis missing" >> "${ANALYSIS_DIR}/analysis_summary.txt"
        fi
    fi
done

echo "" >> "${ANALYSIS_DIR}/analysis_summary.txt"
echo "For detailed results, see individual summary files in each temperature directory." >> "${ANALYSIS_DIR}/analysis_summary.txt"

log "Summary saved to: ${ANALYSIS_DIR}/analysis_summary.txt"

# =============================================
# FINAL OUTPUT
# =============================================

log ""
log "Analysis complete!"
log "Results saved to: ${ANALYSIS_DIR}"
log ""
log "Generated analyses:"
log "  Transport analysis (with 5 key features):"
log "    - hop_events_*K.txt               : Detailed hop event data"
log "    - transport_summary_*K_pbc.txt    : Analysis summary"
log "    - transport_analysis_*K.png       : Comprehensive analysis plots"
log "    - msd_regimes_*K_pbc.png          : MSD regime analysis"
log ""
log "  Percolation network analysis:"
log "    - percolation_summary_*K.txt      : Network analysis summary"
log "    - percolation_network_3d_*K.png   : 3D network visualization"
log "    - percolation_analysis_*K.png     : Component analysis plots"
log "    - proton_paths_*K.png             : Path length distribution"
log ""
log "  Features analyzed:"
log "    1. Proton hopping events and statistics"
log "    2. MSD regime transitions (ballistic → diffusive)"
log "    3. O-H-O angular distributions"
log "    4. Waiting time distributions"
log "    5. PBC-corrected calculations"
log "    6. Percolation network connectivity"
log "    7. Proton transport pathways"
log ""
log "  Overall summary:"
log "    - analysis_summary.txt"
