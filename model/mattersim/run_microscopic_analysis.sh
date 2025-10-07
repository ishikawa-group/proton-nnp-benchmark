#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=02:00:00
#$ -N mattersim_microscopic
#$ -j y
#$ -o mattersim_microscopic.log

# =============================================
# MatterSim Microscopic Transport Analysis
# =============================================
# Analyzes:
# 1. Proton hopping events and statistics
# 2. MSD regime transitions (ballistic → diffusive)
# 3. Percolation network formation
# 4. O-H-O angular distributions
# 5. Waiting time distributions
# =============================================

log() {
    echo "[$(date '+%H:%M:%S')] $1" 
}

log "MatterSim Microscopic Transport Analysis started"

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
pip install --quiet numpy matplotlib ase scipy networkx mdanalysis

# =============================================
# CONFIGURATION
# =============================================

# Input trajectories
RESULTS_DIR="./mattersim_md_results/latest"
TRAJ_DIR="${RESULTS_DIR}/trajectories"

# Output directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ANALYSIS_DIR="${RESULTS_DIR}/microscopic_analysis_${TIMESTAMP}"
mkdir -p "${ANALYSIS_DIR}"

# Analysis parameters
OH_CUTOFF=1.2           # O-H bond cutoff (Å)
HOP_CUTOFF=2.0          # Hop detection cutoff (Å)
NETWORK_CUTOFF=3.5      # O-O network cutoff (Å)
SKIP_FRAMES=10          # Skip frames for percolation analysis

log "Configuration:"
log "  Trajectory dir: ${TRAJ_DIR}"
log "  Output dir: ${ANALYSIS_DIR}"
log "  O-H cutoff: ${OH_CUTOFF} Å"
log "  Hop cutoff: ${HOP_CUTOFF} Å"
log "  Network cutoff: ${NETWORK_CUTOFF} Å"

# =============================================
# RUN ANALYSES
# =============================================

# Check if trajectories exist
if [ ! -d "${TRAJ_DIR}" ]; then
    log "ERROR: Trajectory directory not found: ${TRAJ_DIR}"
    exit 1
fi

# Find all trajectory files
TRAJ_FILES=$(find "${TRAJ_DIR}" -name "md_*K.traj" -o -name "md_*K.xyz" | sort)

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
    # 1. Microscopic Transport Analysis
    # =============================================
    log "  Running microscopic transport analysis..."
    
    python microscopic_transport_analysis.py \
        --traj_file "${TRAJ}" \
        --temperature "${TEMP}" \
        --time_step 0.5 \
        --oh_cutoff "${OH_CUTOFF}" \
        --hop_cutoff "${HOP_CUTOFF}" \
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
    
    python percolation_network_analysis.py \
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

python - << EOF
import os
import glob
import numpy as np

analysis_dir = "${ANALYSIS_DIR}"
temperatures = []
hop_rates = []
mean_angles = []
percolating_status = []

# Collect data from all temperatures
for temp_dir in sorted(glob.glob(os.path.join(analysis_dir, "*K"))):
    temp = int(os.path.basename(temp_dir).replace('K', ''))
    temperatures.append(temp)
    
    # Read transport summary
    transport_file = os.path.join(temp_dir, "transport", f"transport_summary_{temp}K.txt")
    if os.path.exists(transport_file):
        with open(transport_file) as f:
            content = f.read()
            # Extract hop rate
            for line in content.split('\n'):
                if 'Hop rate:' in line:
                    rate = float(line.split(':')[1].split()[0])
                    hop_rates.append(rate)
                elif 'Mean O-H-O angle:' in line:
                    angle = float(line.split(':')[1].split()[0])
                    mean_angles.append(angle)
    
    # Read percolation summary
    perc_file = os.path.join(temp_dir, "percolation", f"percolation_summary_{temp}K.txt")
    if os.path.exists(perc_file):
        with open(perc_file) as f:
            content = f.read()
            percolating = 'Is percolating: True' in content
            percolating_status.append(percolating)

# Write summary
with open(os.path.join(analysis_dir, "microscopic_analysis_summary.txt"), 'w') as f:
    f.write("Microscopic Transport Analysis Summary\n")
    f.write("=" * 60 + "\n\n")
    f.write("Temperature-dependent properties:\n")
    f.write("-" * 40 + "\n")
    f.write("T(K)   Hop Rate    Mean Angle   Percolating\n")
    f.write("       (1/ps/H)    (degrees)               \n")
    f.write("-" * 40 + "\n")
    
    for i, temp in enumerate(temperatures):
        if i < len(hop_rates) and i < len(mean_angles) and i < len(percolating_status):
            f.write(f"{temp:<6} {hop_rates[i]:<11.3f} {mean_angles[i]:<11.1f} ")
            f.write(f"{'Yes' if percolating_status[i] else 'No'}\n")
    
    f.write("\n")
    f.write("Key Observations:\n")
    f.write("-" * 40 + "\n")
    
    # Check for percolation transition
    if percolating_status:
        first_perc = next((t for t, p in zip(temperatures, percolating_status) if p), None)
        if first_perc:
            f.write(f"- Percolation transition occurs around {first_perc} K\n")
    
    # Check angle trend
    if mean_angles:
        f.write(f"- Mean O-H-O angles range from {min(mean_angles):.1f}° to {max(mean_angles):.1f}°\n")
        if all(a > 150 for a in mean_angles):
            f.write("- Linear O-H-O configurations dominate (>150°)\n")
    
    # Check hop rate trend
    if len(hop_rates) > 1 and temperatures:
        if all(hop_rates[i] < hop_rates[i+1] for i in range(len(hop_rates)-1)):
            f.write("- Hop rates increase monotonically with temperature\n")

print("Summary saved to:", os.path.join(analysis_dir, "microscopic_analysis_summary.txt"))
EOF

# =============================================
# FINAL OUTPUT
# =============================================

log ""
log "Analysis complete!"
log "Results saved to: ${ANALYSIS_DIR}"
log ""
log "Generated analyses:"
log "  Transport analysis:"
log "    - hop_analysis_*K.png        : Hop statistics and distributions"
log "    - msd_regimes_*K.png        : MSD regime analysis"
log "    - hop_events_*K.txt         : Detailed hop event data"
log "    - transport_summary_*K.txt  : Summary statistics"
log ""
log "  Percolation analysis:"
log "    - percolation_network_3d_*K.png  : 3D network visualization"
log "    - percolation_analysis_*K.png    : Network statistics"
log "    - proton_paths_*K.png            : Path analysis"
log "    - percolation_summary_*K.txt     : Summary statistics"
log ""
log "  Overall summary:"
log "    - microscopic_analysis_summary.txt"
