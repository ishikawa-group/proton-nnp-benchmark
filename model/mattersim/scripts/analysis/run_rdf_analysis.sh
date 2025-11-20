#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=01:00:00
#$ -N mattersim_rdf
#$ -j y
#$ -o mattersim_rdf.log

log() {
    echo "[$(date '+%H:%M:%S')] $1" 
}

log "MatterSim RDF analysis started"

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2
# Use bash as the shell for conda initialization
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup environment
conda activate mattersim_env 2>/dev/null || {
    conda create -y -n mattersim_env python=3.10
    conda activate mattersim_env
}

pip install --quiet numpy matplotlib ase scipy mdanalysis

# Configuration
RESULTS_DIR="./mattersim_md_results/latest"
TRAJ_DIR="${RESULTS_DIR}/trajectories"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ANALYSIS_DIR="${RESULTS_DIR}/rdf_analysis_${TIMESTAMP}"

log "Trajectory dir: ${TRAJ_DIR}"
log "Output dir: ${ANALYSIS_DIR}"

# Check trajectories
if [ ! -d "${TRAJ_DIR}" ]; then
    log "ERROR: Trajectories directory not found"
    exit 1
fi

# Run analysis
python analyze_rdf.py \
    --traj_dir "${TRAJ_DIR}" \
    --output_dir "${ANALYSIS_DIR}" \
    --rmax 6.0 \
    --nbins 300

log "Analysis complete. Results in: ${ANALYSIS_DIR}/"
