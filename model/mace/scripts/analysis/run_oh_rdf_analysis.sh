#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=01:00:00
#$ -N mace_oh_rdf
#$ -j y
#$ -o mace_oh_rdf.log

log() {
    echo "[$(date '+%H:%M:%S')] $1" 
}

log "mace O-H RDF analysis started"

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2
# Use bash as the shell for conda initialization
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Setup environment
conda activate mace_env 2>/dev/null || {
    conda create -y -n mace_env python=3.10
    conda activate mace_env
}

pip install --quiet numpy matplotlib ase scipy mdanalysis

# Configuration
# Use unified result directory structure matching MD script
BASE_RESULT_DIR="../../../../result/mace"
RESULTS_DIR="${BASE_RESULT_DIR}/md/latest"
TRAJ_DIR="${RESULTS_DIR}/trajectories"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ANALYSIS_DIR="${BASE_RESULT_DIR}/analysis/oh_rdf_${TIMESTAMP}"

log "Trajectory dir: ${TRAJ_DIR}"
log "Output dir: ${ANALYSIS_DIR}"

# Create analysis output directory
mkdir -p "${ANALYSIS_DIR}"

# Check trajectories
if [ ! -d "${TRAJ_DIR}" ]; then
    log "ERROR: Trajectories directory not found"
    exit 1
fi

# Run O-H RDF analysis
cd "${TRAJ_DIR}"
python ../../../../../model/mace/analysis/analyze_oh_rdf.py save
cd - > /dev/null

# Move results to analysis directory if any were generated
mv "${TRAJ_DIR}"/oh_rdf_*.png "${ANALYSIS_DIR}/" 2>/dev/null || true
mv "${TRAJ_DIR}"/oh_rdf_*.txt "${ANALYSIS_DIR}/" 2>/dev/null || true

log "O-H RDF analysis complete. Results in: ${ANALYSIS_DIR}/"

# Print summary of generated files
log "Generated files:"
log "  - oh_rdf_summary.png    : Overview of all temperatures"
log "  - oh_rdf_*K.png        : Individual temperature plots"
log "  - oh_rdf_summary.txt   : Summary statistics"
log "  - oh_rdf_summary.json  : Machine-readable results"