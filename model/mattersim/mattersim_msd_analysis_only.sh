#!/bin/bash
#$ -cwd
#$ -l node_h=1
#$ -l h_rt=24:00:00
#$ -N mattersim_msd_analysis
#$ -j y
#$ -o msd_analysis.log

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2

# Initialize conda
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"
conda activate mattersim_env

# Install dependencies
pip install -q numpy matplotlib ase scipy

# Set OpenMP threads
export OMP_NUM_THREADS=96

# =============================================
# Configuration
# =============================================

# Input trajectory directory
if [ -n "$1" ]; then
    TRAJ_DIR="$1"
else
    LATEST_LINK="./mattersim_md_results/latest"
    if [ -L "${LATEST_LINK}" ]; then
        TRAJ_DIR="${LATEST_LINK}/trajectories"
    else
        echo "ERROR: No trajectory directory specified"
        exit 1
    fi
fi

# Check trajectory directory
if [ ! -d "${TRAJ_DIR}" ]; then
    echo "ERROR: Trajectory directory not found: ${TRAJ_DIR}"
    exit 1
fi

# Create output directory
TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUTPUT_DIR="./msd_analysis_results/${TIMESTAMP}"
mkdir -p ${OUTPUT_DIR}

# Analysis parameters
TIME_STEP_PS=0.0005
START_FRACTION=0.1
FIT_RANGE="0.3,0.8"

echo "=========================================="
echo "MatterSim MSD Analysis"
echo "Input: ${TRAJ_DIR}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="

# =============================================
# Run MSD and Diffusion Analysis
# =============================================

echo "Running MSD analysis..."

python analyze_proton_diffusion_ase.py \
    --traj_dir "${TRAJ_DIR}" \
    --pattern "md_*K.xyz" \
    --time_step ${TIME_STEP_PS} \
    --start_fraction ${START_FRACTION} \
    --fit_range ${FIT_RANGE} \
    --output_dir "${OUTPUT_DIR}"

if [ $? -eq 0 ]; then
    echo ""
    echo "Analysis completed successfully!"
    
    # Display key results
    if [ -f "${OUTPUT_DIR}/diffusion_data/arrhenius_parameters.txt" ]; then
        echo ""
        echo "Key Results:"
        echo "============"
        cat "${OUTPUT_DIR}/diffusion_data/arrhenius_parameters.txt"
    fi
    
    if [ -f "${OUTPUT_DIR}/diffusion_data/diffusion_coefficients.txt" ]; then
        echo ""
        echo "Diffusion Coefficients:"
        echo "======================"
        cat "${OUTPUT_DIR}/diffusion_data/diffusion_coefficients.txt"
    fi
else
    echo "ERROR: MSD analysis failed"
    exit 1
fi

# Create symlink to latest
LATEST_LINK="./msd_analysis_results/latest"
mkdir -p ./msd_analysis_results
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

echo ""
echo "=========================================="
echo "Results saved to: ${OUTPUT_DIR}"
echo "Plots: ${OUTPUT_DIR}/msd_plots/"
echo "Data: ${OUTPUT_DIR}/diffusion_data/"
echo "=========================================="
