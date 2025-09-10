#!/bin/bash
#$ -cwd
#$ -l node_h=1
#$ -l h_rt=24:00:00
#$ -N mattersim_analysis
#$ -j y
#$ -o mattersim_analysis_output.log

# Load modules
module load cuda/12.1.0
module load miniconda/24.1.2

# Initialize conda
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"
conda activate mattersim_env

# Install dependencies
pip install -q numpy matplotlib ase scipy networkx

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
BASE_OUTPUT_DIR="./analysis_results/${TIMESTAMP}"
mkdir -p ${BASE_OUTPUT_DIR}

# Analysis parameters
TIME_STEP_PS=0.0005
START_FRACTION=0.1
FIT_RANGE="0.3,0.8"
OH_CUTOFF=1.2
NETWORK_CUTOFF=3.5
SKIP_FRAMES=10

echo "=========================================="
echo "MatterSim Analysis Started"
echo "Input: ${TRAJ_DIR}"
echo "Output: ${BASE_OUTPUT_DIR}"
echo "=========================================="

# =============================================
# 1. Basic MSD and Diffusion Analysis
# =============================================

echo "[1/4] Running diffusion analysis..."

MSD_OUTPUT_DIR="${BASE_OUTPUT_DIR}/diffusion_analysis"
mkdir -p ${MSD_OUTPUT_DIR}

python analyze_proton_diffusion_ase.py \
    --traj_dir "${TRAJ_DIR}" \
    --pattern "md_*K.xyz" \
    --time_step ${TIME_STEP_PS} \
    --start_fraction ${START_FRACTION} \
    --fit_range ${FIT_RANGE} \
    --output_dir "${MSD_OUTPUT_DIR}" > /dev/null 2>&1

if [ $? -eq 0 ]; then
    echo "      ✓ Diffusion analysis completed"
    if [ -f "${MSD_OUTPUT_DIR}/diffusion_data/arrhenius_parameters.txt" ]; then
        EA_LINE=$(grep "^Ea = " "${MSD_OUTPUT_DIR}/diffusion_data/arrhenius_parameters.txt" | head -n1)
        echo "      → ${EA_LINE}"
    fi
else
    echo "      ✗ Diffusion analysis failed"
fi

# =============================================
# 2. Structure Validation Analysis
# =============================================

echo "[2/4] Running structure validation..."

TRAJ_FILES=(${TRAJ_DIR}/md_*K.xyz)
PROCESSED=0

for traj_file in "${TRAJ_FILES[@]}"; do
    if [ -f "$traj_file" ]; then
        basename=$(basename "$traj_file")
        temp=$(echo "$basename" | sed 's/md_\([0-9]*\)K.xyz/\1/')
        
        RDF_OUTPUT_DIR="${BASE_OUTPUT_DIR}/structure_validation/${temp}K"
        mkdir -p ${RDF_OUTPUT_DIR}
        
        python structure_validation.py \
            --traj_file "${traj_file}" \
            --output_dir "${RDF_OUTPUT_DIR}" \
            --skip_frames ${SKIP_FRAMES} > /dev/null 2>&1
        
        if [ $? -eq 0 ]; then
            ((PROCESSED++))
        fi
    fi
done

echo "      ✓ Processed ${PROCESSED} temperatures"

# =============================================
# 3. Microscopic Transport Analysis
# =============================================

echo "[3/4] Running microscopic transport analysis..."

PROCESSED=0
HOP_RATES=""

for traj_file in "${TRAJ_FILES[@]}"; do
    if [ -f "$traj_file" ]; then
        basename=$(basename "$traj_file")
        temp=$(echo "$basename" | sed 's/md_\([0-9]*\)K.xyz/\1/')
        
        MICRO_OUTPUT_DIR="${BASE_OUTPUT_DIR}/microscopic_transport/${temp}K"
        mkdir -p ${MICRO_OUTPUT_DIR}
        
        python microscopic_transport_analysis.py \
            --traj_file "${traj_file}" \
            --temperature ${temp} \
            --time_step 0.5 \
            --oh_cutoff ${OH_CUTOFF} \
            --output_dir "${MICRO_OUTPUT_DIR}" > /dev/null 2>&1
        
        if [ $? -eq 0 ]; then
            ((PROCESSED++))
            # Extract hop rate
            if [ -f "${MICRO_OUTPUT_DIR}/transport_summary_${temp}K.txt" ]; then
                hop_rate=$(grep "Hop rate:" "${MICRO_OUTPUT_DIR}/transport_summary_${temp}K.txt" | awk '{print $3}')
                HOP_RATES="${HOP_RATES}      → ${temp}K: ${hop_rate} hops/ps/proton\n"
            fi
        fi
    fi
done

echo "      ✓ Processed ${PROCESSED} temperatures"
if [ -n "${HOP_RATES}" ]; then
    echo -e "${HOP_RATES%\\n}"
fi

# =============================================
# 4. Percolation Network Analysis
# =============================================

echo "[4/4] Running percolation network analysis..."

PROCESSED=0
PERCO_STATUS=""

for traj_file in "${TRAJ_FILES[@]}"; do
    if [ -f "$traj_file" ]; then
        basename=$(basename "$traj_file")
        temp=$(echo "$basename" | sed 's/md_\([0-9]*\)K.xyz/\1/')
        
        PERCO_OUTPUT_DIR="${BASE_OUTPUT_DIR}/percolation_network/${temp}K"
        mkdir -p ${PERCO_OUTPUT_DIR}
        
        python percolation_network_analysis.py \
            --traj_file "${traj_file}" \
            --temperature ${temp} \
            --oh_cutoff ${OH_CUTOFF} \
            --network_cutoff ${NETWORK_CUTOFF} \
            --skip_frames ${SKIP_FRAMES} \
            --output_dir "${PERCO_OUTPUT_DIR}" > /dev/null 2>&1
        
        if [ $? -eq 0 ]; then
            ((PROCESSED++))
            # Extract percolation status
            if [ -f "${PERCO_OUTPUT_DIR}/percolation_summary_${temp}K.txt" ]; then
                visited=$(grep "Visited sites:" "${PERCO_OUTPUT_DIR}/percolation_summary_${temp}K.txt" | awk '{print $3}')
                percolating=$(grep "Is percolating:" "${PERCO_OUTPUT_DIR}/percolation_summary_${temp}K.txt" | awk '{print $3}')
                PERCO_STATUS="${PERCO_STATUS}      → ${temp}K: ${visited} visited, percolating: ${percolating}\n"
            fi
        fi
    fi
done

echo "      ✓ Processed ${PROCESSED} temperatures"
if [ -n "${PERCO_STATUS}" ]; then
    echo -e "${PERCO_STATUS%\\n}"
fi

# =============================================
# Collect key results
# =============================================

echo ""
echo "Collecting key figures..."

KEY_FIGURES_DIR="${BASE_OUTPUT_DIR}/key_figures"
mkdir -p ${KEY_FIGURES_DIR}

# Copy important plots
[ -f "${MSD_OUTPUT_DIR}/diffusion_data/arrhenius_plot.png" ] && \
    cp "${MSD_OUTPUT_DIR}/diffusion_data/arrhenius_plot.png" "${KEY_FIGURES_DIR}/"

for temp in 400 700 1000; do
    [ -f "${MSD_OUTPUT_DIR}/msd_plots/msd_${temp}K.png" ] && \
        cp "${MSD_OUTPUT_DIR}/msd_plots/msd_${temp}K.png" "${KEY_FIGURES_DIR}/"
    [ -f "${BASE_OUTPUT_DIR}/percolation_network/${temp}K/percolation_network_3d_${temp}K.png" ] && \
        cp "${BASE_OUTPUT_DIR}/percolation_network/${temp}K/percolation_network_3d_${temp}K.png" "${KEY_FIGURES_DIR}/"
done

# Create summary file
cat > "${BASE_OUTPUT_DIR}/analysis_summary.txt" << EOF
MatterSim Analysis Summary
==========================
Date: $(date)
Input: ${TRAJ_DIR}
Output: ${BASE_OUTPUT_DIR}

Key Results:
EOF

if [ -f "${MSD_OUTPUT_DIR}/analysis_summary.txt" ]; then
    echo "" >> "${BASE_OUTPUT_DIR}/analysis_summary.txt"
    tail -n +3 "${MSD_OUTPUT_DIR}/analysis_summary.txt" >> "${BASE_OUTPUT_DIR}/analysis_summary.txt"
fi

# Create symlink to latest
LATEST_LINK="./analysis_results/latest"
rm -f ${LATEST_LINK}
ln -s ${TIMESTAMP} ${LATEST_LINK}

echo ""
echo "=========================================="
echo "Analysis completed!"
echo "Results: ${BASE_OUTPUT_DIR}"
echo "Key figures: ${KEY_FIGURES_DIR}"
echo "=========================================="
