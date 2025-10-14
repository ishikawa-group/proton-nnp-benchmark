#!/bin/bash
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=24:00:00
#$ -N mace_lammps_md
#$ -j y
#$ -o mace_lammps_md.log

# =============================================
# MACE-LAMMPS MD Temperature Scan for TSUBAME
# =============================================
# Adapted for TSUBAME supercomputer environment
# =============================================

log() {
    echo "[$(date '+%H:%M:%S')] $1"
}

# Load modules
module purge
module load lammps

# Activate MACE Python environment
log "Activating MACE environment..."
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

# Check if mace_env exists, if not try to activate it or create it
if conda env list | grep -q "^mace_env "; then
    conda activate mace_env
    log "✓ Activated mace_env"
else
    log "WARNING: mace_env not found, trying to create..."
    conda create -y -n mace_env python=3.10
    conda activate mace_env
    pip install mace-torch numpy matplotlib ase scipy MDAnalysis
    log "✓ Created and activated mace_env"
fi

# Configuration
TEMPS=(400 550 700 850 1000)
STEPS=100000  # 50 ps with 0.5 fs timestep
MACE_MODEL="../mace_results/latest/MACE_models/finetuned_MACE_compiled.model"
STRUCTURE="../optimized_structure.cif"  # Input structure with protons
NCORES=4  # Number of cores for MPI
USE_GPU=true  # Enable GPU acceleration

# Script directory (where this script is located)
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Model preparation flag
PREPARE_MODEL=true  # Set to false if model is already converted

# Check prerequisites
if [ ! -f "$MACE_MODEL" ]; then
    log "ERROR: MACE model not found at $MACE_MODEL"
    exit 1
fi

if [ ! -f "$STRUCTURE" ]; then
    log "ERROR: Structure file not found at $STRUCTURE"
    exit 1
fi

# Create output directory in home
OUTPUT_DIR="$HOME/mace_lammps_results/$(date +%Y%m%d_%H%M%S)"
mkdir -p $OUTPUT_DIR
log "Output directory: $OUTPUT_DIR"
log "Script directory: $SCRIPT_DIR"

# Create a working directory for the simulations
WORK_DIR=$OUTPUT_DIR/work
mkdir -p $WORK_DIR
cd $WORK_DIR

# Prepare MACE model for LAMMPS
if [ "$PREPARE_MODEL" = true ]; then
    log "Converting MACE model to LAMMPS format..."
    cp $MACE_MODEL .
    
    # Run the official create_lammps_model.py from the script directory
    python $SCRIPT_DIR/create_lammps_model.py $(basename $MACE_MODEL)
    if [ $? -ne 0 ]; then
        log "ERROR: Model conversion failed"
        exit 1
    fi
    
    # Find and move the generated file
    GENERATED_MODEL=$(basename $MACE_MODEL)-lammps.pt
    if [ -f "$GENERATED_MODEL" ]; then
        mv $GENERATED_MODEL $OUTPUT_DIR/mace_model-lammps.pt
        log "✓ MACE model converted to LAMMPS format"
    else
        log "ERROR: Generated model file not found: $GENERATED_MODEL"
        exit 1
    fi
else
    # Copy pre-converted model
    MODEL_NAME=$(basename $MACE_MODEL .model)-lammps.pt
    MODEL_DIR=$(dirname $MACE_MODEL)
    if [ -f "$MODEL_DIR/$MODEL_NAME" ]; then
        cp "$MODEL_DIR/$MODEL_NAME" $OUTPUT_DIR/mace_model-lammps.pt
        log "Using pre-converted model: $MODEL_NAME"
    else
        log "ERROR: Pre-converted model not found"
        exit 1
    fi
fi

# Convert structure to LAMMPS format
log "Converting structure to LAMMPS format..."
cp $STRUCTURE .
python $SCRIPT_DIR/convert_to_lammps.py $(basename $STRUCTURE) -o bzy.data

# Run MD at each temperature
for TEMP in ${TEMPS[@]}; do
    log ""
    log "========================================="
    log "Running MD at ${TEMP}K"
    log "========================================="
    
    # Create temperature-specific directory
    TEMP_DIR=$OUTPUT_DIR/md_${TEMP}K
    mkdir -p $TEMP_DIR
    cd $TEMP_DIR
    
    # Copy necessary files
    cp ../bzy.data .
    cp ../mace_model-lammps.pt .
    
    # Create LAMMPS input from template
    cat $SCRIPT_DIR/mace_md.in | sed "s/TEMP_REPLACE/${TEMP}/g" | sed "s/STEPS_REPLACE/${STEPS}/g" > md_${TEMP}K.in
    
    # Run LAMMPS with appropriate options
    log "Starting LAMMPS for ${TEMP}K..."
    
    if [ "$USE_GPU" = true ]; then
        # GPU-accelerated run
        mpirun -x PATH -x LD_LIBRARY_PATH -np $NCORES lmp -sf gpu -k on g 1 -in md_${TEMP}K.in > lammps_${TEMP}K.log 2>&1
    else
        # CPU-only run
        mpirun -x PATH -x LD_LIBRARY_PATH -np $NCORES lmp -in md_${TEMP}K.in > lammps_${TEMP}K.log 2>&1
    fi
    
    # Check if simulation completed successfully
    if grep -q "Total wall time" lammps_${TEMP}K.log; then
        log "✓ MD at ${TEMP}K completed successfully"
        
        # Basic analysis
        log "  Trajectory: traj_${TEMP}.xyz"
        log "  MSD data: msd_proton_${TEMP}.dat"
        log "  RDF data: rdf_${TEMP}.dat"
    else
        log "✗ MD at ${TEMP}K failed - check lammps_${TEMP}K.log"
    fi
    
    cd ../..
done

# Summary report
log ""
log "========================================="
log "MD simulations completed"
log "========================================="

# Create summary file
cat > $OUTPUT_DIR/summary.txt << EOF
MACE-LAMMPS MD Temperature Scan Summary (TSUBAME)
================================================
Date: $(date)
Model: $MACE_MODEL
Structure: $STRUCTURE
Temperatures: ${TEMPS[@]} K
Steps per simulation: $STEPS
Node type: node_f
GPU acceleration: $USE_GPU

Results:
EOF

for TEMP in ${TEMPS[@]}; do
    if [ -f $OUTPUT_DIR/md_${TEMP}K/final_${TEMP}.data ]; then
        echo "  ${TEMP}K: ✓ Complete" >> $OUTPUT_DIR/summary.txt
    else
        echo "  ${TEMP}K: ✗ Failed" >> $OUTPUT_DIR/summary.txt
    fi
done

echo "" >> $OUTPUT_DIR/summary.txt
echo "Working directory: $WORK_DIR" >> $OUTPUT_DIR/summary.txt
echo "Output copied to: $HOME/mace_lammps_results/" >> $OUTPUT_DIR/summary.txt

log "Summary saved to $OUTPUT_DIR/summary.txt"

log ""
log "All simulations completed!"
log "Results are in: $OUTPUT_DIR"
