#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N proton_diffusion_BZY
#$ -t 1-4

module purge
module load cuda/11.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
GPUMD_ROOT="$ROOT/src/model/02_nep/GPUMD"
BIN="$GPUMD_ROOT/src/gpumd"
WORK_DIR="$ROOT/src/simulation/02_nep_gpumd"

# Choose model type
MODEL_TYPE="bulk"

# Set NEP potential based on model type
case $MODEL_TYPE in
    "bulk")
        NEP_POTENTIAL="$ROOT/result/nep/finetune/<timestamp>/nep.txt"
        MODEL_XYZ="$ROOT/src/simulation/02_nep_gpumd/model.xyz"
        ;;
    *)
        echo "Unknown MODEL_TYPE: $MODEL_TYPE"; exit 1;;
 esac

cd "$WORK_DIR"

# Create model-specific subdirectory
mkdir -p "$MODEL_TYPE"
cd "$MODEL_TYPE"

# Check NEP potential
if [ ! -f "$NEP_POTENTIAL" ]; then
    echo "ERROR: NEP potential not found at $NEP_POTENTIAL"
    exit 1
fi

# Define temperatures - ONE per task
TEMPERATURES=(900 1000 1100 1200)
TEMP=${TEMPERATURES[$SGE_TASK_ID-1]}

# Optimization directory
OPT_DIR="opt_${SGE_TASK_ID}"
if [ ! -d "$OPT_DIR" ]; then
    echo "Optimizing structure for task ${SGE_TASK_ID}..."
    mkdir -p "$OPT_DIR" && cd "$OPT_DIR"
    cp "$MODEL_XYZ" model.xyz
    cp "$NEP_POTENTIAL" nep.txt
    cat > run.in <<EOF_IN
potential nep.txt
minimize fire 0.01 1000
dump_position 1
EOF_IN
    "$BIN" > opt.log 2>&1
    cd ..
fi

# Proton diffusion simulation at one temperature
echo "Running proton diffusion simulation at ${TEMP}K..."
mkdir -p T${TEMP}K
cd T${TEMP}K

cp "../${OPT_DIR}/model.xyz" model.xyz
cp "$NEP_POTENTIAL" nep.txt

cat > run.in <<EOF_IN
potential nep.txt
velocity ${TEMP}
time_step 0.5

ensemble nvt_nhc ${TEMP} ${TEMP} 100
dump_thermo 10000

# MSD
compute_msd 200 1000 group 0 0 save_every 200000

# RDF
compute_rdf 200 2000 1 2 3.0 300

# SDC
compute_sdc 1 4000 group 0 0

# Dumps
dump_position 20000
dump_exyz 100000

run 4000000
EOF_IN

"$BIN" > gpumd.log 2>&1

echo "Proton diffusion simulation completed for task ${SGE_TASK_ID} at ${TEMP}K."
