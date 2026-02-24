#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N proton_diffusion_BZY
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/interface-diffusion-nnp/GPUMD"
BIN="$ROOT/src/gpumd"
WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/02_nep_gpumd"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
FINETUNE_TAG="${FINETUNE_TAG:-latest}"
NEP_POTENTIAL="$PROJEC1T_ROOT/model/02_nep/results/$FINETUNE_TAG/nep.txt"
MODEL_XYZ="${MODEL_XYZ:-$PROJECT_ROOT/data/mlmd_structures/model.xyz}"

RUN_TAG="${RUN_TAG:-job_${JOB_ID:-$(date "+%Y%m%d_%H%M%S")}}"
OUT_DIR="$WORK_DIR/results/md/$RUN_TAG"

mkdir -p "$OUT_DIR"
mkdir -p "$WORK_DIR/results/md"
cd "$OUT_DIR"

# Check NEP potential
if [ ! -f "$NEP_POTENTIAL" ]; then
    echo "ERROR: NEP potential not found at $NEP_POTENTIAL"
    exit 1
fi

if [ ! -f "$MODEL_XYZ" ]; then
    echo "ERROR: model.xyz not found at $MODEL_XYZ"
    exit 1
fi

if [ ! -x "$BIN" ]; then
    echo "ERROR: GPUMD binary not executable at $BIN"
    exit 1
fi

# Define temperatures - ONE per task
TEMPERATURES=(700 850 1000 1150)
if [ -z "${SGE_TASK_ID:-}" ]; then
    echo "ERROR: SGE_TASK_ID is not set. Please submit with qsub array task (e.g., -t 1-4)."
    exit 1
fi
if [ "$SGE_TASK_ID" -lt 1 ] || [ "$SGE_TASK_ID" -gt "${#TEMPERATURES[@]}" ]; then
    echo "ERROR: SGE_TASK_ID=$SGE_TASK_ID out of range 1-${#TEMPERATURES[@]}"
    exit 1
fi
TEMP=${TEMPERATURES[$SGE_TASK_ID-1]}

# Shared optimization directory (one build per RUN_TAG)
OPT_DIR="shared_opt"
LOCK_FILE="/tmp/proton_nnp_opt_${RUN_TAG}.lock"

(
    flock -x 200
    if [ -f "$OPT_DIR/model.xyz" ]; then
        echo "Task ${SGE_TASK_ID}: reusing optimized structure in $OPT_DIR"
        exit 0
    fi

    echo "Task ${SGE_TASK_ID}: building optimized structure in $OPT_DIR"
    rm -rf "$OPT_DIR"
    mkdir -p "$OPT_DIR" && cd "$OPT_DIR"
    cp "$MODEL_XYZ" model.xyz
    cp "$NEP_POTENTIAL" nep.txt
    cat > run.in <<EOF_IN
potential nep.txt
minimize fire 0.01 1000
dump_position 1
EOF_IN
    "$BIN" > opt.log 2>&1
) 200>"$LOCK_FILE"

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

# Dumps
dump_position 20000
dump_exyz 100000

run 10000
EOF_IN

"$BIN" > gpumd.log 2>&1

echo "Proton diffusion simulation completed for task ${SGE_TASK_ID} at ${TEMP}K."
