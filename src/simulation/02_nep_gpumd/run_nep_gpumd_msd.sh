#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N proton_diffusion_BZY
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/11.8.0 gcc/14.2.0

PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/GPUMD"
BIN="${BIN:-$ROOT/src/gpumd}"
NEP_POTENTIAL="$PROJECT_ROOT/model/02_nep/results/latest/nep.txt"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"

RESULTS_DIR="$PROJECT_ROOT/simulation/02_nep_gpumd/results"
mkdir -p "$RESULTS_DIR"

RUN_TAG="${RUN_TAG:-job_${JOB_ID:-$(date "+%Y%m%d_%H%M%S")}}"
OUT_DIR="$RESULTS_DIR/$RUN_TAG"
mkdir -p "$OUT_DIR"

# Check inputs
if [ ! -f "$NEP_POTENTIAL" ]; then
    echo "ERROR: NEP potential not found at $NEP_POTENTIAL"; exit 1
fi
if [ ! -f "$MODEL_XYZ" ]; then
    echo "ERROR: model.xyz not found at $MODEL_XYZ"; exit 1
fi
if [ ! -x "$BIN" ]; then
    echo "ERROR: GPUMD binary not executable at $BIN"; exit 1
fi

# Define temperatures - ONE per task
TEMPERATURES=(700 850 1000 1150)
TASK_INDEX=$((SGE_TASK_ID-1))
if [ "$TASK_INDEX" -lt 0 ] || [ "$TASK_INDEX" -ge "${#TEMPERATURES[@]}" ]; then
    echo "ERROR: SGE_TASK_ID=$SGE_TASK_ID out of range for TEMPERATURES (${#TEMPERATURES[@]} entries)"
    exit 1
fi
TEMP=${TEMPERATURES[$TASK_INDEX]}

cd "$OUT_DIR"

# GPU sanity check (helps diagnose random CUDA 100 failures)
echo "Host: $(hostname)"
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found on this node. Likely not a GPU node."
    exit 1
fi
nvidia-smi || { echo "ERROR: No CUDA-capable device visible on this node."; exit 1; }

# Per-task optimization directory (avoid race between array tasks)
OPT_DIR="opt_${SGE_TASK_ID}"
echo "Task ${SGE_TASK_ID}: Performing optimization (build $OPT_DIR)..."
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
cd ..

# MSD production simulation at one temperature
echo "Running MSD production at ${TEMP}K..."
echo "Model : $MODEL_XYZ"
echo "NEP   : $NEP_POTENTIAL"
echo "Run   : $RUN_TAG"
echo "Dir   : results/${RUN_TAG}/T${TEMP}K"
echo "dt(fs): 0.5"
echo "steps : 2000000"
mkdir -p T${TEMP}K
cd T${TEMP}K

cp "../${OPT_DIR}/model.xyz" model.xyz
cp "$NEP_POTENTIAL" nep.txt

cat > run.in <<EOF_IN
potential nep.txt
velocity ${TEMP}
time_step 0.5

ensemble nvt_nhc ${TEMP} ${TEMP} 100

# MSD: H atoms are group 4 in this model (Ba=0, Zr=1, Y=2, O=3, H=4)
compute_msd 20 10000 group 0 4 save_every 100000
dump_thermo 2000
dump_position 2000
dump_exyz 50000
run 2000000
EOF_IN

"$BIN" > gpumd_msd.log 2>&1

echo "MSD production completed for task ${SGE_TASK_ID} at ${TEMP}K."

# Usage:
#   qsub -g tga-ishikawalab  run_nep_gpumd_msd.sh
#   qsub -g tga-ishikawalab -v RUN_TAG=md1 run_nep_gpumd_msd.sh
#   qsub -g tga-ishikawalab -v RUN_TAG=md2 run_nep_gpumd_msd.sh
#
# Notes:
#   - Array tasks are fixed at -t 1-4 for temperatures: 700, 850, 1000, 1150 K.
#   - Outputs are written to: results/<RUN_TAG>/T{TEMP}K
#   - If RUN_TAG is not provided, a timestamp/job-id based name is used.