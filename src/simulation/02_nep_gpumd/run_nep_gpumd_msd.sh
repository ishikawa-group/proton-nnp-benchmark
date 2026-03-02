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
STATUS_DIR="$OUT_DIR/_status"
mkdir -p "$STATUS_DIR"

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
TASK_STATUS_FILE="$STATUS_DIR/task_${SGE_TASK_ID}_${TEMP}K.status"

on_error() {
    local line_no="$1"
    {
        echo "status=FAILED"
        echo "task_id=${SGE_TASK_ID:-NA}"
        echo "temperature=${TEMP}K"
        echo "host=$(hostname)"
        echo "line=$line_no"
        echo "time=$(date '+%F %T')"
    } > "$TASK_STATUS_FILE"
}
trap 'on_error $LINENO' ERR

{
    echo "status=STARTED"
    echo "task_id=${SGE_TASK_ID:-NA}"
    echo "temperature=${TEMP}K"
    echo "host=$(hostname)"
    echo "time=$(date '+%F %T')"
} > "$TASK_STATUS_FILE"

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
echo "steps : 4200000 (equil 200000 + prod 4000000)"
mkdir -p T${TEMP}K
cd T${TEMP}K

cp "../${OPT_DIR}/model.xyz" model.xyz
cp "$NEP_POTENTIAL" nep.txt

cat > run.in <<EOF_IN
potential nep.txt
velocity ${TEMP}
time_step 0.5

# 100 ps equilibration with Langevin thermostat (200000 steps at 0.5 fs)
ensemble nvt_lan ${TEMP} ${TEMP} 100
run 1000000

# production for diffusion statistics
ensemble nvt_nhc ${TEMP} ${TEMP} 100

# MSD: H atoms are group 4 in this model (Ba=0, Zr=1, Y=2, O=3, H=4)
compute_msd 10 20000 group 0 4 save_every 200000
dump_thermo 4000
dump_position 4000
dump_exyz 50000
run 4000000
EOF_IN

MAX_RETRIES="${MAX_RETRIES:-2}"
attempt=1
while true; do
    if "$BIN" > gpumd_msd.log 2>&1; then
        break
    fi

    if [ "$attempt" -ge "$MAX_RETRIES" ]; then
        echo "ERROR: GPUMD failed after ${MAX_RETRIES} attempts at ${TEMP}K"
        exit 1
    fi

    echo "WARN: GPUMD failed at ${TEMP}K (attempt ${attempt}/${MAX_RETRIES}), retrying..."
    attempt=$((attempt+1))
    sleep 5
done

echo "MSD production completed for task ${SGE_TASK_ID} at ${TEMP}K."
{
    echo "status=DONE"
    echo "task_id=${SGE_TASK_ID:-NA}"
    echo "temperature=${TEMP}K"
    echo "host=$(hostname)"
    echo "time=$(date '+%F %T')"
} > "$TASK_STATUS_FILE"

# Usage:
#   qsub -g tga-ishikawalab  run_nep_gpumd_msd.sh
#   qsub -g tga-ishikawalab -v RUN_TAG=md1 run_nep_gpumd_msd.sh
#   qsub -g tga-ishikawalab -v RUN_TAG=md2 run_nep_gpumd_msd.sh
#
# Notes:
#   - Array tasks are fixed at -t 1-4 for temperatures: 700, 850, 1000, 1150 K.
#   - Outputs are written to: results/<RUN_TAG>/T{TEMP}K
#   - If RUN_TAG is not provided, a timestamp/job-id based name is used.
#   - Per-task status files are written to: results/<RUN_TAG>/_status/
#     (task_<SGE_TASK_ID>_<TEMP>K.status)