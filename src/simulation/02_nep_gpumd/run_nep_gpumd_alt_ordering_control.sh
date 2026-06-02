#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=08:00:00
#$ -N nep_alt_ordering
#$ -t 1-3

set -euo pipefail

module purge
module load cuda/11.8.0 gcc/14.2.0

PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
GPUMD_ROOT="$PROJECT_ROOT/model/02_nep/GPUMD"
BIN="${BIN:-$GPUMD_ROOT/src/gpumd}"
NEP_POTENTIAL="$PROJECT_ROOT/model/02_nep/results/latest/nep.txt"
MODEL_XYZ="${MODEL_XYZ:-$PROJECT_ROOT/data/mlmd_structures/alt_seed2/model.xyz}"

TEMP=1000
RESULTS_DIR="$PROJECT_ROOT/simulation/02_nep_gpumd/results"
RUN_TAG="${RUN_TAG:-alt_ordering_${JOB_ID:-$(date "+%Y%m%d_%H%M%S")}}"
OUT_DIR="$RESULTS_DIR/$RUN_TAG"
REP_DIR="$OUT_DIR/rep${SGE_TASK_ID}"
mkdir -p "$REP_DIR"

if [ ! -f "$NEP_POTENTIAL" ]; then
    echo "ERROR: NEP potential not found at $NEP_POTENTIAL"; exit 1
fi
if [ ! -f "$MODEL_XYZ" ]; then
    echo "ERROR: model.xyz not found at $MODEL_XYZ"; exit 1
fi
if [ ! -x "$BIN" ]; then
    echo "ERROR: GPUMD binary not executable at $BIN"; exit 1
fi

echo "Host        : $(hostname)"
nvidia-smi
echo "RUN_TAG     : $RUN_TAG"
echo "Replica     : ${SGE_TASK_ID}"
echo "Temperature : ${TEMP} K"
echo "Model xyz   : $MODEL_XYZ"

cd "$REP_DIR"
cp "$MODEL_XYZ" model.xyz
cp "$NEP_POTENTIAL" nep.txt

cat > run.in <<EOF_IN
potential nep.txt
minimize fire 0.01 1000
velocity ${TEMP}
time_step 0.5
ensemble nvt_nhc ${TEMP} ${TEMP} 100
compute_msd 100 2000 group 0 4 save_every 200000
dump_thermo 5000
dump_position 1000
dump_exyz 50000
run 2000000
EOF_IN

"$BIN" > gpumd_msd.log 2>&1

cat > README.txt <<EOF_TXT
Alternative dopant/proton ordering control for R1-3.

Structure:
$MODEL_XYZ

Protocol:
- NEP/GPUMD
- 1000 K
- 1 ns production
- same MSD setting as production runs
- replica ${SGE_TASK_ID}/3
EOF_TXT

echo "Alternative ordering control completed: $REP_DIR"

# Usage:
#   qsub -g tga-ishikawalab -v RUN_TAG=alt_ordering_seed2_01 src/simulation/02_nep_gpumd/run_nep_gpumd_alt_ordering_control.sh
