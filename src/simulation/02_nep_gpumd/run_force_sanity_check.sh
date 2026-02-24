#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=00:30:00
#$ -N gpumd_force_check

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
ROOT="$PROJECT_ROOT/model/02_nep/GPUMD"
BIN="$ROOT/src/gpumd"
NEP_POTENTIAL="${NEP_POTENTIAL:-$PROJECT_ROOT/model/02_nep/results/latest/nep.txt}"
MODEL_XYZ="${MODEL_XYZ:-$PROJECT_ROOT/data/mlmd_structures/model.xyz}"
REPLICATE="${REPLICATE:-2 2 2}"

WORK_DIR="$PROJECT_ROOT/simulation/02_nep_gpumd/results/force_check"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

if [ ! -x "$BIN" ]; then
    echo "ERROR: GPUMD binary not executable: $BIN"
    exit 1
fi
if [ ! -f "$NEP_POTENTIAL" ]; then
    echo "ERROR: NEP potential not found: $NEP_POTENTIAL"
    exit 1
fi
if [ ! -f "$MODEL_XYZ" ]; then
    echo "ERROR: model.xyz not found: $MODEL_XYZ"
    exit 1
fi

cp "$MODEL_XYZ" model.xyz
cp "$NEP_POTENTIAL" nep.txt

cat > run.in <<EOF_IN
replicate ${REPLICATE}
potential nep.txt
dump_force 1
run 1
EOF_IN

echo "Running force sanity check..."
"$BIN" > gpumd_force_check.log 2>&1

if [ ! -f force.out ]; then
    echo "ERROR: force.out was not generated. Check gpumd_force_check.log"
    exit 1
fi

echo "Summarizing force magnitude..."
python3 "$PROJECT_ROOT/simulation/02_nep_gpumd/check_force_magnitude.py" \
    --force force.out \
    --model model.xyz \
    --first-frame-only

echo "Done. Outputs in: $WORK_DIR"
