#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=00:30:00
#$ -N gpumd_force_check

set -euo pipefail

module purge
module load cuda/11.8.0 gcc/14.2.0

PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
ROOT="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/GPUMD"
BIN="${BIN:-$ROOT/src/gpumd}"
NEP_POTENTIAL="${NEP_POTENTIAL:-$PROJECT_ROOT/model/02_nep/results/latest/nep.txt}"
MODEL_XYZ="${MODEL_XYZ:-$PROJECT_ROOT/data/mlmd_structures/model_2x2x2.xyz}"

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
    echo "ERROR: supercell model.xyz not found: $MODEL_XYZ"
    exit 1
fi

cp "$MODEL_XYZ" model.xyz
cp "$NEP_POTENTIAL" nep.txt

rm -f force.out run.in
cat > run.in <<EOF_IN
potential nep.txt
velocity 300
time_step 0.5
ensemble nvt_nhc 300 300 100
dump_force 1
run 10
EOF_IN

echo "Running force sanity check on prebuilt supercell..."
set +e
"$BIN" > force_supercell.log 2>&1
rc=$?
set -e

if [ $rc -ne 0 ]; then
    echo "ERROR: supercell force check failed with exit code $rc"
    echo "Check: $WORK_DIR/force_supercell.log"
    echo "---- force_supercell.log (tail) ----"
    tail -n 60 force_supercell.log || true
    echo "------------------------------------"
    exit $rc
fi

if [ ! -f force.out ]; then
    echo "ERROR: force.out was not generated. Check force_supercell.log"
    exit 1
fi

cp force.out force_supercell.out
echo "Summarizing supercell force ..."
python3 "$PROJECT_ROOT/simulation/02_nep_gpumd/check_force_magnitude.py" \
    --force force_supercell.out \
    --model model.xyz \
    --first-frame-only

echo "Done. Outputs in: $WORK_DIR"
echo "- force_supercell.log"
echo "- force_supercell.out"
