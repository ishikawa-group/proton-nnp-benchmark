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

run_case() {
    local case_name="$1"
    local use_replicate="$2"

    rm -f force.out run.in
    cat > run.in <<EOF_IN
${use_replicate}
potential nep.txt
velocity 300
time_step 0.5
ensemble nvt_nhc 300 300 100
dump_force 1
run 10
EOF_IN

    echo "Running ${case_name} ..."
    set +e
    "$BIN" > "${case_name}.log" 2>&1
    rc=$?
    set -e

    if [ $rc -ne 0 ]; then
        echo "ERROR: ${case_name} failed with exit code $rc"
        echo "Check: $WORK_DIR/${case_name}.log"
        return $rc
    fi
    if [ ! -f force.out ]; then
        echo "ERROR: ${case_name} did not generate force.out"
        echo "Check: $WORK_DIR/${case_name}.log"
        return 1
    fi

    cp force.out "force_${case_name}.out"
    echo "Summarizing ${case_name} ..."
    python3 "$PROJECT_ROOT/simulation/02_nep_gpumd/check_force_magnitude.py" \
        --force "force_${case_name}.out" \
        --model model.xyz \
        --first-frame-only
}

echo "Case 1/2: no replicate (baseline)"
run_case "baseline" ""

echo "Case 2/2: replicate ${REPLICATE}"
run_case "replicate" "replicate ${REPLICATE}"

echo "Done. Outputs in: $WORK_DIR"
echo "- baseline.log / force_baseline.out"
echo "- replicate.log / force_replicate.out"
