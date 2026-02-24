#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N proton_diffusion_BZY
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/GPUMD"
BIN="$ROOT/src/gpumd"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
NEP_POTENTIAL="$PROJECT_ROOT/model/02_nep/results/latest/nep.txt"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"

# Determine shared RUN_TAG for this job array submission (md_1, md_2, ...)
RESULTS_DIR="$PROJECT_ROOT/simulation/02_nep_gpumd/results"
mkdir -p "$RESULTS_DIR"
_RUN_TAG_FILE="/tmp/run_tag_${JOB_ID:-$$}"
(
    flock -x 200
    if [ ! -f "$_RUN_TAG_FILE" ]; then
        N=1
        while [ -d "$RESULTS_DIR/md_${N}" ]; do
            N=$((N+1))
        done
        echo "md_${N}" > "$_RUN_TAG_FILE"
        mkdir -p "$RESULTS_DIR/md_${N}"
    fi
) 200>"$RESULTS_DIR/.run_tag.lock"
RUN_TAG="$(cat "$_RUN_TAG_FILE")"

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

cd "$RESULTS_DIR/$RUN_TAG"

# Use one shared optimized structure for all temperature-array tasks in this RUN_TAG
OPT_DIR="shared_opt"
(
    flock -x 200
    if [ -f "$OPT_DIR/model.xyz" ]; then
        echo "Task ${SGE_TASK_ID}: Reusing existing optimized structure in $OPT_DIR"
        exit 0
    fi
    echo "Task ${SGE_TASK_ID}: Performing optimization (build $OPT_DIR)..."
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
) 200>/tmp/opt_lock_${RUN_TAG}

# MSD production simulation at one temperature
echo "Running MSD production at ${TEMP}K..."
echo "Model : $MODEL_XYZ"
echo "NEP   : $NEP_POTENTIAL"
echo "Dir   : results/$RUN_TAG/T${TEMP}K/msd"
mkdir -p T${TEMP}K/msd
cd T${TEMP}K/msd

cp "../../${OPT_DIR}/model.xyz" model.xyz
cp "$NEP_POTENTIAL" nep.txt

cat > run.in <<EOF_IN
potential nep.txt
velocity ${TEMP}
time_step 0.5

ensemble nvt_nhc ${TEMP} ${TEMP} 100

# MSD: H atoms are group 4 in this model (Ba=0, Zr=1, Y=2, O=3, H=4)
compute_msd 20 10000 group 0 4
dump_thermo 1000
dump_position 100
dump_exyz 10000
run 4000000
EOF_IN

"$BIN" > gpumd_msd.log 2>&1

echo "MSD production completed for task ${SGE_TASK_ID} at ${TEMP}K."
