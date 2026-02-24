#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_fairchem_msd
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
PYTHON="python3"
TEMPERATURES=(700 850 1000 1150)

TASK_INDEX=$((SGE_TASK_ID - 1))
TEMP="${TEMPERATURES[$TASK_INDEX]}"

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=fairchem  temp=${TEMP}K"
echo "================================================"

cd "$WORK_DIR"
"$PYTHON" run_torch_sim_msd.py \
    --model fairchem \
    --temp "$TEMP" \
    --steps 20000 \
    --timestep 0.0005 \
    --model-xyz "$MODEL_XYZ"

echo "Task ${SGE_TASK_ID} done: fairchem at ${TEMP}K"
