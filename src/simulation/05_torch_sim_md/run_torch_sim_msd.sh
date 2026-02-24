#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_msd_benchmark
#$ -t 1-12

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
PYTHON="$HOME/.local/micromamba/envs/ts312/bin/python"

# 3 models × 4 temperatures = 12 tasks
MODELS=(mace fairchem sevennet)
TEMPERATURES=(700 850 1000 1150)

TASK_INDEX=$((SGE_TASK_ID - 1))
MODEL_INDEX=$((TASK_INDEX / 4))
TEMP_INDEX=$((TASK_INDEX % 4))

MODEL="${MODELS[$MODEL_INDEX]}"
TEMP="${TEMPERATURES[$TEMP_INDEX]}"

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=${MODEL}  temp=${TEMP}K"
echo "Checkpoint: model package default"
echo "================================================"

cd "$WORK_DIR"
MICROMAMBA_BIN="${MICROMAMBA_BIN:-$HOME/.local/bin/micromamba}"
if [ ! -x "$MICROMAMBA_BIN" ]; then
    echo "ERROR: micromamba not found at $MICROMAMBA_BIN"
    exit 1
fi
if [ ! -x "$PYTHON" ]; then
    "$MICROMAMBA_BIN" create -n ts312 python=3.12 -y
    "$MICROMAMBA_BIN" run -n ts312 pip install torch torch-sim-atomistic mace-torch fairchem-core sevenn
fi

# shellcheck disable=SC2086
"$PYTHON" run_torch_sim_msd.py \
    --model     "$MODEL" \
    --temp      "$TEMP" \
    --steps     20000 \
    --timestep  0.0005 \
    --model-xyz "$MODEL_XYZ"

echo "Task ${SGE_TASK_ID} done: ${MODEL} at ${TEMP}K"
