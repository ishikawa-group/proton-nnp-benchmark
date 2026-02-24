#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_mace_msd
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
PYTHON="$HOME/.local/micromamba/envs/ts312/bin/python"
TEMPERATURES=(700 850 1000 1150)

TASK_INDEX=$((SGE_TASK_ID - 1))
TEMP="${TEMPERATURES[$TASK_INDEX]}"

CHECKPOINT_ARG=""
CKPT=$(find "$PROJECT_ROOT/model/03_mace/results/latest" -maxdepth 1 -name "*.model" 2>/dev/null | head -1)
if [ -n "$CKPT" ]; then
    CHECKPOINT_ARG="--checkpoint $CKPT"
fi

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=mace  temp=${TEMP}K"
if [ -n "$CHECKPOINT_ARG" ]; then
    echo "Checkpoint: $CKPT"
else
    echo "Checkpoint: pretrained"
fi
echo "================================================"

cd "$WORK_DIR"
MICROMAMBA_BIN="${MICROMAMBA_BIN:-$HOME/.local/bin/micromamba}"
if [ ! -x "$MICROMAMBA_BIN" ]; then
    echo "ERROR: micromamba not found at $MICROMAMBA_BIN"
    exit 1
fi
if [ ! -x "$PYTHON" ]; then
    "$MICROMAMBA_BIN" create -n ts312 python=3.12 -y
    "$MICROMAMBA_BIN" run -n ts312 pip install torch torch-sim-atomistic mace-torch
fi
# shellcheck disable=SC2086
"$PYTHON" run_torch_sim_msd.py \
    --model mace \
    --temp "$TEMP" \
    --steps 20000 \
    --timestep 0.0005 \
    --model-xyz "$MODEL_XYZ" \
    $CHECKPOINT_ARG

echo "Task ${SGE_TASK_ID} done: mace at ${TEMP}K"
