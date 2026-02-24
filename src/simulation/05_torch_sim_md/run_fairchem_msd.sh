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
PYTHON="$HOME/.local/micromamba/envs/ts312/bin/python"
TEMPERATURES=(700 850 1000 1150)

TASK_INDEX=$((SGE_TASK_ID - 1))
TEMP="${TEMPERATURES[$TASK_INDEX]}"

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=fairchem  temp=${TEMP}K"
echo "================================================"

cd "$WORK_DIR"
if [ ! -x "$PYTHON" ]; then
    echo "ERROR: micromamba env not found: $PYTHON"
    echo "Create once on login node:"
    echo "  micromamba create -n ts312 python=3.12 -y"
    echo "  micromamba run -n ts312 pip install torch torch-sim-atomistic fairchem-core"
    exit 1
fi
"$PYTHON" run_torch_sim_msd.py \
    --model fairchem \
    --temp "$TEMP" \
    --steps 20000 \
    --timestep 0.0005 \
    --model-xyz "$MODEL_XYZ"

echo "Task ${SGE_TASK_ID} done: fairchem at ${TEMP}K"

MICROMAMBA_BIN="${MICROMAMBA_BIN:-$HOME/.local/bin/micromamba}"
if [ -x "$MICROMAMBA_BIN" ]; then
    "$MICROMAMBA_BIN" env remove -n ts312 -y || true
    "$MICROMAMBA_BIN" clean --all -y || true
fi
