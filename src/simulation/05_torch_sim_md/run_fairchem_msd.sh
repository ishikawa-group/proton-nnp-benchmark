#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_fairchem_msd
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0
module load python/3.11 || true

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
VENV_DIR="${TMPDIR:-$WORK_DIR}/.venv_torchsim_${JOB_ID:-$$}_${SGE_TASK_ID:-0}"
PYTHON="$VENV_DIR/bin/python"
CLEANUP_VENV="${CLEANUP_VENV:-1}"
TEMPERATURES=(700 850 1000 1150)

cleanup_env() {
    if [ "$CLEANUP_VENV" = "1" ] && [ -d "$VENV_DIR" ]; then
        rm -rf "$VENV_DIR"
    fi
}
trap cleanup_env EXIT

ensure_env() {
    if [ ! -x "$PYTHON" ]; then
        python3 -m venv "$VENV_DIR"
    fi
    "$PYTHON" -m pip install --upgrade pip
    "$PYTHON" -c "import torch" >/dev/null 2>&1 || "$PYTHON" -m pip install torch
    "$PYTHON" -c "import torch_sim" >/dev/null 2>&1 || "$PYTHON" -m pip install torch-sim-atomistic
    "$PYTHON" -c "import fairchem" >/dev/null 2>&1 || "$PYTHON" -m pip install fairchem-core
}

TASK_INDEX=$((SGE_TASK_ID - 1))
TEMP="${TEMPERATURES[$TASK_INDEX]}"

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=fairchem  temp=${TEMP}K"
echo "================================================"

cd "$WORK_DIR"
ensure_env
"$PYTHON" run_torch_sim_msd.py \
    --model fairchem \
    --temp "$TEMP" \
    --steps 20000 \
    --timestep 0.0005 \
    --model-xyz "$MODEL_XYZ"

echo "Task ${SGE_TASK_ID} done: fairchem at ${TEMP}K"
