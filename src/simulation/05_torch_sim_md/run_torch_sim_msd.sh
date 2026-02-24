#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_msd_benchmark
#$ -t 1-12

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0
module load python/3.12 || true

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
VENV_DIR="${TMPDIR:-$WORK_DIR}/.venv_torchsim_${JOB_ID:-$$}_${SGE_TASK_ID:-0}"
PYTHON="$VENV_DIR/bin/python"
CLEANUP_VENV="${CLEANUP_VENV:-1}"

# 3 models × 4 temperatures = 12 tasks
MODELS=(mace fairchem sevennet)
TEMPERATURES=(700 850 1000 1150)

TASK_INDEX=$((SGE_TASK_ID - 1))
MODEL_INDEX=$((TASK_INDEX / 4))
TEMP_INDEX=$((TASK_INDEX % 4))

MODEL="${MODELS[$MODEL_INDEX]}"
TEMP="${TEMPERATURES[$TEMP_INDEX]}"

cleanup_env() {
    if [ "$CLEANUP_VENV" = "1" ] && [ -d "$VENV_DIR" ]; then
        rm -rf "$VENV_DIR"
    fi
}
trap cleanup_env EXIT

ensure_env() {
    if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
        echo "ERROR: torch-sim-atomistic requires Python >= 3.12"
        echo "Current python3: $(python3 --version 2>/dev/null || echo 'not found')"
        exit 1
    fi
    if [ ! -x "$PYTHON" ]; then
        python3 -m venv "$VENV_DIR"
    fi
    "$PYTHON" -m pip install --upgrade pip
    "$PYTHON" -c "import torch" >/dev/null 2>&1 || "$PYTHON" -m pip install torch
    "$PYTHON" -c "import torch_sim" >/dev/null 2>&1 || "$PYTHON" -m pip install torch-sim-atomistic
    case "$MODEL" in
        mace)
            "$PYTHON" -c "import mace" >/dev/null 2>&1 || "$PYTHON" -m pip install mace-torch
            ;;
        fairchem)
            "$PYTHON" -c "import fairchem" >/dev/null 2>&1 || "$PYTHON" -m pip install fairchem-core
            ;;
        sevennet)
            "$PYTHON" -c "import sevenn" >/dev/null 2>&1 || "$PYTHON" -m pip install sevenn
            ;;
    esac
}

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=${MODEL}  temp=${TEMP}K"
echo "Checkpoint: model package default"
echo "================================================"

cd "$WORK_DIR"
ensure_env

# shellcheck disable=SC2086
"$PYTHON" run_torch_sim_msd.py \
    --model     "$MODEL" \
    --temp      "$TEMP" \
    --steps     20000 \
    --timestep  0.0005 \
    --model-xyz "$MODEL_XYZ"

echo "Task ${SGE_TASK_ID} done: ${MODEL} at ${TEMP}K"
