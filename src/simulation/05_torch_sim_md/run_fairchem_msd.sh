#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_fairchem_msd
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
TEMPERATURES=(700 850 1000 1150)
CONDA_ROOT="$WORK_DIR/.conda"
CONDA_ENV_PREFIX="$CONDA_ROOT/envs/fairchem312"
CONDA_PKGS_DIR="$CONDA_ROOT/pkgs"
LOCK_DIR="$CONDA_ROOT/locks/fairchem312.lock"
FAIRCHEM_CORE_VERSION="${FAIRCHEM_CORE_VERSION:-2.14.0}"
FAIRCHEM_MODEL_NAME="${FAIRCHEM_MODEL_NAME:-esen-md-direct-all-omol}"
TORCH_SIM_VERSION="${TORCH_SIM_VERSION:-0.5.2}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"

TASK_INDEX=$((SGE_TASK_ID - 1))
TEMP="${TEMPERATURES[$TASK_INDEX]}"
CHECKPOINT_ARG=""

FAIRCHEM_LATEST_DIR="$PROJECT_ROOT/model/05_fairchem/results/latest"
FC_CKPT=$(find "$FAIRCHEM_LATEST_DIR" -maxdepth 4 -type f \( -name "*best*.pt" -o -name "*best*.pth" -o -name "checkpoint*.pt" -o -name "checkpoint*.pth" -o -name "*.pt" -o -name "*.pth" \) 2>/dev/null | head -1)
if [ -n "$FC_CKPT" ]; then
    CHECKPOINT_ARG="--checkpoint $FC_CKPT"
fi

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=fairchem  temp=${TEMP}K"
if [ -n "$CHECKPOINT_ARG" ]; then
    echo "Checkpoint: $FC_CKPT"
else
    echo "Checkpoint: pretrained"
fi
echo "================================================"

cd "$WORK_DIR"
mkdir -p "$CONDA_PKGS_DIR" "$CONDA_ROOT/envs" "$CONDA_ROOT/locks" "$WORK_DIR/.tmp"
export CONDA_PKGS_DIRS="$CONDA_PKGS_DIR"
export TMPDIR="$WORK_DIR/.tmp"
export XDG_CACHE_HOME="$WORK_DIR/.cache"
export PIP_CACHE_DIR="$WORK_DIR/.cache/pip"
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"
while ! mkdir "$LOCK_DIR" 2>/dev/null; do sleep 5; done
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
if [ ! -x "$CONDA_ENV_PREFIX/bin/python" ]; then
    conda create -p "$CONDA_ENV_PREFIX" python=3.12 -y --solver classic
fi
MISSING_MODULES=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util; mods=['numpy','ase','torch','torch_sim','fairchem']; print(' '.join([m for m in mods if importlib.util.find_spec(m) is None]))")
if [ -n "$MISSING_MODULES" ]; then
    echo "Installing missing modules: $MISSING_MODULES"
    conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --upgrade pip
    conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==${TORCH_VERSION}"
    conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir numpy ase "torch-sim-atomistic[fairchem]==${TORCH_SIM_VERSION}" "fairchem-core==${FAIRCHEM_CORE_VERSION}"
fi

TORCH_INFO_RAW=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import torch; c=torch.version.cuda; print('torch', torch.__version__, 'cuda', c)")
TORCH_BASE_VERSION=$(printf '%s\n' "$TORCH_INFO_RAW" | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | head -n 1)
TORCH_CUDA_TAG=$(printf '%s\n' "$TORCH_INFO_RAW" | grep -Eo 'cu[0-9]+' | head -n 1)

if [ -z "$TORCH_BASE_VERSION" ] || [ -z "$TORCH_CUDA_TAG" ]; then
    echo "Error: failed to detect torch/cuda version in conda env."
    conda run -p "$CONDA_ENV_PREFIX" python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
    exit 1
fi
PYG_WHL_INDEX="https://data.pyg.org/whl/torch-${TORCH_BASE_VERSION}+${TORCH_CUDA_TAG}.html"
conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir torch-scatter -f "$PYG_WHL_INDEX"
conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir torch-sparse -f "$PYG_WHL_INDEX"

conda run -p "$CONDA_ENV_PREFIX" python - <<'PY'
import torch
import torch_scatter
import torch_sparse
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "torch_scatter: ok", "torch_sparse: ok")
PY

rmdir "$LOCK_DIR" 2>/dev/null || true
trap - EXIT
# shellcheck disable=SC2086
conda run -p "$CONDA_ENV_PREFIX" python run_torch_sim_msd.py \
    --model fairchem \
    --model-name "$FAIRCHEM_MODEL_NAME" \
    --temp "$TEMP" \
    --steps 20000 \
    --timestep 0.0005 \
    --traj-format extxyz \
    --traj-freq 200 \
    --thermo-freq 50 \
    --model-xyz "$MODEL_XYZ" \
    $CHECKPOINT_ARG

echo "Task ${SGE_TASK_ID} done: fairchem at ${TEMP}K"
