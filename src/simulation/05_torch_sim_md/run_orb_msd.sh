#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_orb_msd
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
TEMPERATURES=(700 850 1000 1150)
ORB_MODEL_NAME="${ORB_MODEL_NAME:-orb_v3_conservative_inf_omat}"
CONDA_ROOT="$WORK_DIR/.conda"
CONDA_ENV_PREFIX="$CONDA_ROOT/envs/ts312"
CONDA_PKGS_DIR="$CONDA_ROOT/pkgs"
LOCK_DIR="$CONDA_ROOT/locks/ts312.lock"

TASK_INDEX=$((SGE_TASK_ID - 1))
TEMP="${TEMPERATURES[$TASK_INDEX]}"
CHECKPOINT_ARG=""

ORB_CANDIDATES=(
    "$PROJECT_ROOT/model/05_orb/results/latest/checkpoint.pt"
    "$PROJECT_ROOT/model/05_orb/results/latest/orb_model.pt"
    "$PROJECT_ROOT/all_models/05_orb/results/latest/checkpoint.pt"
    "$PROJECT_ROOT/all_models/05_orb/results/latest/orb_model.pt"
)
for candidate in "${ORB_CANDIDATES[@]}"; do
    if [ -f "$candidate" ]; then
        CHECKPOINT_ARG="--checkpoint $candidate"
        ORB_CKPT="$candidate"
        break
    fi
done

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=orb  temp=${TEMP}K"
echo "ORB model name: ${ORB_MODEL_NAME}"
if [ -n "$CHECKPOINT_ARG" ]; then
    echo "Checkpoint: $ORB_CKPT"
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
MISSING_MODULES=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util; mods=['numpy','ase','torch','torch_sim','orb_models']; print(' '.join([m for m in mods if importlib.util.find_spec(m) is None]))")
if [ -n "$MISSING_MODULES" ]; then
    echo "Installing missing modules: $MISSING_MODULES"
    conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir numpy ase torch torch-sim-atomistic orb-models
fi
rmdir "$LOCK_DIR" 2>/dev/null || true
trap - EXIT
# shellcheck disable=SC2086
conda run -p "$CONDA_ENV_PREFIX" python run_torch_sim_msd.py \
    --model orb \
    --model-name "$ORB_MODEL_NAME" \
    --temp "$TEMP" \
    --steps 20000 \
    --timestep 0.0005 \
    --traj-format extxyz \
    --traj-freq 200 \
    --thermo-freq 50 \
    --model-xyz "$MODEL_XYZ" \
    $CHECKPOINT_ARG

echo "Task ${SGE_TASK_ID} done: orb at ${TEMP}K"
