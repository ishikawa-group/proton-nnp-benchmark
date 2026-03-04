#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_sevennet_msd
#$ -t 1-4

set -euo pipefail

module purge
module load cuda/12.1.0 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
TEMPERATURES=(700 850 1000 1150)
RESULTS_DIR="$WORK_DIR/results"
RUN_TAG="${RUN_TAG:-job_${JOB_ID:-$(date "+%Y%m%d_%H%M%S")}}"
OUT_DIR="$RESULTS_DIR/$RUN_TAG"
OPT_DIR="$OUT_DIR/opt_${SGE_TASK_ID}"
CONDA_ROOT="$WORK_DIR/.conda"
CONDA_PKGS_DIR="$CONDA_ROOT/pkgs"
LOCK_DIR="$CONDA_ROOT/locks/ts312_sevennet.lock"
CONDA_ENV_NAME="ts312_sevennet"
CONDA_ENV_PREFIX="$CONDA_ROOT/envs/$CONDA_ENV_NAME"
CLEANUP_SCRIPT="$WORK_DIR/run_cleanup_env.sh"
AUTO_CLEANUP="${AUTO_CLEANUP:-1}"
REMOVE_ENV_AFTER_RUN="${REMOVE_ENV_AFTER_RUN:-0}"
USE_TORCH_COMPILE="${USE_TORCH_COMPILE:-0}"
COMPILE_MODE="${COMPILE_MODE:-reduce-overhead}"

TASK_INDEX=$((SGE_TASK_ID - 1))
if [ "$TASK_INDEX" -lt 0 ] || [ "$TASK_INDEX" -ge "${#TEMPERATURES[@]}" ]; then
    echo "ERROR: SGE_TASK_ID=$SGE_TASK_ID out of range for TEMPERATURES (${#TEMPERATURES[@]} entries)"
    exit 1
fi
TEMP="${TEMPERATURES[$TASK_INDEX]}"
TEMP_DIR="$OUT_DIR/T${TEMP}K"
CHECKPOINT_ARG=""
MODEL_SOURCE="pretrained"

SN_CKPT_DEFAULT="$PROJECT_ROOT/model/04_sevennet/results/latest/run/checkpoint_best.pth"
SN_CKPT="${SEVENNET_CKPT:-$SN_CKPT_DEFAULT}"
if [ ! -f "$SN_CKPT" ]; then
    echo "Error: finetuned SevenNet checkpoint not found: $SN_CKPT"
    echo "Run src/model/04_sevennet/run_01_sevennet_finetune.sh first, or set SEVENNET_CKPT=/abs/path/to/checkpoint_best.pth"
    exit 1
fi
CHECKPOINT_ARG="--checkpoint $SN_CKPT"
MODEL_SOURCE="$SN_CKPT"

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=sevennet  temp=${TEMP}K"
echo "Run tag   : ${RUN_TAG}"
echo "Output dir: ${TEMP_DIR}"
echo "Model used: $MODEL_SOURCE"
echo "Checkpoint: $SN_CKPT"
echo "================================================"

cd "$WORK_DIR"
mkdir -p "$RESULTS_DIR" "$OUT_DIR" "$OPT_DIR" "$TEMP_DIR"

{
    echo "run_tag=$RUN_TAG"
    echo "task_id=${SGE_TASK_ID}"
    echo "temperature_k=$TEMP"
    echo "model_source=$MODEL_SOURCE"
    echo "checkpoint_arg=$CHECKPOINT_ARG"
    echo "timestamp=$(date '+%Y-%m-%d %H:%M:%S')"
} > "$TEMP_DIR/model_used.txt"

echo "Host: $(hostname)"
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found on this node. Likely not a GPU node."
    exit 1
fi
nvidia-smi || { echo "ERROR: No CUDA-capable device visible on this node."; exit 1; }

mkdir -p "$CONDA_PKGS_DIR" "$CONDA_ROOT/envs" "$CONDA_ROOT/locks" "$WORK_DIR/.tmp"
export CONDA_PKGS_DIRS="$CONDA_PKGS_DIR"
export TMPDIR="$WORK_DIR/.tmp"
export XDG_CACHE_HOME="$WORK_DIR/.cache"
export PIP_CACHE_DIR="$WORK_DIR/.cache/pip"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"
while ! mkdir "$LOCK_DIR" 2>/dev/null; do sleep 5; done
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
if [ -x "$CONDA_ENV_PREFIX/bin/python" ]; then
    echo "Using existing conda env: $CONDA_ENV_PREFIX"
else
    echo "Creating/recreating conda env: $CONDA_ENV_PREFIX"
    rm -rf "$CONDA_ENV_PREFIX"
    conda create -y -p "$CONDA_ENV_PREFIX" python=3.12 --solver classic
fi

conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --upgrade pip
conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir \
    sevenn torch-sim-atomistic matplotlib numpy ase scikit-learn

rmdir "$LOCK_DIR" 2>/dev/null || true
trap - EXIT
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD
COMPILE_ARGS=""
if [ "$USE_TORCH_COMPILE" = "1" ]; then
    COMPILE_ARGS="--torch-compile --compile-mode $COMPILE_MODE"
    echo "Torch compile: enabled ($COMPILE_MODE)"
fi
# shellcheck disable=SC2086
conda run -p "$CONDA_ENV_PREFIX" python run_torch_sim_msd.py \
    --model sevennet \
    --temp "$TEMP" \
    --steps 2000000 \
    --timestep 0.0005 \
    --out-dir "$TEMP_DIR" \
    --traj-format h5md \
    --traj-freq 50 \
    --model-xyz "$MODEL_XYZ" \
    $CHECKPOINT_ARG \
    $COMPILE_ARGS

for f in optimized.xyz opt.log; do
    if [ -f "$TEMP_DIR/$f" ]; then
        cp "$TEMP_DIR/$f" "$OPT_DIR/$f"
    fi
done

echo "Task ${SGE_TASK_ID} done: sevennet at ${TEMP}K"

if [ "$REMOVE_ENV_AFTER_RUN" = "1" ] && [ -d "$CONDA_ENV_PREFIX" ]; then
    echo "Removing conda env after run: $CONDA_ENV_PREFIX"
    rm -rf "$CONDA_ENV_PREFIX"
fi

if [ "$AUTO_CLEANUP" = "1" ] && [ "${SGE_TASK_ID:-1}" = "1" ] && [ -n "${JOB_ID:-}" ]; then
    if [ -f "$CLEANUP_SCRIPT" ] && command -v qsub >/dev/null 2>&1; then
        qsub -g tga-ishikawalab -hold_jid "$JOB_ID" "$CLEANUP_SCRIPT" \
            && echo "Submitted cleanup job (hold_jid=$JOB_ID): $CLEANUP_SCRIPT"
    else
        echo "Reminder: run cleanup manually after job: qsub -g tga-ishikawalab $CLEANUP_SCRIPT"
    fi
fi

# Usage:
#   qsub -g tga-ishikawalab run_sevennet_msd.sh
#   qsub -g tga-ishikawalab -v RUN_TAG=md1 run_sevennet_msd.sh
#   qsub -g tga-ishikawalab -v RUN_TAG=md2 run_sevennet_msd.sh
#   qsub -g tga-ishikawalab -v AUTO_CLEANUP=0 run_sevennet_msd.sh
#   qsub -g tga-ishikawalab -v REMOVE_ENV_AFTER_RUN=0 run_sevennet_msd.sh
#
# Notes:
#   - Array tasks are fixed at -t 1-4 for temperatures: 700, 850, 1000, 1150 K.
#   - Outputs are written to: results/<RUN_TAG>/T{TEMP}K
#   - Optimization artifacts are mirrored to: results/<RUN_TAG>/opt_{SGE_TASK_ID}
