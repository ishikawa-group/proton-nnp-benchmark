#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=0:30:00
#$ -N sevennet_get_model

set -euo pipefail

# Use node-local temp cache to avoid shared filesystem quota/cache pressure.
TMP_BASE="/tmp/${USER}/sevennet_get_model_${JOB_ID:-$$}"
mkdir -p "$TMP_BASE"
export TMPDIR="$TMP_BASE"
export PIP_CACHE_DIR="$TMP_BASE/pip-cache"
export CONDA_PKGS_DIRS="$TMP_BASE/conda-pkgs"
cleanup() { rm -rf "$TMP_BASE"; }
trap cleanup EXIT

module purge
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

CONDA_ENV_NAME="sevennet_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
conda activate ${CONDA_ENV_NAME}

pip install --upgrade pip
pip install --upgrade sevenn

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/simulation/04_sevennet_md"
MODEL_DIR="$WORK_DIR/model"
FINETUNE_TAG="${FINETUNE_TAG:-latest}"
FINETUNE_DIR="$ROOT/src/model/04_sevennet/results/$FINETUNE_TAG"
LOCAL_RESULTS_DIR="$WORK_DIR/results"

if [ ! -d "$FINETUNE_DIR" ]; then
    echo "Error: finetune directory not found: $FINETUNE_DIR"
    exit 1
fi

CHECKPOINT=""
for CANDIDATE in \
    "$FINETUNE_DIR/run/checkpoint_best.pth" \
    "$FINETUNE_DIR/run/checkpoints/checkpoint_best.pth" \
    "$FINETUNE_DIR/checkpoints/checkpoint_best.pth"; do
    if [ -f "$CANDIDATE" ]; then
        CHECKPOINT="$CANDIDATE"
        break
    fi
done
if [ -z "$CHECKPOINT" ]; then
    echo "Error: checkpoint_best.pth not found under $FINETUNE_DIR"
    exit 1
fi

RESOLVED_FINETUNE_DIR="$(cd "$FINETUNE_DIR" && pwd -P)"
DEFAULT_RUN_TAG="$(basename "$RESOLVED_FINETUNE_DIR")"
RUN_TAG="${RUN_TAG:-$DEFAULT_RUN_TAG}"
OUT_DIR="$WORK_DIR/results/$RUN_TAG"

mkdir -p "$OUT_DIR"
mkdir -p "$LOCAL_RESULTS_DIR"
mkdir -p "$MODEL_DIR"

# Serial model (for single GPU) - support multiple sevenn CLI variants.
SERIAL_OK=0
if sevenn get_model "$CHECKPOINT" -o "$OUT_DIR/serial.pt" >/dev/null 2>&1; then
    SERIAL_OK=1
elif sevenn get_model "$CHECKPOINT" --output_path "$OUT_DIR/serial.pt" >/dev/null 2>&1; then
    SERIAL_OK=1
elif sevenn get_model "$CHECKPOINT" "$OUT_DIR/serial.pt" >/dev/null 2>&1; then
    SERIAL_OK=1
fi

if [ "$SERIAL_OK" -ne 1 ] || [ ! -f "$OUT_DIR/serial.pt" ]; then
    echo "Error: failed to export SevenNet serial model to $OUT_DIR/serial.pt"
    echo "Please run: sevenn get_model -h and update CLI options."
    exit 1
fi

# Parallel model (for multi-GPU) - support multiple sevenn CLI variants.
PARALLEL_OK=0
if sevenn get_model "$CHECKPOINT" -p -o "$OUT_DIR/parallel" >/dev/null 2>&1; then
    PARALLEL_OK=1
elif sevenn get_model "$CHECKPOINT" --get_parallel --output_path "$OUT_DIR/parallel" >/dev/null 2>&1; then
    PARALLEL_OK=1
elif sevenn get_model "$CHECKPOINT" --parallel -o "$OUT_DIR/parallel" >/dev/null 2>&1; then
    PARALLEL_OK=1
fi

if [ "$PARALLEL_OK" -ne 1 ] || [ ! -d "$OUT_DIR/parallel" ]; then
    echo "Warning: failed to export SevenNet parallel model. Continue with serial model."
    rm -rf "$OUT_DIR/parallel"
    mkdir -p "$OUT_DIR/parallel"
fi

# Fixed paths for repeated MD runs
cp -f "$OUT_DIR/serial.pt" "$MODEL_DIR/serial.pt"
rm -rf "$MODEL_DIR/parallel"
cp -r "$OUT_DIR/parallel" "$MODEL_DIR/parallel"

ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

echo "Using finetuned checkpoint: $CHECKPOINT"
echo "LAMMPS model output: $OUT_DIR"
echo "Fixed serial model: $MODEL_DIR/serial.pt"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
