#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=24:00:00
#$ -N sevennet_evaluate

# SevenNet evaluation (default: results/latest)

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"
JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/sevennet_plot_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"

DEFAULT_RESULT_DIR="$WORK_DIR/results/latest"
RESULT_DIR="${1:-$DEFAULT_RESULT_DIR}"
CHECKPOINT="$RESULT_DIR/run/checkpoint_best.pth"
TEST_DATA="$WORK_DIR/data/valid.extxyz"

if [ ! -f "$CHECKPOINT" ]; then
  echo "Error: checkpoint not found: $CHECKPOINT"
  echo "Run finetune first or pass explicit result dir."
  exit 1
fi

mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

export PIP_NO_CACHE_DIR=1
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir "sevenn==0.11.0" matplotlib scipy tqdm ase

python3 "$WORK_DIR/02_plot_evaluate.py" \
  --trajectory "$TEST_DATA" \
  --checkpoint "$CHECKPOINT" \
  --output_dir "$RESULT_DIR/plots"
