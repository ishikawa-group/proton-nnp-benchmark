#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=04:00:00
#$ -N sevennet_export
#$ -j y
#$ -o sevennet_export.log

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"
RESULT_DIR="${1:-$WORK_DIR/results/latest}"
RUN_DIR="$RESULT_DIR/run"
DATA_FILE="${2:-$WORK_DIR/data/valid.extxyz}"
CHECKPOINT="${3:-$RUN_DIR/checkpoint_best.pth}"
OUT_DIR="$RUN_DIR/inference_results"

if [ ! -f "$DATA_FILE" ]; then
  echo "Error: data file not found: $DATA_FILE"
  exit 1
fi
if [ ! -f "$CHECKPOINT" ]; then
  echo "Error: checkpoint not found: $CHECKPOINT"
  exit 1
fi

JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/sevennet_export_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"

mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir "sevenn==0.11.0" ase numpy pandas tqdm

python3 "$WORK_DIR/03_export_pointwise_errors.py" \
  --trajectory "$DATA_FILE" \
  --checkpoint "$CHECKPOINT" \
  --output_dir "$OUT_DIR"

echo "Done. Output directory: $OUT_DIR"
