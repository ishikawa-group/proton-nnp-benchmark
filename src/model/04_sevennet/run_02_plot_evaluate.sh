#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=24:00:00
#$ -N sevennet_evaluate

# SevenNet Model Evaluation Script (official CLI)

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"
JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/sevennet_plot_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"

if [ -z "$1" ]; then
  echo "Usage: $0 <finetune_result_dir>"
  exit 1
fi

RESULT_DIR="$1"
CHECKPOINT="$RESULT_DIR/run/checkpoint_best.pth"
TEST_DATA="$WORK_DIR/data/test.xyz"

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
