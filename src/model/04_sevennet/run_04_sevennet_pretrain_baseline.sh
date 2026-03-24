#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=04:00:00
#$ -N sevennet_pretrain_baseline
#$ -j y
#$ -o sevennet_pretrain_baseline.log

set -euo pipefail

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"
PRETRAIN_MODEL="${PRETRAIN_MODEL:-7net-0}"
RESULT_ROOT="$WORK_DIR/baseline_pretrain"
TS=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$RESULT_ROOT/$TS"

if [ -n "${TRAJECTORY:-}" ]; then
  TRAJ_PATH="$TRAJECTORY"
else
  for p in "$WORK_DIR/data/valid.extxyz" "$WORK_DIR/data/test.extxyz" "$WORK_DIR/data/train.extxyz"; do
    if [ -f "$p" ]; then
      TRAJ_PATH="$p"
      break
    fi
  done
fi

if [ ! -f "${TRAJ_PATH:-}" ]; then
  echo "Error: trajectory not found."
  echo "Checked:"
  echo "  $WORK_DIR/data/valid.extxyz"
  echo "  $WORK_DIR/data/test.extxyz"
  echo "  $WORK_DIR/data/train.extxyz"
  echo "Or set explicitly: -v TRAJECTORY=/abs/path/to/xxx.extxyz"
  exit 1
fi

JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/sevennet_pretrain_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"

mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

export PIP_NO_CACHE_DIR=1
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir "sevenn==0.11.0" matplotlib scipy tqdm ase

mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$RESULT_ROOT/latest"

echo "================================================"
echo "SevenNet baseline pretrain test"
echo "Model key/path : $PRETRAIN_MODEL"
echo "Trajectory     : $TRAJ_PATH"
echo "Output         : $OUT_DIR"
echo "================================================"

python3 "$WORK_DIR/02_plot_evaluate.py" \
  --trajectory "$TRAJ_PATH" \
  --checkpoint "$PRETRAIN_MODEL" \
  --output_dir "$OUT_DIR/plots"

echo "Baseline pretrain output: $OUT_DIR"
echo "Updated latest link: $RESULT_ROOT/latest"
