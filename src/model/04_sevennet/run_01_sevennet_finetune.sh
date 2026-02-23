#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N sevennet_finetune
#$ -j y
#$ -o sevennet_ft_output.log

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"
DATASET="$WORK_DIR/data/train.xyz"
TEST_DATA="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/sevennet_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"

if [ ! -f "$DATASET" ] || [ ! -f "$TEST_DATA" ]; then
  echo "Error: dataset files missing. Expected:"
  echo "  $DATASET"
  echo "  $TEST_DATA"
  echo "Run run_00_get_dataset.sh first."
  exit 1
fi

mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir "sevenn==0.11.0"

if ! command -v sevenn >/dev/null 2>&1; then
  echo "Error: sevenn CLI not found in temporary venv."
  exit 1
fi

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$ROOT/result/sevennet/finetune/$TIMESTAMP"
LINK_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
mkdir -p "$LOCAL_RESULTS_DIR"
ln -sfn "$OUT_DIR" "$LINK_DIR"

cd "$WORK_DIR" || exit 1

# 1) Create config from template (sevenn==0.11.0 expects: sevenn input.yaml)
cp input_full.yaml input.yaml

# Point training/validation data to extxyz files
sed -i "s|^  load_trainset_path:.*|  load_trainset_path: [\"$DATASET\"]|" input.yaml
if rg -n "^  #load_validset_path:" input.yaml >/dev/null 2>&1; then
  sed -i "s|^  #load_validset_path:.*|  load_validset_path: [\"$TEST_DATA\"]|" input.yaml
elif rg -n "^  load_validset_path:" input.yaml >/dev/null 2>&1; then
  sed -i "s|^  load_validset_path:.*|  load_validset_path: [\"$TEST_DATA\"]|" input.yaml
fi

# 2) Train / finetune
sevenn input.yaml -s

# Move outputs to timestamped dir
if [ -d checkpoints ]; then
  mv checkpoints "$OUT_DIR"/
fi
if [ -d sevenn_data ]; then
  mv sevenn_data "$OUT_DIR"/
fi
if [ -d logs ]; then
  mv logs "$OUT_DIR"/
fi
if [ -f input.yaml ]; then
  cp input.yaml "$OUT_DIR"/
fi

# 4) Evaluate (inference)
CHECKPOINT="$OUT_DIR/checkpoints/checkpoint_best.pth"
if [ -f "$CHECKPOINT" ]; then
  if command -v sevenn_inference >/dev/null 2>&1; then
    sevenn_inference "$CHECKPOINT" "$TEST_DATA"
    if [ -d inference_results ]; then
      mv inference_results "$OUT_DIR"/
    fi
  else
    echo "sevenn_inference not found; skip inference step."
  fi
fi
