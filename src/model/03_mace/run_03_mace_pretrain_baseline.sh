#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=04:00:00
#$ -N mace_pretrain_baseline
#$ -j y
#$ -o mace_pretrain_baseline.log

set -euo pipefail

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

CONDA_ENV_NAME="mace_env"
if ! conda info --envs | grep -q "${CONDA_ENV_NAME}"; then
  conda create -y -n "${CONDA_ENV_NAME}" python=3.10
fi
conda activate "${CONDA_ENV_NAME}"

python -m pip install --upgrade pip
python -m pip install --upgrade mace-torch matplotlib numpy ase scikit-learn

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/03_mace"
TEST_FILE="${TEST_FILE:-$WORK_DIR/data/test.xyz}"
FOUNDATION_MODEL="${FOUNDATION_MODEL:-$WORK_DIR/mace_pretrain_model/mace-mpa-0-medium.model}"
PRETRAIN_MODEL="${PRETRAIN_MODEL:-}"
CACHE_MODEL="${CACHE_MODEL:-$HOME/.cache/mace/20231203mace128L1_epoch199model}"
RESULT_ROOT="$WORK_DIR/baseline_pretrain"
TS=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$RESULT_ROOT/$TS"

if [ -n "$PRETRAIN_MODEL" ] && [ -f "$PRETRAIN_MODEL" ]; then
  MODEL_ARG="$PRETRAIN_MODEL"
  echo "Using explicit pretrain model: $MODEL_ARG"
elif [ -f "$FOUNDATION_MODEL" ]; then
  MODEL_ARG="$FOUNDATION_MODEL"
  echo "Using local foundation model: $MODEL_ARG"
elif [ -f "$CACHE_MODEL" ]; then
  MODEL_ARG="$CACHE_MODEL"
  echo "Using cached foundation model: $MODEL_ARG"
else
  AUTO_CACHE_MODEL=$(find "$HOME/.cache/mace" -maxdepth 2 -type f 2>/dev/null | head -1 || true)
  if [ -n "$AUTO_CACHE_MODEL" ] && [ -f "$AUTO_CACHE_MODEL" ]; then
    MODEL_ARG="$AUTO_CACHE_MODEL"
    echo "Using auto-detected cached model: $MODEL_ARG"
  else
  echo "Error: pretrain model file not found."
  echo "Tried:"
  echo "  PRETRAIN_MODEL=$PRETRAIN_MODEL"
  echo "  FOUNDATION_MODEL=$FOUNDATION_MODEL"
  echo "  CACHE_MODEL=$CACHE_MODEL"
  echo "Set PRETRAIN_MODEL=/abs/path/to/model.model and resubmit."
  exit 1
  fi
fi

if [ ! -f "$TEST_FILE" ]; then
  echo "Error: test file not found: $TEST_FILE"
  exit 1
fi

mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$RESULT_ROOT/latest"
PRED_FILE="$OUT_DIR/test_predictions.xyz"

echo "================================================"
echo "MACE baseline pretrain test"
echo "Model    : $MODEL_ARG"
echo "Test set : $TEST_FILE"
echo "Output   : $OUT_DIR"
echo "================================================"

unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

mace_eval_configs \
  --configs="$TEST_FILE" \
  --model="$MODEL_ARG" \
  --output="$PRED_FILE" \
  2>&1 | tee "$OUT_DIR/evaluation.log"

python3 "$WORK_DIR/02_plot_mace_results.py" \
  --ref "$TEST_FILE" \
  --pred "$PRED_FILE" \
  --out_dir "$OUT_DIR" \
  2>&1 | tee -a "$OUT_DIR/evaluation.log"

echo "Baseline pretrain output: $OUT_DIR"
echo "Updated latest link: $RESULT_ROOT/latest"
