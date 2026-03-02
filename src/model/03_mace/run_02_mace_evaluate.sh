#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=04:00:00
#$ -N mace_evaluate
#$ -j y
#$ -o mace_eval_output.log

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

pip install --upgrade pip
pip install --upgrade mace-torch matplotlib numpy ase scikit-learn

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/03_mace"
RESULT_DIR="$WORK_DIR/results"
TEST_FILE="${TEST_FILE:-$WORK_DIR/data/test.xyz}"
TARGET_RUN_DIR="${MACE_RUN_DIR:-$RESULT_DIR/latest}"

if [ ! -d "$TARGET_RUN_DIR" ]; then
  echo "Error: target run directory not found: $TARGET_RUN_DIR"
  echo "Set MACE_RUN_DIR=/abs/path/to/a/results/<timestamp> directory, or run finetune first."
  exit 1
fi

if [ ! -f "$TEST_FILE" ]; then
  echo "Error: test file not found: $TEST_FILE"
  exit 1
fi

MODEL_PATH="${MACE_MODEL:-}"
if [ -z "$MODEL_PATH" ]; then
  MODEL_PATH=$(find "$TARGET_RUN_DIR/" -maxdepth 2 -type f -name "*.model" 2>/dev/null | head -1)
fi

if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
  echo "Error: finetuned model not found."
  echo "Looked under: $TARGET_RUN_DIR/"
  echo "Set MACE_MODEL=/abs/path/to/model.model to override."
  exit 1
fi

OUT_DIR="${EVAL_OUT_DIR:-$TARGET_RUN_DIR}"
mkdir -p "$OUT_DIR"
PRED_FILE="$OUT_DIR/test_predictions.xyz"

echo "================================================"
echo "Evaluating MACE model"
echo "Run dir   : $TARGET_RUN_DIR"
echo "Model     : $MODEL_PATH"
echo "Test file : $TEST_FILE"
echo "Output    : $OUT_DIR"
echo "================================================"

unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

mace_eval_configs \
  --configs="$TEST_FILE" \
  --model="$MODEL_PATH" \
  --output="$PRED_FILE" \
  2>&1 | tee "$OUT_DIR/evaluation.log"

python3 "$WORK_DIR/02_plot_mace_results.py" \
  --ref "$TEST_FILE" \
  --pred "$PRED_FILE" \
  --out_dir "$OUT_DIR" \
  2>&1 | tee -a "$OUT_DIR/evaluation.log"

echo "Evaluation done"
echo "Predictions: $PRED_FILE"
echo "Summary plot: $OUT_DIR/summary_2x2.png"

# Usage:
#   qsub -g tga-ishikawalab run_02_mace_evaluate.sh
#   qsub -g tga-ishikawalab -v MACE_RUN_DIR=/abs/path/to/results/20260303_120000 run_02_mace_evaluate.sh
#   qsub -g tga-ishikawalab -v MACE_MODEL=/abs/path/to/model.model run_02_mace_evaluate.sh
#   qsub -g tga-ishikawalab -v TEST_FILE=/abs/path/to/test.xyz run_02_mace_evaluate.sh
