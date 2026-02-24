#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N graphpes_finetune
#$ -j y
#$ -o graphpes_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/08_graphpes"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: dataset files missing. Run run_00_get_dataset.sh first."
  exit 1
fi

JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/graphpes_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"
mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir "graph-pes" "ase"

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

# graph-pes uses a TOML config + graph-pes-train CLI
cat > "$OUT_DIR/config.toml" <<TOML
[model]
  name = "mace-mp"

[data]
  train = "$TRAIN_FILE"
  valid = "$TEST_FILE"

[loss]
  energy_weight = 1.0
  forces_weight = 10.0

[fit]
  max_epochs    = 100
  batch_size    = 8
  learning_rate = 1.0e-4

[logging]
  root_dir = "$OUT_DIR"
TOML

graph-pes-train "$OUT_DIR/config.toml" \
  2>&1 | tee "$OUT_DIR/training.log"

# Locate saved model
MODEL_PATH=$(find "$OUT_DIR" -name "model.pt" | head -1)
if [ -n "$MODEL_PATH" ]; then
  echo "Saved model: $MODEL_PATH"
fi

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
