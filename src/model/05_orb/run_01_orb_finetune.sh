#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N orb_finetune
#$ -j y
#$ -o orb_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/05_orb"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: dataset files missing. Run run_00_get_dataset.sh first."
  exit 1
fi

JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/orb_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"
mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir "orb-models" "ase"

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

# ORB finetune via Python API
python - <<PYEOF 2>&1 | tee "$OUT_DIR/training.log"
import torch
from ase.io import read
from orb_models.forcefield import pretrained
from orb_models.forcefield.calculator import ORBCalculator
from orb_models.finetune import finetune

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

train_data = read("$TRAIN_FILE", index=":")
test_data  = read("$TEST_FILE",  index=":")
print(f"Train: {len(train_data)}  Test: {len(test_data)}")

model = pretrained.orb_v2(device=device)

finetune(
    model=model,
    train_data=train_data,
    val_data=test_data,
    output_dir="$OUT_DIR",
    num_epochs=100,
    batch_size=8,
    lr=1e-4,
    energy_weight=1.0,
    forces_weight=10.0,
    device=device,
)

print("ORB finetune complete.")
PYEOF

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
