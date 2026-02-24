#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N metatomic_finetune
#$ -j y
#$ -o metatomic_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/09_metatomic"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: dataset files missing. Run run_00_get_dataset.sh first."
  exit 1
fi

JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/metatomic_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"
mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

pip install --no-cache-dir --upgrade pip
# metatomic finetune is done through the MACE backend with metatensor output
pip install --no-cache-dir "metatomic-torch" "mace-torch" "metatensor-torch" "ase"

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

# Finetune a MACE model and export as metatomic TorchScript
# Step 1: MACE finetune (reuse MACE config, output to metatomic format)
python - <<PYEOF 2>&1 | tee "$OUT_DIR/training.log"
import torch
from ase.io import read
from mace.calculators.foundations_models import mace_mp
from mace.tools import torch_tools
import subprocess, sys, os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

train_data = read("$TRAIN_FILE", index=":")
test_data  = read("$TEST_FILE",  index=":")
print(f"Train: {len(train_data)}  Test: {len(test_data)}")

# Run mace_run_train to produce a finetuned .model
cmd = [
    sys.executable, "-m", "mace.cli.run_train",
    f"--name=metatomic_MACE",
    f"--foundation_model=medium",
    f"--multiheads_finetuning=false",
    f"--train_file=$TRAIN_FILE",
    f"--valid_fraction=0.0",
    f"--test_file=$TEST_FILE",
    f"--config_type_weights={{\"Default\":1.0}}",
    f"--model=MACE",
    f"--hidden_irreps=128x0e + 128x1o",
    f"--r_max=5.0",
    f"--batch_size=8",
    f"--max_num_epochs=100",
    f"--lr=0.01",
    f"--device=cuda",
    f"--results_dir=$OUT_DIR",
    f"--log_dir=$OUT_DIR",
    f"--model_dir=$OUT_DIR",
]
subprocess.run(cmd, check=True)

# Step 2: Export as metatomic TorchScript model
import glob
model_files = glob.glob("$OUT_DIR/*.model")
if model_files:
    from metatomic.torch import export
    model_path = model_files[0]
    raw = torch.load(model_path, map_location=device)
    export(raw, "$OUT_DIR/model.pt")
    print(f"Exported metatomic model: $OUT_DIR/model.pt")
else:
    print("WARNING: no .model file found for metatomic export")
PYEOF

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
