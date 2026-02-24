#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N orb_finetune
#$ -j y
#$ -o orb_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/all_models/06_orb"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
CONDA_ROOT="$WORK_DIR/.conda"
CONDA_ENV_PREFIX="$CONDA_ROOT/envs/orb312"
CONDA_PKGS_DIR="$CONDA_ROOT/pkgs"
LOCK_DIR="$CONDA_ROOT/locks/orb312.lock"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: dataset files missing. Run run_00_get_dataset.sh first."
  exit 1
fi

mkdir -p "$CONDA_PKGS_DIR" "$CONDA_ROOT/envs" "$CONDA_ROOT/locks" "$WORK_DIR/.tmp"
export CONDA_PKGS_DIRS="$CONDA_PKGS_DIR"
export TMPDIR="$WORK_DIR/.tmp"
export XDG_CACHE_HOME="$WORK_DIR/.cache"
export PIP_CACHE_DIR="$WORK_DIR/.cache/pip"
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"

while ! mkdir "$LOCK_DIR" 2>/dev/null; do sleep 5; done
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

if [ ! -x "$CONDA_ENV_PREFIX/bin/python" ]; then
  conda create -p "$CONDA_ENV_PREFIX" python=3.12 -y --solver classic
fi

MISSING_MODULES=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util; mods=['numpy','ase','torch','orb_models','pynanoflann']; print(' '.join([m for m in mods if importlib.util.find_spec(m) is None]))")
if [ -n "$MISSING_MODULES" ]; then
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --upgrade pip
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==${TORCH_VERSION}"
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir numpy ase orb-models pynanoflann
fi

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
TRAINING_LOG="$OUT_DIR/training.log"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

exec > >(tee -a "$TRAINING_LOG") 2>&1
echo "[INFO] ORB finetune job started: $(date '+%F %T')"
echo "[INFO] WORK_DIR=$WORK_DIR"
echo "[INFO] OUT_DIR=$OUT_DIR"

PY_SCRIPT="$OUT_DIR/run_orb_finetune.py"
cat > "$PY_SCRIPT" <<PYEOF
import torch
from ase.io import read
from orb_models.forcefield import pretrained
from orb_models.finetune import finetune

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)

train_data = read("$TRAIN_FILE", index=":")
test_data  = read("$TEST_FILE",  index=":")
print(f"Train: {len(train_data)}  Test: {len(test_data)}", flush=True)
if len(train_data) == 0 or len(test_data) == 0:
  raise RuntimeError("Empty dataset detected: train.xyz or test.xyz has 0 frames")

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

print("ORB finetune complete.", flush=True)
PYEOF

# ORB finetune via Python API (official orb_models.finetune)
conda run --no-capture-output -p "$CONDA_ENV_PREFIX" python -u "$PY_SCRIPT"

CKPT_COUNT=$(find "$OUT_DIR" -type f \( -name "*.pt" -o -name "*.pth" -o -name "*.ckpt" \) | wc -l | tr -d ' ')
if [ "$CKPT_COUNT" -eq 0 ]; then
  echo "[ERROR] Finetune finished but no checkpoint file (*.pt/*.pth/*.ckpt) found in $OUT_DIR"
  exit 1
fi
echo "[INFO] Found $CKPT_COUNT checkpoint file(s) in $OUT_DIR"

echo "[INFO] ORB finetune job finished: $(date '+%F %T')"
echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
