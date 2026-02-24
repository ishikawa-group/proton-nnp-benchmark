#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N fairchem_finetune
#$ -j y
#$ -o fairchem_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/05_fairchem"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
TEMPLATE_FILE="$WORK_DIR/uma_finetune_template.yaml"
DATA_TEMPLATE_FILE="$WORK_DIR/uma_finetune_data_template.yaml"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-esen-md-direct-all-omol}"
FAIRCHEM_CORE_VERSION="${FAIRCHEM_CORE_VERSION:-2.14.0}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
CONDA_ROOT="$WORK_DIR/.conda"
CONDA_ENV_PREFIX="$CONDA_ROOT/envs/fairchem312"
CONDA_PKGS_DIR="$CONDA_ROOT/pkgs"
LOCK_DIR="$CONDA_ROOT/locks/fairchem312.lock"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: dataset files missing. Run run_00_get_dataset.sh first."
  exit 1
fi

if [ ! -f "$TEMPLATE_FILE" ]; then
  echo "Error: missing template file: $TEMPLATE_FILE"
  exit 1
fi

if [ ! -f "$DATA_TEMPLATE_FILE" ]; then
  echo "Error: missing data template file: $DATA_TEMPLATE_FILE"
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

MISSING_MODULES=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util; mods=['numpy','ase','torch','fairchem']; print(' '.join([m for m in mods if importlib.util.find_spec(m) is None]))")
if [ -n "$MISSING_MODULES" ]; then
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --upgrade pip
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==${TORCH_VERSION}"
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir "fairchem-core==${FAIRCHEM_CORE_VERSION}" ase
fi

# fairchem-core imports torch_scatter at runtime but does not always install it.
# Install torch-scatter from official PyG wheel index matched to torch/cuda.
TORCH_INFO_RAW=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import torch; c=torch.version.cuda; print('torch', torch.__version__, 'cuda', c)")
TORCH_BASE_VERSION=$(printf '%s\n' "$TORCH_INFO_RAW" | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | head -n 1)
TORCH_CUDA_TAG=$(printf '%s\n' "$TORCH_INFO_RAW" | grep -Eo 'cu[0-9]+' | head -n 1)

if [ -z "$TORCH_BASE_VERSION" ] || [ -z "$TORCH_CUDA_TAG" ]; then
  echo "Error: failed to detect torch/cuda version in conda env."
  conda run -p "$CONDA_ENV_PREFIX" python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
  exit 1
fi

PYG_WHL_INDEX="https://data.pyg.org/whl/torch-${TORCH_BASE_VERSION}+${TORCH_CUDA_TAG}.html"
conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir torch-scatter -f "$PYG_WHL_INDEX"
conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir torch-sparse -f "$PYG_WHL_INDEX"

conda run -p "$CONDA_ENV_PREFIX" python - <<'PY'
import torch
import torch_scatter
import torch_sparse
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "torch_scatter: ok", "torch_sparse: ok")
PY
echo "Using FairChem pretrained base model: $BASE_MODEL_NAME"

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

TRAIN_DB="$OUT_DIR/train.db"
VAL_DB="$OUT_DIR/val.db"
conda run -p "$CONDA_ENV_PREFIX" python - <<PY
from ase.io import read
from ase.db import connect

train_src = "$TRAIN_FILE"
val_src = "$TEST_FILE"
train_db = "$TRAIN_DB"
val_db = "$VAL_DB"

def to_db(src, dst):
    frames = read(src, index=":")
    db = connect(dst)
    for atoms in frames:
        db.write(atoms)

to_db(train_src, train_db)
to_db(val_src, val_db)
print("Converted:", train_src, "->", train_db)
print("Converted:", val_src, "->", val_db)
PY

mkdir -p "$OUT_DIR/data"
cp "$TEMPLATE_FILE" "$OUT_DIR/config.yaml"
cp "$DATA_TEMPLATE_FILE" "$OUT_DIR/data/local_data.yaml"

python - <<PY
from pathlib import Path

config_path = Path("$OUT_DIR/config.yaml")
data_path = Path("$OUT_DIR/data/local_data.yaml")

config_text = config_path.read_text()
config_text = config_text.replace("__BASE_MODEL_NAME__", "$BASE_MODEL_NAME")
config_text = config_text.replace("__OUT_DIR__", "$OUT_DIR")
config_path.write_text(config_text)

data_text = data_path.read_text()
data_text = data_text.replace("__TRAIN_DB__", "$TRAIN_DB")
data_text = data_text.replace("__VAL_DB__", "$VAL_DB")
data_path.write_text(data_text)

print("Config written:", config_path)
print("Data config written:", data_path)
PY

if grep -q "__[A-Z_][A-Z_]*__" "$OUT_DIR/config.yaml" "$OUT_DIR/data/local_data.yaml"; then
  echo "Error: unresolved placeholders remain in config.yaml"
  grep "__[A-Z_][A-Z_]*__" "$OUT_DIR/config.yaml" "$OUT_DIR/data/local_data.yaml" || true
  exit 1
fi

conda run -p "$CONDA_ENV_PREFIX" python - <<PY
import yaml

with open("$OUT_DIR/config.yaml", "r") as f:
  cfg = yaml.safe_load(f)

print("Config top-level keys:", sorted(cfg.keys()))
required = {"job", "runner", "train_dataset", "val_dataset"}
missing = sorted(required - set(cfg.keys()))
if missing:
  raise SystemExit(f"Error: generated config missing required keys: {missing}")
PY

# Run finetune (official CLI)
conda run -p "$CONDA_ENV_PREFIX" fairchem \
  -c "$OUT_DIR/config.yaml" \
  2>&1 | tee "$OUT_DIR/training.log"

rmdir "$LOCK_DIR" 2>/dev/null || true
trap - EXIT

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
