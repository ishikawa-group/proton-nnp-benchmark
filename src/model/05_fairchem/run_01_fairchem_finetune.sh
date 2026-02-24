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
FAIRCHEM_MODEL_NAME="${FAIRCHEM_MODEL_NAME:-esen_backbone}"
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
echo "Using FairChem model class: $FAIRCHEM_MODEL_NAME"

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

# Write YAML config for eSEN finetune
cat > "$OUT_DIR/config.yaml" <<EOF
trainer: forces

dataset:
  train:
    src: $TRAIN_FILE
    format: ase
  val:
    src: $TEST_FILE
    format: ase

model:
  name: $FAIRCHEM_MODEL_NAME
  finetune: true

optim:
  batch_size: 8
  eval_batch_size: 8
  num_workers: 4
  lr_initial: 1.0e-4
  max_epochs: 100
  scheduler: ReduceLROnPlateau
  mode: min
  factor: 0.8
  patience: 5
  min_lr: 1.0e-6

outputs:
  energy:
    level: system
    property: energy
  forces:
    level: atom
    property: forces
    train_on_free_atoms: true

loss_functions:
  - energy:
      fn: mae
      coefficient: 1.0
  - forces:
      fn: l2mae
      coefficient: 10.0

evaluation_metrics:
  primary_metric: forces_mae
  metrics:
    energy:
      - mae
    forces:
      - mae
      - cosine_similarity

logger: tensorboard
run_dir: $OUT_DIR
identifier: fairchem_bzy_finetune
checkpoint_every: 5
EOF

# Run finetune (official CLI)
conda run -p "$CONDA_ENV_PREFIX" fairchem \
  --config-yml "$OUT_DIR/config.yaml" \
  --mode train \
  2>&1 | tee "$OUT_DIR/training.log"

rmdir "$LOCK_DIR" 2>/dev/null || true
trap - EXIT

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
