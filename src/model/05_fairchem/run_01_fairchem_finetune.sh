#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N fairchem_finetune
#$ -j y
#$ -o fairchem_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/05_fairchem"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: dataset files missing. Run run_00_get_dataset.sh first."
  exit 1
fi

# Install into a temporary venv
JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/fairchem_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"
mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch
pip install --no-cache-dir "fairchem-core" "ase"

# fairchem-core imports torch_scatter at runtime but does not always install it.
# Install torch-scatter from official PyG wheel index matched to torch/cuda.
TORCH_BASE_VERSION=$(python - <<'PY'
import torch
print(torch.__version__.split('+')[0])
PY
)
TORCH_CUDA_TAG=$(python - <<'PY'
import torch
cuda = torch.version.cuda
if not cuda:
    raise SystemExit("Error: installed torch has no CUDA support. Expected CUDA torch wheel.")
print(f"cu{cuda.replace('.', '')}")
PY
)

PYG_WHL_INDEX="https://data.pyg.org/whl/torch-${TORCH_BASE_VERSION}+${TORCH_CUDA_TAG}.html"
pip install --no-cache-dir torch-scatter -f "$PYG_WHL_INDEX"
pip install --no-cache-dir torch-sparse -f "$PYG_WHL_INDEX"

python - <<'PY'
import torch
import torch_scatter
import torch_sparse
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "torch_scatter: ok", "torch_sparse: ok")
PY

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
  name: eSEN-30M-OAM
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
fairchem \
  --config-yml "$OUT_DIR/config.yaml" \
  --mode train \
  2>&1 | tee "$OUT_DIR/training.log"

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
