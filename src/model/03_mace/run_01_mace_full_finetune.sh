#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N mace_finetune
#$ -j y
#$ -o mace_ft_output.log

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

CONDA_ENV_NAME="mace_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
conda activate ${CONDA_ENV_NAME}

pip install --upgrade pip
pip install --upgrade mace-torch matplotlib numpy ase scikit-learn

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/03_mace"
DATA_DIR="$WORK_DIR/data"
RESULT_DIR="$WORK_DIR/results"

PIN_FILE="$WORK_DIR/mace_env_pins.txt"
python - <<'PY' > "$PIN_FILE"
import re
import subprocess

want = {
  "torch",
  "mace-torch",
  "e3nn",
  "numpy",
  "ase",
  "scikit-learn",
  "matplotlib",
}

out = subprocess.check_output(["python", "-m", "pip", "freeze"], text=True)
lines = []
for line in out.splitlines():
  m = re.match(r"^([A-Za-z0-9_.-]+)==(.+)$", line.strip())
  if not m:
    continue
  pkg = m.group(1).lower()
  if pkg in want:
    lines.append(line.strip())

for item in sorted(set(lines), key=str.lower):
  print(item)
PY
echo "Wrote pinned runtime deps: $PIN_FILE"

TRAIN_FILE="$DATA_DIR/train.xyz"
TEST_FILE="$DATA_DIR/test.xyz"
VALID_FILE="$DATA_DIR/valid.xyz"
FOUNDATION_MODEL="$WORK_DIR/mace_pretrain_model/mace-mpa-0-medium.model"
FOUNDATION_NAME="${FOUNDATION_NAME:-medium}"
E0S_FILE="$WORK_DIR/isolated/e0s.json"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: missing dataset files:"
  echo "  $TRAIN_FILE"
  echo "  $TEST_FILE"
  echo "Run run_00_get_dataset.sh first."
  exit 1
fi
if [ ! -s "$E0S_FILE" ]; then
  echo "Error: missing E0s file: $E0S_FILE"
  exit 1
fi

if [ -s "$VALID_FILE" ]; then
  VALID_ARGS=(--valid_file="$VALID_FILE" --valid_fraction=0.0)
  echo "Using validation file: $VALID_FILE"
else
  VALID_ARGS=(--valid_fraction=0.1)
  echo "No valid.xyz found; using valid_fraction=0.1"
fi

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$RESULT_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$RESULT_DIR/latest"

# Convert E0s keys to atomic numbers for MACE if needed.
MACE_E0S_FILE="$OUT_DIR/e0s_mace.json"
python3 - "$E0S_FILE" "$MACE_E0S_FILE" <<'PY'
import json
import sys

inp, out = sys.argv[1], sys.argv[2]
z_map = {"H": 1, "O": 8, "Y": 39, "Zr": 40, "Ba": 56}
data = json.load(open(inp))
converted = {}
for k, v in data.items():
    try:
        z = int(k)
    except ValueError:
        if k not in z_map:
            raise SystemExit(f"Unsupported E0 key: {k}")
        z = z_map[k]
    converted[str(z)] = float(v)
with open(out, "w") as f:
    json.dump(converted, f, indent=2)
    f.write("\n")
print(f"Prepared MACE E0 file: {out}")
PY

# Avoid inherited setting causing unexpected torch.load behavior.
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

if [ -f "$FOUNDATION_MODEL" ]; then
  FOUNDATION_ARG="$FOUNDATION_MODEL"
  echo "Using local foundation model: $FOUNDATION_MODEL"
else
  FOUNDATION_ARG="$FOUNDATION_NAME"
  echo "Using built-in foundation key: $FOUNDATION_ARG"
fi

echo "multiheads_finetuning=$MULTIHEADS_FINETUNING, E0s=$MACE_E0S_FILE"

mace_run_train \
  --name="MACE_finetuned" \
  --foundation_model="$FOUNDATION_ARG" \
  --multiheads_finetuning=false \
  --train_file="$TRAIN_FILE" \
  "${VALID_ARGS[@]}" \
  --test_file="$TEST_FILE" \
  --config_type_weights='{"Default":1.0}' \
  --E0s="$MACE_E0S_FILE" \
  --model="MACE" \
  --hidden_irreps='128x0e + 128x1o' \
  --r_max=5.0 \
  --energy_weight=1.0 \
  --forces_weight=1.0 \
  --lr=0.001 \
  --scaling="rms_forces_scaling" \
  --batch_size=64 \
  --max_num_epochs=350 \
  --ema \
  --ema_decay=0.99 \
  --amsgrad \
  --default_dtype="float64" \
  --device=cuda \
  --seed=123 \
  --plot_frequency=10 \
  --results_dir="$OUT_DIR" \
  --log_dir="$OUT_DIR" \
  --model_dir="$OUT_DIR" \
  2>&1 | tee "$OUT_DIR/training.log"

MODEL_PATH=$(find "$OUT_DIR" -name "*.model" -type f | head -1)
if [ -n "$MODEL_PATH" ]; then
  unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD
    mace_eval_configs \
      --configs="$TEST_FILE" \
      --model="$MODEL_PATH" \
      --output="$OUT_DIR/test_predictions.xyz" \
      2>&1 | tee -a "$OUT_DIR/evaluation.log"

    python3 "$WORK_DIR/02_plot_mace_results.py" \
      --ref "$TEST_FILE" \
      --pred "$OUT_DIR/test_predictions.xyz" \
      --out_dir "$OUT_DIR" \
      2>&1 | tee -a "$OUT_DIR/evaluation.log"
fi

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $RESULT_DIR/latest"
