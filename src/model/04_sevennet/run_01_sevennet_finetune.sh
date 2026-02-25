#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N sevennet_finetune
#$ -j y
#$ -o sevennet_ft_output.log

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"
DATASET="$WORK_DIR/data/train.extxyz"
VALID_DATA="$WORK_DIR/data/valid.extxyz"
LEGACY_TEST_DATA="$WORK_DIR/data/test.extxyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
JOB_TAG="${JOB_ID:-manual}_$$"
TMP_BASE="/tmp/${USER:-$(id -un)}/sevennet_${JOB_TAG}"
TMP_VENV="$TMP_BASE/venv"

# Backward compatibility: old dataset generator used test.extxyz.
if [ ! -f "$VALID_DATA" ] && [ -f "$LEGACY_TEST_DATA" ]; then
  cp "$LEGACY_TEST_DATA" "$VALID_DATA"
fi

if [ ! -f "$DATASET" ] || [ ! -f "$VALID_DATA" ]; then
  echo "Error: dataset files missing. Expected:"
  echo "  $DATASET"
  echo "  $VALID_DATA"
  echo "Run run_00_get_dataset.sh first."
  exit 1
fi

mkdir -p "$TMP_BASE"
python3 -m venv "$TMP_VENV"
source "$TMP_VENV/bin/activate"
trap 'deactivate >/dev/null 2>&1 || true; rm -rf "$TMP_BASE"' EXIT

export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1
python -m pip install --no-cache-dir --upgrade pip
python -m pip install --no-cache-dir "sevenn==0.11.0" matplotlib scipy tqdm ase

if ! command -v sevenn >/dev/null 2>&1; then
  echo "Error: sevenn CLI not found in temporary venv."
  exit 1
fi

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$ROOT/result/sevennet/finetune/$TIMESTAMP"
LINK_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
RUN_DIR="$OUT_DIR/run"
mkdir -p "$OUT_DIR"
mkdir -p "$LOCAL_RESULTS_DIR"
mkdir -p "$RUN_DIR"
ln -sfn "$OUT_DIR" "$LINK_DIR"
ln -sfn "$OUT_DIR" "$ROOT/result/sevennet/finetune/latest"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

cd "$RUN_DIR" || exit 1

# 1) Create config from template (sevenn==0.11.0 expects: sevenn input.yaml)
cp "$WORK_DIR/input_full.yaml" input.yaml

# Point training/validation data to extxyz files
sed -i "s|^  load_trainset_path:.*|  load_trainset_path: [\"$DATASET\"]|" input.yaml
sed -i "s|^  #load_validset_path:.*|  load_validset_path: [\"$VALID_DATA\"]|" input.yaml
sed -i "s|^  load_validset_path:.*|  load_validset_path: [\"$VALID_DATA\"]|" input.yaml

# 2) Train / finetune
sevenn input.yaml -s

# 4) Evaluate (inference)
CHECKPOINT="$RUN_DIR/checkpoint_best.pth"
if [ -f "$CHECKPOINT" ]; then
  python3 "$WORK_DIR/02_plot_evaluate.py" \
    --trajectory "$VALID_DATA" \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUT_DIR/plots"
fi

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $ROOT/result/sevennet/finetune/latest"
