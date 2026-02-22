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
RESULT_DIR="$ROOT/result/mace/finetune"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
FOUNDATIONS_REPO="${FOUNDATIONS_REPO:-https://github.com/ACEsuit/mace-foundations.git}"
FOUNDATIONS_DIR="${FOUNDATIONS_DIR:-$WORK_DIR/mace_foundations}"

TRAIN_FILE="$DATA_DIR/train.xyz"
TEST_FILE="$DATA_DIR/test.xyz"
FOUNDATION_MODEL="$WORK_DIR/mace_pretrain_model/mace-mpa-0-medium.model"
FOUNDATION_NAME="${FOUNDATION_NAME:-mace-mh-1}"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: missing dataset files:"
  echo "  $TRAIN_FILE"
  echo "  $TEST_FILE"
  echo "Run run_00_get_dataset.sh first."
  exit 1
fi

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$RESULT_DIR/$TIMESTAMP"
LINK_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
mkdir -p "$LOCAL_RESULTS_DIR"
ln -sfn "$OUT_DIR" "$LINK_DIR"

# Avoid inherited setting causing unexpected torch.load behavior.
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

if [ -f "$FOUNDATION_MODEL" ]; then
  FOUNDATION_ARG="$FOUNDATION_MODEL"
  echo "Using local foundation model: $FOUNDATION_MODEL"
else
  if [ ! -d "$FOUNDATIONS_DIR/.git" ]; then
    git clone --depth 1 "$FOUNDATIONS_REPO" "$FOUNDATIONS_DIR"
  else
    git -C "$FOUNDATIONS_DIR" pull --ff-only
  fi

  if command -v git-lfs >/dev/null 2>&1 || git lfs version >/dev/null 2>&1; then
    git -C "$FOUNDATIONS_DIR" lfs pull
  fi

  MH1_MODEL=$(
    find "$FOUNDATIONS_DIR" -type f \
      \( -name "*mh-1*.model" -o -name "*mh_1*.model" -o -name "*mh-1*.pt" -o -name "*mh_1*.pt" \) \
      | head -1
  )

  if [ -n "$MH1_MODEL" ] && [ -f "$MH1_MODEL" ]; then
    if head -n 1 "$MH1_MODEL" | grep -q "git-lfs.github.com/spec"; then
      if command -v git-lfs >/dev/null 2>&1 || git lfs version >/dev/null 2>&1; then
        git -C "$FOUNDATIONS_DIR" lfs pull
      fi
    fi
  fi

  if [ -n "$MH1_MODEL" ] && [ -f "$MH1_MODEL" ] && ! head -n 1 "$MH1_MODEL" | grep -q "git-lfs.github.com/spec"; then
    FOUNDATION_ARG="$MH1_MODEL"
    echo "Using mace-foundations model path: $FOUNDATION_ARG"
  else
    echo "Error: mh-1 model file not found in $FOUNDATIONS_DIR"
    echo "Tried repo: $FOUNDATIONS_REPO"
    echo "Set FOUNDATION_MODEL=/abs/path/to/mace-mh-1.model and resubmit."
    exit 1
  fi
fi

# Some cluster profiles export this and trigger torch warnings/behavior changes.
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD

mace_run_train \
  --name="MACE_finetuned" \
  --foundation_model="$FOUNDATION_ARG" \
  --train_file="$TRAIN_FILE" \
  --valid_fraction=0.0 \
  --test_file="$TEST_FILE" \
  --config_type_weights='{"Default":1.0}' \
  --E0s="average" \
  --model="MACE" \
  --hidden_irreps='128x0e + 128x1o' \
  --r_max=5.0 \
  --energy_weight=1.0 \
  --forces_weight=1.0 \
  --lr=0.01 \
  --scaling="rms_forces_scaling" \
  --batch_size=32 \
  --max_num_epochs=100 \
  --stage_two \
  --start_stage_two=60 \
  --ema \
  --ema_decay=0.99 \
  --amsgrad \
  --restart_latest \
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
    mace_eval_configs \
      --configs="$TEST_FILE" \
      --model="$MODEL_PATH" \
      --output="$OUT_DIR/test_predictions.xyz" \
      2>&1 | tee -a "$OUT_DIR/evaluation.log"
fi

conda deactivate
