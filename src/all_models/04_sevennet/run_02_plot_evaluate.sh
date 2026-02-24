#!/bin/bash

# SevenNet Model Evaluation Script (official CLI)

module purge
module load cuda/12.1.0
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

CONDA_ENV_NAME="sevennet_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
conda activate ${CONDA_ENV_NAME}

pip install --upgrade pip
pip install --upgrade sevenn

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"

if [ -z "$1" ]; then
  echo "Usage: $0 <finetune_result_dir>"
  exit 1
fi

RESULT_DIR="$1"
CHECKPOINT="$RESULT_DIR/checkpoints/checkpoint_best.pth"
TEST_DATA="$WORK_DIR/data/test.xyz"

cd "$WORK_DIR" || exit 1

sevenn inference "$CHECKPOINT" "$TEST_DATA"

# Move inference results to result dir
if [ -d inference_results ]; then
  mv inference_results "$RESULT_DIR"/
fi
