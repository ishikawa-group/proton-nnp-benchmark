#!/bin/bash
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=0:30:00
#$ -N mace_convert_mliap

module purge
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

CONDA_ENV_NAME="mace_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
conda activate ${CONDA_ENV_NAME}

pip install --upgrade pip
pip install --upgrade mace-torch

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
LATEST_RUN=$(ls -1dt "$ROOT"/result/mace/finetune/* 2>/dev/null | head -1)
if [ -z "$LATEST_RUN" ]; then
    echo "Error: no finetune run found under $ROOT/result/mace/finetune"
    exit 1
fi

MODEL_PATH=$(find "$LATEST_RUN" -type f -name "*.model" | head -1)
if [ -z "$MODEL_PATH" ]; then
    echo "Error: no .model file found in $LATEST_RUN"
    exit 1
fi

TIMESTAMP=$(basename "$LATEST_RUN")
OUT_DIR="$ROOT/result/mace/lammps/$TIMESTAMP"
mkdir -p "$OUT_DIR"

# Convert to MLIAP format
python -m mace.cli.create_lammps_model "$MODEL_PATH" --format=mliap --output "$OUT_DIR/model.mliap.pt"

echo "Source model: $MODEL_PATH"
echo "MLIAP model written to: $OUT_DIR/model.mliap.pt"
