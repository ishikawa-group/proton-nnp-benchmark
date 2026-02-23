#!/bin/bash
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=0:30:00
#$ -N sevennet_get_model

module purge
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
FINETUNE_TAG="${FINETUNE_TAG:-latest}"
FINETUNE_DIR="$ROOT/src/model/04_sevennet/results/$FINETUNE_TAG"
RUN_TAG="${RUN_TAG:-$FINETUNE_TAG}"
OUT_DIR="$ROOT/result/sevennet/lammps/$RUN_TAG"
LOCAL_RESULTS_DIR="$ROOT/src/simulation/04_sevennet_md/results"

if [ ! -d "$FINETUNE_DIR" ]; then
    echo "Error: finetune directory not found: $FINETUNE_DIR"
    exit 1
fi

CHECKPOINT=""
for CANDIDATE in \
    "$FINETUNE_DIR/run/checkpoint_best.pth" \
    "$FINETUNE_DIR/run/checkpoints/checkpoint_best.pth" \
    "$FINETUNE_DIR/checkpoints/checkpoint_best.pth"; do
    if [ -f "$CANDIDATE" ]; then
        CHECKPOINT="$CANDIDATE"
        break
    fi
done
if [ -z "$CHECKPOINT" ]; then
    echo "Error: checkpoint_best.pth not found under $FINETUNE_DIR"
    exit 1
fi

mkdir -p "$OUT_DIR"
mkdir -p "$LOCAL_RESULTS_DIR"
ln -sfn "$OUT_DIR" "$ROOT/result/sevennet/lammps/latest"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

# Serial model (for single GPU)
sevenn get_model "$CHECKPOINT" --output_path "$OUT_DIR/serial.pt"

# Parallel model (for multi-GPU)
sevenn get_model "$CHECKPOINT" --get_parallel --output_path "$OUT_DIR/parallel"

