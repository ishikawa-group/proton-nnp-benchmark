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
CHECKPOINT="$ROOT/result/sevennet/finetune/<timestamp>/checkpoints/checkpoint_best.pth"
OUT_DIR="$ROOT/result/sevennet/lammps/<timestamp>"
mkdir -p "$OUT_DIR"

# Serial model (for single GPU)
sevenn get_model "$CHECKPOINT" --output_path "$OUT_DIR/serial.pt"

# Parallel model (for multi-GPU)
sevenn get_model "$CHECKPOINT" --get_parallel --output_path "$OUT_DIR/parallel"

