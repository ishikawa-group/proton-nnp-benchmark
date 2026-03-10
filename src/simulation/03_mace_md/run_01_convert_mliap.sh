#!/bin/bash
#$ -cwd
#$ -l cpu_8=1
#$ -l h_rt=0:30:00
#$ -N mace_export_lammps_model

set -euo pipefail

module purge
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

CONDA_ENV_NAME="mace_env"
if ! conda info --envs | grep -q ${CONDA_ENV_NAME}; then
    conda create -y -n ${CONDA_ENV_NAME} python=3.10
fi
conda activate ${CONDA_ENV_NAME}

MACE_TORCH_VERSION="${MACE_TORCH_VERSION:-0.3.14}"
pip install --upgrade pip
pip install "mace-torch==${MACE_TORCH_VERSION}"

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/simulation/03_mace_md"
MODEL_DIR="$WORK_DIR/model"
FINETUNE_TAG="${FINETUNE_TAG:-latest}"
FINETUNE_DIR="$ROOT/src/model/03_mace/results/$FINETUNE_TAG"
if [ ! -d "$FINETUNE_DIR" ]; then
    echo "Error: finetune directory not found: $FINETUNE_DIR"
    exit 1
fi

LATEST_RUN=$(cd "$FINETUNE_DIR" && pwd -P)

MODEL_PATH=$(find "$LATEST_RUN" -type f -name "*.model" -print0 | xargs -0 ls -1t 2>/dev/null | head -1)
if [ -z "$MODEL_PATH" ]; then
    echo "Error: no .model file found in $LATEST_RUN"
    exit 1
fi

DEFAULT_RUN_TAG=$(basename "$LATEST_RUN")
RUN_TAG="${RUN_TAG:-$DEFAULT_RUN_TAG}"
OUT_DIR="$WORK_DIR/results/$RUN_TAG"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
mkdir -p "$OUT_DIR"
mkdir -p "$LOCAL_RESULTS_DIR"
mkdir -p "$MODEL_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

# Export TorchScript model for LAMMPS ML-MACE pair_style.
# Some MACE versions do not support --output, so run in OUT_DIR and rename.
cd "$OUT_DIR" || exit 1
python -m mace.cli.create_lammps_model "$MODEL_PATH"

GEN_FILE=""
if [ -f "${MODEL_PATH}-lammps.pt" ]; then
    GEN_FILE="${MODEL_PATH}-lammps.pt"
elif [ -f "$(basename "$MODEL_PATH")-lammps.pt" ]; then
    GEN_FILE="$(basename "$MODEL_PATH")-lammps.pt"
else
    GEN_FILE="$(find . -maxdepth 1 -type f -name "*-lammps.pt" -print0 | xargs -0 ls -1t 2>/dev/null | head -1)"
fi

if [ -z "$GEN_FILE" ] || [ ! -f "$GEN_FILE" ]; then
    echo "Error: create_lammps_model did not produce *-lammps.pt in $OUT_DIR"
    exit 1
fi

mv -f "$GEN_FILE" model-lammps.pt
cp -f model-lammps.pt "$MODEL_DIR/model-lammps.pt"

echo "Source model: $MODEL_PATH"
echo "LAMMPS model written to: $OUT_DIR/model-lammps.pt"
echo "Fixed model updated: $MODEL_DIR/model-lammps.pt"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
