#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N nep_finetune

module load cuda/11.8.0 gcc/14.2.0

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv
source .venv/bin/activate
uv pip install ase

NEP_MODEL="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/GPUMD/potentials/nep/nep89_20250409/nep89_20250409.txt"
NEP_RESTART="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/GPUMD/potentials/nep/nep89_20250409/nep89_20250409.restart"
NEP_BIN="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/GPUMD/src/nep"

python 05_nep_finetune_only_train.py results_modelA/04_dft/train.xyz "$NEP_MODEL" "$NEP_RESTART"

mkdir -p results_modelA/05_finetune
mv train.xyz test.xyz model.xyz nep.in nep.restart results_modelA/05_finetune/

cd results_modelA/05_finetune
"$NEP_BIN" > nep.log 2>&1

deactivate
rm -rf .venv

module load gcc/14.2.0

# Set paths
ROOT="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/GPUMD"
WORK_DIR="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/src/fine_tune"

# Create temporary directory and install GPUMDkit
TMP_DIR=$(mktemp -d -p "$WORK_DIR" gpumdkit_XXXXXX)
cd "$TMP_DIR"
git clone --depth 1 https://github.com/zhyan0603/GPUMDkit.git

# Set environment
export GPUMD_path="$ROOT"
export GPUMDkit_path="$TMP_DIR/GPUMDkit"
export PATH="${GPUMDkit_path}:${PATH}"
chmod +x "${GPUMDkit_path}/gpumdkit.sh"

# Generate plots
PLOT_DIR="$WORK_DIR/results_modelA/06_plot"
cd "$WORK_DIR/results_modelA/05_finetune" || exit 1
mkdir -p "$PLOT_DIR"

gpumdkit.sh -plt train save
gpumdkit.sh -plt train_test save

# Move images and cleanup
mv -f *.png "$PLOT_DIR"/
rm -rf "$TMP_DIR"