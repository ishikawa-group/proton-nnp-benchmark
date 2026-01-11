#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=2:00:00
#$ -N nep_baseline_plot

module load cuda/11.8.0 gcc/14.2.0

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv
source .venv/bin/activate
uv pip install matplotlib numpy

NEP_BIN="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/GPUMD/src/nep"
NEP_MODEL="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/GPUMD/potentials/nep/nep89_20250409/nep89_20250409.txt"

python 07_prepare_baseline_prediction.py

mkdir -p results_modelA/07_baseline
cp results_modelA/04_dft/train.xyz results_modelA/07_baseline/
mv nep.in results_modelA/07_baseline/
cp "$NEP_MODEL" results_modelA/07_baseline/nep.txt

cd results_modelA/07_baseline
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

# Generate plots for baseline prediction
PLOT_DIR="$WORK_DIR/results_modelA/08_baseline_plot"
cd "$WORK_DIR/results_modelA/07_baseline" || exit 1
mkdir -p "$PLOT_DIR"

# gpumdkit.sh -plt train save
# gpumdkit.sh -plt train_test save
gpumdkit.sh -plt prediction save

# Move images and cleanup
mv -f *.png "$PLOT_DIR"/
rm -rf "$TMP_DIR"
