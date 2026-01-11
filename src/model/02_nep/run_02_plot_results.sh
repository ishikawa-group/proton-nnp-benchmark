#!/bin/bash
#$ -cwd
#$ -l cpu_8=1
#$ -l h_rt=1:00:00
#$ -N plot_results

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
PLOT_DIR="$WORK_DIR/results_bulk/06_plot"
cd "$WORK_DIR/results_bulk/05_finetune" || exit 1
mkdir -p "$PLOT_DIR"

gpumdkit.sh -plt train save
gpumdkit.sh -plt train_test save

# Move images and cleanup
mv -f *.png "$PLOT_DIR"/
rm -rf "$TMP_DIR"
