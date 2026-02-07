#!/bin/bash
#$ -cwd
#$ -l cpu_8=1
#$ -l h_rt=1:00:00
#$ -N plot_results

module load gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/GPUMD"
WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep"

# Create temporary directory and install GPUMDkit
TMP_DIR=$(mktemp -d -p "$WORK_DIR" gpumdkit_XXXXXX)
cd "$TMP_DIR"
git clone --depth 1 https://github.com/zhyan0603/GPUMDkit.git

# Set environment
export GPUMD_path="$ROOT"
export GPUMDkit_path="$TMP_DIR/GPUMDkit"
export PATH="${GPUMDkit_path}:${PATH}"
chmod +x "${GPUMDkit_path}/gpumdkit.sh"

# Generate plots (run inside a finetune result directory)
if [ -z "$1" ]; then
  echo "Usage: $0 <finetune_result_dir>"
  exit 1
fi
TARGET_DIR="$1"
PLOT_DIR="$TARGET_DIR/plots"
mkdir -p "$PLOT_DIR"

cd "$TARGET_DIR" || exit 1

gpumdkit.sh -plt train save
gpumdkit.sh -plt train_test save

# Move images and cleanup
mv -f *.png "$PLOT_DIR"/
rm -rf "$TMP_DIR"
