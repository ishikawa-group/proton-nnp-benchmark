#!/bin/bash
# Build GPUMD (gpumd and nep executables), used for NEP fine-tuning and NEP MD.
# Usage: GPUMD_ARCH=sm_90 bash build_gpumd.sh [install_dir]
set -euo pipefail
DIR="${1:-GPUMD}"
[ -d "$DIR" ] || git clone https://github.com/brucefan1983/GPUMD.git "$DIR"
cd "$DIR/src"
make -j CUDA_ARCH="-arch=${GPUMD_ARCH:-sm_90}"
ls -l gpumd nep
