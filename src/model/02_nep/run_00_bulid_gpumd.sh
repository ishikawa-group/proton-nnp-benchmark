#!/bin/bash
#$ -cwd
#$ -l cpu_8=1
#$ -l h_rt=01:00:00
#$ -N build_gpumd

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/GPUMD"
GPUMD_ARCH="${GPUMD_ARCH:-sm_90}"

echo "[INFO] nvcc : $(which nvcc)"; nvcc --version
 echo "[INFO] g++  : $(which g++)" ; g++ --version
 echo "[INFO] ROOT : $ROOT"

set -euo pipefail
cd "$ROOT/src"

make clean
make -j1 NVCCFLAGS="-std=c++14 -O3 -arch=${GPUMD_ARCH} -Wno-deprecated-gpu-targets"

echo "[DONE] Binaries:"
ls -l "$ROOT/src/gpumd" "$ROOT/src/nep" || true
