#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=04:00:00
#$ -N build_lammps_mace_gpu

set -euo pipefail

module purge
module load gcc/14.2.0
module load cmake/3.28.3 || module load cmake
module load openmpi/5.0.7-gcc || module load openmpi
module load cuda/12.8.0
module load miniconda/24.1.2

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
BUILD_DIR="$ROOT/src/simulation/03_mace_md/lammps_mace_gpu_build"
LAMMPS_REPO="${LAMMPS_REPO:-https://github.com/ACEsuit/lammps.git}"
LAMMPS_REF="${LAMMPS_REF:-mace}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-mace_env}"

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"
if ! conda info --envs | grep -q "${CONDA_ENV_NAME}"; then
  echo "Error: conda env '${CONDA_ENV_NAME}' not found."
  echo "Create it first and install torch + mace-torch."
  exit 1
fi
conda activate "${CONDA_ENV_NAME}"
TORCH_CMAKE_PREFIX="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
MKL_INCLUDE_DIR_FALLBACK="${CONDA_PREFIX}/include"
echo "Using torch cmake prefix: $TORCH_CMAKE_PREFIX"
echo "Using MKL include fallback: $MKL_INCLUDE_DIR_FALLBACK"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR" || exit 1

if [ ! -d lammps ]; then
  git clone "$LAMMPS_REPO" --branch "$LAMMPS_REF" --depth=1 lammps
fi

cd lammps
rm -rf build-gpu
mkdir -p build-gpu
cd build-gpu

cmake ../cmake \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_C_COMPILER=mpicc \
  -D CMAKE_CXX_STANDARD=17 \
  -D CMAKE_CXX_STANDARD_REQUIRED=ON \
  -D BUILD_MPI=ON \
  -D BUILD_SHARED_LIBS=ON \
  -D PKG_KOKKOS=ON \
  -D Kokkos_ENABLE_CUDA=ON \
  -D CMAKE_CXX_COMPILER="$BUILD_DIR/lammps/lib/kokkos/bin/nvcc_wrapper" \
  -D PKG_ML-MACE=ON \
  -D CMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
  -D MKL_INCLUDE_DIR="$MKL_INCLUDE_DIR_FALLBACK"

make -j

echo "Built GPU LAMMPS at: $BUILD_DIR/lammps/build-gpu/lmp"
test -x "$BUILD_DIR/lammps/build-gpu/lmp"
