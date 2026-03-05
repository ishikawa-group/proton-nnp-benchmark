#!/bin/bash
#$ -cwd
#$ -l cpu_16=1
#$ -l h_rt=03:00:00
#$ -N build_lammps_sevennet

set -euo pipefail

# Use node-local temp cache to avoid shared filesystem quota/cache pressure.
TMP_BASE="/tmp/${USER}/sevennet_build_${JOB_ID:-$$}"
mkdir -p "$TMP_BASE"
export TMPDIR="$TMP_BASE"
export PIP_CACHE_DIR="$TMP_BASE/pip-cache"
export CONDA_PKGS_DIRS="$TMP_BASE/conda-pkgs"
cleanup() { rm -rf "$TMP_BASE"; }
trap cleanup EXIT

module purge
module load gcc/14.2.0
module load cmake/3.28.3 || module load cmake
module load openmpi/5.0.7-gcc || module load openmpi
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-sevennet_env}"
if ! conda info --envs | grep -q "${CONDA_ENV_NAME}"; then
  conda create -y -n "${CONDA_ENV_NAME}" python=3.10
fi
conda activate "${CONDA_ENV_NAME}"
python -m pip install --upgrade pip
python -m pip install --upgrade sevenn torch

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
BUILD_DIR="$ROOT/src/simulation/04_sevennet_md/lammps_sevennet_build"
TORCH_CMAKE_PREFIX="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR" || exit 1

if [ ! -d lammps_sevennet ]; then
  git clone https://github.com/lammps/lammps.git lammps_sevennet --branch stable_2Aug2023_update3 --depth=1
fi

# Patch LAMMPS for SevenNet (official command in current docs)
if command -v sevenn >/dev/null 2>&1; then
  sevenn patch_lammps "$BUILD_DIR/lammps_sevennet"
elif command -v sevenn_patch_lammps >/dev/null 2>&1; then
  sevenn_patch_lammps "$BUILD_DIR/lammps_sevennet"
else
  echo "Error: neither 'sevenn' nor 'sevenn_patch_lammps' command was found."
  exit 1
fi

cd lammps_sevennet
rm -rf build
mkdir -p build
cd build

cmake ../cmake \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_C_COMPILER=mpicc \
  -D CMAKE_CXX_COMPILER=mpicxx \
  -D CMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
  -D MKL_INCLUDE_DIR=/tmp

make -j

echo "Built LAMMPS at: $BUILD_DIR/lammps_sevennet/build/lmp"
test -x "$BUILD_DIR/lammps_sevennet/build/lmp"
