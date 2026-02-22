#!/bin/bash
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=2:00:00
#$ -N build_lammps_sevennet

module purge
module load gcc/14.2.0
module load cmake
module load openmpi

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
BUILD_DIR="$ROOT/src/simulation/04_sevennet_md/lammps_sevennet_build"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR" || exit 1

if [ ! -d lammps_sevennet ]; then
  git clone https://github.com/lammps/lammps.git lammps_sevennet --branch stable_2Aug2023_update3 --depth=1
fi

# Patch LAMMPS for SevenNet
if ! command -v sevenn_patch_lammps >/dev/null 2>&1; then
  echo "sevenn_patch_lammps not found. Activate your sevenn env before running."
  exit 1
fi

sevenn_patch_lammps "$BUILD_DIR/lammps_sevennet"

cd lammps_sevennet
mkdir -p build
cd build

cmake ../cmake -D CMAKE_C_COMPILER=mpicc -D CMAKE_CXX_COMPILER=mpicxx \
  -D CMAKE_PREFIX_PATH=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')

make -j

echo "Built LAMMPS at: $BUILD_DIR/lammps_sevennet/build/lmp"
