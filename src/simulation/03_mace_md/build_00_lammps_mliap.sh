#!/bin/bash
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=2:00:00
#$ -N build_lammps_mliap

set -euo pipefail

module purge
module load gcc/14.2.0
module load cmake/3.28.3 || module load cmake
module load openmpi/5.0.7-gcc || module load openmpi

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
BUILD_DIR="$ROOT/src/simulation/03_mace_md/lammps_mliap_build"
LAMMPS_REF="${LAMMPS_REF:-stable_2Aug2023_update3}"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR" || exit 1

if [ ! -d lammps ]; then
  git clone https://github.com/lammps/lammps.git --branch "$LAMMPS_REF" --depth=1
fi

cd lammps

mkdir -p build
cd build

cmake ../cmake \
  -D CMAKE_BUILD_TYPE=Release \
  -D BUILD_MPI=on \
  -D BUILD_SHARED_LIBS=on \
  -D PKG_ML-IAP=on \
  -D PKG_PYTHON=on \
  -D PKG_ML-SNAP=on \
  -D CMAKE_C_COMPILER=mpicc \
  -D CMAKE_CXX_COMPILER=mpicxx

make -j

echo "Built LAMMPS at: $BUILD_DIR/lammps/build/lmp"
test -x "$BUILD_DIR/lammps/build/lmp"
