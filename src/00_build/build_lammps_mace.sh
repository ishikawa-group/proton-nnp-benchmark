#!/bin/bash
# Build LAMMPS with the ML-MACE pair style (Kokkos/CUDA), used for MACE MD.
# Requires an environment with torch and mace-torch installed.
# Usage: bash build_lammps_mace.sh [build_dir]
set -euo pipefail
DIR="${1:-lammps_mace}"
[ -d "$DIR" ] || git clone https://github.com/ACEsuit/lammps.git --branch mace --depth=1 "$DIR"
TORCH_PREFIX="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
mkdir -p "$DIR/build" && cd "$DIR/build"
cmake ../cmake \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CXX_STANDARD=17 -D CMAKE_CXX_STANDARD_REQUIRED=ON \
  -D BUILD_MPI=ON -D BUILD_SHARED_LIBS=ON \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_CUDA=ON \
  -D CMAKE_CXX_COMPILER="$PWD/../lib/kokkos/bin/nvcc_wrapper" \
  -D PKG_ML-MACE=ON \
  -D CMAKE_PREFIX_PATH="$TORCH_PREFIX"
make -j
echo "LAMMPS (MACE): $PWD/lmp"
